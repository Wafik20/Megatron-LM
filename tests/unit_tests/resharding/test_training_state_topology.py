# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Eight-rank topology transport gate; not arbitrary-state or capacity acceptance.

Run through torchrun on eight GPUs (four GPUs are supported for debugging).
All payloads stay on CUDA. Only tensorless descriptors/control are gathered.
"""

import copy
import json

import pytest
import torch

from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.resharding.copy_services.nccl_copy_service import NCCLCopyService
from megatron.core.resharding.training_state import (
    describe_training_state,
    execute_training_state_schedule,
    plan_training_state_transfers,
    verify_training_state_replicas,
)
from megatron.core.resharding.training_state_schedule import (
    AllocationSpec,
    plan_training_state_schedule,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.resharding.test_training_state_nccl import _ddp, _optimizer
from tests.unit_tests.resharding.test_training_state_redistribution import _charge, _gather, _oracle
from tests.unit_tests.test_utilities import Utils


# DP is world_size / (TP * PP). Both directions are separate destructive runs.
A = (1, 1, "tp-cp-ep-dp-pp")
B = (2, 2, "tp-cp-ep-pp-dp")
C = (1, 2, "tp-cp-ep-dp-pp")
D = (2, 1, "tp-cp-ep-pp-dp")


def _pipeline_model(pgs, deferred):
    config = TransformerConfig(
        num_layers=4,
        tensor_model_parallel_size=pgs.tp.size(),
        pipeline_model_parallel_size=pgs.pp.size(),
        pipeline_dtype=torch.bfloat16,
        hidden_size=32,
        num_attention_heads=4,
        ffn_hidden_size=64,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        params_dtype=torch.bfloat16,
        bf16=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        gradient_accumulation_fusion=False,
        perform_initialization=not deferred,
        init_model_with_meta_device=deferred,
        use_cpu_initialization=False,
    )
    with torch.device("meta" if deferred else "cuda"):
        model = GPTModel(
            config,
            get_gpt_layer_local_spec(),
            vocab_size=64,
            max_sequence_length=8,
            pre_process=pgs.pp.rank() == 0,
            post_process=pgs.pp.rank() == pgs.pp.size() - 1,
            position_embedding_type="learned_absolute",
            share_embeddings_and_output_weights=True,
            pg_collection=pgs,
        )
        model.bfloat16()
    return model


def _pipeline_step(model, optimizer, pgs, batch_index):
    """Native 1F1B (or native no-PP) schedule with fixed global batch eight."""
    model.zero_grad_buffer()
    optimizer.zero_grad()
    config = model.module.config
    config.finalize_model_grads_func = finalize_model_grads
    config.no_sync_func = model.no_sync
    num_microbatches = 8 // pgs.dp.size()

    def forward_step(iterator, wrapped_model):
        microbatch = next(iterator)
        positions = torch.arange(8, device="cuda").view(1, 8)
        sample = pgs.dp.rank() * num_microbatches + microbatch
        tokens = (positions + 3 * sample + batch_index) % 64
        mask = torch.ones((1, 1, 8, 8), dtype=torch.bool, device="cuda").triu(1)
        output = wrapped_model(tokens, positions, mask, labels=(tokens + 1) % 64)

        def loss_func(output_tensor):
            loss = output_tensor.float().mean()
            return loss, {"loss": loss.detach()}

        return output, loss_func

    losses = get_forward_backward_func(pp_size=pgs.pp.size(), vp_size=None)(
        forward_step_func=forward_step,
        data_iterator=iter(range(num_microbatches)),
        model=[model],
        num_microbatches=num_microbatches,
        seq_length=8,
        micro_batch_size=1,
        forward_only=False,
        p2p_communicator=P2PCommunicator(pp_group=pgs.pp, config=config),
        pg_collection=pgs,
    )
    successful, _, _ = optimizer.step()
    assert successful
    if pgs.pp.rank() == pgs.pp.size() - 1:
        assert len(losses) == num_microbatches
        result = torch.stack([entry["loss"] for entry in losses])
        assert torch.isfinite(result).all()
        return result
    assert not losses
    return torch.empty(0, device="cuda")


def _global_control(child):
    """Restore empty-shard steps only from agreeing, observed native source controls."""
    controls = _gather(copy.deepcopy(child.state_dict()))
    steps = []
    for control in controls:
        steps.append([group.pop("step", None) for group in control["optimizer"]["param_groups"]])
    assert all(control == controls[0] for control in controls), "Source control groups differ"
    result = controls[0]
    for index, group in enumerate(result["optimizer"]["param_groups"]):
        observed = {rank_steps[index] for rank_steps in steps if rank_steps[index] is not None}
        assert len(observed) == 1, "Missing or inconsistent native Adam group step"
        group["step"] = observed.pop()
        assert isinstance(group["step"], int)
    return result


def _assert_native_equal(reference, destination, reference_child, destination_child, pgs):
    expected_descriptors, expected = describe_training_state(
        reference.module, reference_child, Utils.rank, pgs
    )
    actual_descriptors, actual = describe_training_state(
        destination.module, destination_child, Utils.rank, pgs
    )
    assert expected.keys() == actual.keys()
    assert [(d.binding_key, d.flat_start, d.flat_stop) for d in expected_descriptors] == [
        (d.binding_key, d.flat_start, d.flat_stop) for d in actual_descriptors
    ]
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert _global_control(reference_child) == _global_control(destination_child)


def _check_geometry(descriptors, pp_size):
    layers = {
        int(d.canonical_name.split(".")[2])
        for d in descriptors
        if d.canonical_name.startswith("decoder.layers.")
    }
    assert layers == set(range(4)), "PP metadata must use global layer keys"
    fc1 = [d for d in descriptors if d.metadata.name.endswith("mlp.linear_fc1.weight")]
    assert fc1 and all(d.metadata.partition_stride == 2 for d in fc1)
    tied = [
        d for d in descriptors
        if d.canonical_name == "embedding.word_embeddings.weight" and d.state_kind == "model"
    ]
    names = {d.metadata.name for d in tied}
    assert "embedding.word_embeddings.weight" in names
    if pp_size > 1:
        assert "output_layer.weight" in names, "Exercise tied PP endpoint fanout"


@pytest.mark.parametrize(
    "source_topology,target_topology", [(A, B), (B, A), (C, D), (D, C)],
    ids=["expand-tp-pp", "contract-tp-pp", "contract-pp-expand-tp", "expand-pp-contract-tp"],
)
def test_native_training_state_topology(source_topology, target_topology, record_property):
    assert torch.cuda.is_available()
    assert Utils.world_size in (4, 8), "Eight-rank gate; four ranks allowed only for debugging"
    source_tp, source_pp, source_order = source_topology
    target_tp, target_pp, target_order = target_topology
    source_dp = Utils.world_size // (source_tp * source_pp)
    target_dp = Utils.world_size // (target_tp * target_pp)
    assert source_tp * source_pp * source_dp == Utils.world_size
    assert target_tp * target_pp * target_dp == Utils.world_size
    assert 8 % source_dp == 8 % target_dp == 0
    Utils.initialize_model_parallel(source_tp, source_pp, order=source_order)
    try:
        source_pgs = ProcessGroupCollection.use_mpu_process_groups()
        assert source_pgs.dp.size() == source_dp
        source_rank_lists = _gather([
            torch.distributed.get_process_group_ranks(group)
            for group in (source_pgs.tp, source_pgs.pp, source_pgs.dp)
        ])
        model_parallel_cuda_manual_seed(1234)
        source = _ddp(_pipeline_model(source_pgs, False), source_pgs, False)
        source_optimizer, source_child = _optimizer(source, source_pgs, False)
        _pipeline_step(source, source_optimizer, source_pgs, 0)
        control = _global_control(source_child)
        control["state_initialized"] = True
        source_descriptors, source_bindings = describe_training_state(
            source.module, source_child, Utils.rank, source_pgs
        )
        with torch.no_grad():
            for descriptor in source_descriptors:
                source_bindings[descriptor.binding_key].copy_(_oracle(descriptor))
                torch.testing.assert_close(
                    source_bindings[descriptor.binding_key], _oracle(descriptor), rtol=0, atol=0
                )
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(target_tp, target_pp, order=target_order)
        destination_pgs = ProcessGroupCollection.use_mpu_process_groups()
        assert destination_pgs.dp.size() == target_dp
        destination_rank_lists = _gather([
            torch.distributed.get_process_group_ranks(group)
            for group in (destination_pgs.tp, destination_pgs.pp, destination_pgs.dp)
        ])
        assert source_rank_lists != destination_rank_lists
        model_parallel_cuda_manual_seed(1234)
        destination = _ddp(_pipeline_model(destination_pgs, True), destination_pgs, True)
        destination_descriptors, absent = describe_training_state(
            destination.module, None, Utils.rank, destination_pgs,
            destination=True, ddp_buffers=destination.buffers,
        )
        assert not absent
        reference = _ddp(_pipeline_model(destination_pgs, False), destination_pgs, False)
        reference_optimizer, reference_child = _optimizer(reference, destination_pgs, False)
        _pipeline_step(reference, reference_optimizer, destination_pgs, 0)
        reference_descriptors, reference_bindings = describe_training_state(
            reference.module, reference_child, Utils.rank, destination_pgs
        )
        with torch.no_grad():
            for descriptor in reference_descriptors:
                reference_bindings[descriptor.binding_key].copy_(_oracle(descriptor))
        del reference_bindings
        all_sources = [d for items in _gather(source_descriptors) for d in items]
        all_destinations = [d for items in _gather(destination_descriptors) for d in items]
        _check_geometry(all_sources, source_pp)
        _check_geometry(all_destinations, target_pp)
        service = NCCLCopyService()
        service._ensure_nccl_connected()
        verified = verify_training_state_replicas(
            all_sources, source_bindings, service=service
        )
        plans = plan_training_state_transfers(
            all_sources, all_destinations, verified_replicas=verified
        )
        src_units = {
            d.allocation_id: AllocationSpec(
                d.allocation_id, d.metadata.owner_rank, _charge(d.allocation_id[-1])
            )
            for d in all_sources
        }
        local_dst_units = {}
        for descriptor in destination_descriptors:
            allocation = descriptor.allocation_id
            nbytes = (
                destination.buffers[allocation[2]].numel * 2
                if allocation[1] == "destination-model-buffer"
                else descriptor.numel * 4
            )
            local_dst_units[allocation] = AllocationSpec(allocation, Utils.rank, _charge(nbytes))
        dst_units = [unit for items in _gather(list(local_dst_units.values())) for unit in items]
        torch.cuda.synchronize()
        initial = torch.cuda.memory_allocated()
        gradient_bytes = sum(
            _charge(b.grad_data.untyped_storage().nbytes()) for b in source.buffers
        )
        # Provisional tiny-fixture control/workspace allowance; the measured peak must fit it.
        final_bytes = sum(_charge(b.numel * 4) for b in destination.buffers) + 1024 * 1024
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        snapshots = _gather(
            (initial, gradient_bytes, final_bytes, initial + free_bytes, total_bytes // 10)
        )
        schedule = plan_training_state_schedule(
            all_sources,
            all_destinations,
            plans,
            source_allocations=list(src_units.values()),
            destination_allocations=dst_units,
            usable_bytes={r: x[3] for r, x in enumerate(snapshots)},
            initial_live_bytes={r: x[0] for r, x in enumerate(snapshots)},
            releasable_gradient_bytes={r: x[1] for r, x in enumerate(snapshots)},
            final_delayed_bytes={r: x[2] for r, x in enumerate(snapshots)},
            reserve_bytes={r: x[4] for r, x in enumerate(snapshots)},
            max_scratch_bytes=64 * 1024 * 1024,
        )
        received, retirements = execute_training_state_schedule(
            schedule,
            source_ddp=source,
            source_descriptors=source_descriptors,
            source_bindings=source_bindings,
            destination_ddp=destination,
            destination_descriptors=destination_descriptors,
            service=service,
        )
        assert not source_bindings
        assert retirements and all(r["storage_bytes_after"] == 0 for r in retirements)
        for descriptor in destination_descriptors:
            torch.testing.assert_close(
                received[descriptor.binding_key], _oracle(descriptor), rtol=0, atol=0
            )
        destination_optimizer, destination_child = _optimizer(destination, destination_pgs, True)
        for name, parameter in destination.module.named_parameters():
            key = f"master:{name}"
            if key not in received:
                continue
            destination_child.bind_received_shard(
                parameter,
                master=received[key],
                exp_avg=received[f"exp_avg:{name}"],
                exp_avg_sq=received[f"exp_avg_sq:{name}"],
                step=None,
            )
        destination.activate_deferred_buffers()
        destination_child.activate_received_state(control)
        _assert_native_equal(reference, destination, reference_child, destination_child, destination_pgs)
        expected_loss = _pipeline_step(reference, reference_optimizer, destination_pgs, 1)
        actual_loss = _pipeline_step(destination, destination_optimizer, destination_pgs, 1)
        torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
        _assert_native_equal(reference, destination, reference_child, destination_child, destination_pgs)
        record_property("phase_b_topology", json.dumps({
            "source": source_topology,
            "target": target_topology,
            "world_size": Utils.world_size,
            "global_batch_size": 8,
            "sequence_length": 8,
            "local_optimizer_shards": len(destination_child.model_param_group_index_map),
            "local_loss": actual_loss.tolist(),
        }))
    finally:
        Utils.destroy_model_parallel()
