# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Phase A native binding gate; run with torchrun on one or two GPUs.

This is same-layout local adoption, not Phase B NCCL state redistribution.
The eager source and GPU payload clones are an oracle, not a migration-memory claim.
"""

import copy
import json
from contextlib import contextmanager

import pytest
import torch
from transformer_engine.pytorch.optimizers import FusedAdam

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.optimizer import get_megatron_optimizer
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer import ChainedOptimizer
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


@contextmanager
def _measure(samples, stage):
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    yield
    torch.cuda.synchronize()
    samples[stage] = {
        "before": before,
        "after": torch.cuda.memory_allocated(),
        "peak": torch.cuda.max_memory_allocated(),
    }


def _model(pgs, deferred):
    config = TransformerConfig(
        num_layers=2,
        tensor_model_parallel_size=pgs.tp.size(),
        pipeline_model_parallel_size=pgs.pp.size(),
        hidden_size=32,
        num_attention_heads=4,
        ffn_hidden_size=64,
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
            position_embedding_type="learned_absolute",
            share_embeddings_and_output_weights=True,
            pg_collection=pgs,
        )
        # Native Float16Module also casts FP32-initialized norm parameters.
        model.bfloat16()
    return model


def _ddp(model, pgs, deferred):
    return DistributedDataParallel(
        model.config,
        DistributedDataParallelConfig(
            use_distributed_optimizer=True,
            grad_reduce_in_fp32=True,
            overlap_grad_reduce=False,
            overlap_param_gather=False,
        ),
        model,
        pg_collection=pgs,
        defer_allocation=deferred,
    )


def _optimizer(model, pgs, deferred):
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            optimizer="adam",
            lr=0.001,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_distributed_optimizer=True,
            use_precision_aware_optimizer=False,
            clip_grad=0.0,
        ),
        [model],
        pg_collection=pgs,
        use_gloo_process_groups=False,
        defer_state_allocation=deferred,
    )
    assert isinstance(optimizer, ChainedOptimizer)
    assert len(optimizer.chained_optimizers) == 1
    child = optimizer.chained_optimizers[0]
    assert isinstance(child, DistributedOptimizer)
    assert isinstance(child.optimizer, FusedAdam), "This gate requires native TE FusedAdam"
    return optimizer, child


def _step(model, optimizer, pgs, batch_index, micro_batch_size=2):
    model.zero_grad_buffer()
    optimizer.zero_grad()
    positions = torch.arange(8, device="cuda").expand(micro_batch_size, -1)
    samples = torch.arange(micro_batch_size, device="cuda").unsqueeze(1)
    samples = samples + pgs.dp.rank() * micro_batch_size
    tokens = (positions + 3 * samples + batch_index) % 64
    labels = (tokens + 1) % 64
    mask = torch.ones((1, 1, 8, 8), dtype=torch.bool, device="cuda").triu(1)
    loss = model(tokens, positions, mask, labels=labels).float().mean()
    assert torch.isfinite(loss)
    loss.backward()
    finalize_model_grads([model], pg_collection=pgs)
    successful, _, _ = optimizer.step()
    assert successful
    return loss.detach()


def _owned(model, optimizer):
    result = {}
    for name, param in model.named_parameters():
        if param in optimizer.model_param_group_index_map:
            interval = optimizer._get_model_param_range_map(param)["param"]
            result[name] = (param, (interval.start, interval.end))
    assert result, "Each participating rank must exercise actual optimizer shards"
    return result


def _assert_equal(source, destination, source_opt, destination_opt):
    source_params = dict(source.named_parameters())
    destination_params = dict(destination.named_parameters())
    assert source_params.keys() == destination_params.keys()
    for name, param in source_params.items():
        torch.testing.assert_close(param, destination_params[name], rtol=0, atol=0)
    source_owned = _owned(source, source_opt)
    destination_owned = _owned(destination, destination_opt)
    assert source_owned.keys() == destination_owned.keys()
    for name, (param, interval) in source_owned.items():
        received, received_interval = destination_owned[name]
        assert interval == received_interval
        torch.testing.assert_close(param.main_param, received.main_param, rtol=0, atol=0)
        state = source_opt.optimizer.state.get(param.main_param, {})
        received_state = destination_opt.optimizer.state.get(received.main_param, {})
        assert state.keys() == received_state.keys()
        for key in state:
            torch.testing.assert_close(state[key], received_state[key], rtol=0, atol=0)
    assert source_opt.state_dict() == destination_opt.state_dict()


@pytest.mark.parametrize("initialized", [False, True], ids=["lazy", "initialized"])
def test_native_gpt_training_state_adoption(initialized, record_property):
    """Final buffers and actual Adam state resume native GPT on every launched rank."""
    assert torch.cuda.is_available(), "Launch this acceptance gate on CUDA with torchrun"
    assert Utils.world_size in (1, 2), "Phase A gate requires exactly one or two ranks"
    Utils.initialize_model_parallel(1, 1)
    try:
        pgs = ProcessGroupCollection.use_mpu_process_groups()
        assert pgs.tp.size() == pgs.pp.size() == pgs.cp.size() == 1
        assert pgs.dp.size() == Utils.world_size
        model_parallel_cuda_manual_seed(1234)
        source = _ddp(_model(pgs, False), pgs, False)
        source_optimizer, source_child = _optimizer(source, pgs, False)
        if initialized:
            _step(source, source_optimizer, pgs, 0)
        else:
            assert not source_child.optimizer.state
        control = copy.deepcopy(source_child.state_dict())
        control["state_initialized"] = initialized
        source_owned = _owned(source, source_child)
        if initialized:
            assert any(
                not torch.equal(param.main_param, param.main_param.bfloat16().float())
                for param, _ in source_owned.values()
            ), "Warmup must produce true FP32 masters, not BF16 reconstructions"

        samples = {}
        with _measure(samples, "metadata_model_and_ddp"):
            destination = _ddp(_model(pgs, True), pgs, True)
        assert all(p.is_meta and p.dtype == torch.bfloat16 for p in destination.parameters())
        assert not destination.grad_accs and not destination.backward_hook_handles
        assert not destination.bucket_groups
        for buffer in destination.buffers:
            assert buffer.param_data is None and buffer.grad_data is None
            assert not buffer.buckets
        assert (
            samples["metadata_model_and_ddp"]["after"]
            == samples["metadata_model_and_ddp"]["before"]
        )

        source_params = dict(source.named_parameters())
        names = {param: name for name, param in destination.named_parameters()}
        backing = {}
        with _measure(samples, "final_parameter_buffers"):
            for key, buffer in destination.buffers_by_key.items():
                payload = torch.zeros(buffer.numel, dtype=torch.bfloat16, device="cuda")
                for param, (start, end, _) in buffer.param_index_map.items():
                    payload[start:end].copy_(source_params[names[param]].detach().flatten())
                destination.bind_param_buffer(key, payload)
                backing[key] = payload
                assert buffer.param_data is payload
                assert buffer.grad_data is None and not buffer.buckets
                for param, (start, _, _) in buffer.param_index_map.items():
                    assert param.data_ptr() == payload[start:].data_ptr()
        with _measure(samples, "deferred_optimizer_control"):
            destination_optimizer, destination_child = _optimizer(destination, pgs, True)
        assert not destination_child.optimizer.state
        assert not destination_child.per_model_bucket_groups
        assert all(b.grad_data is None for b in destination.buffers)
        assert not destination.backward_hook_handles
        destination_owned = _owned(destination, destination_child)
        assert destination_owned.keys() == source_owned.keys()
        received_payloads = {}
        with _measure(samples, "oracle_gpu_payload_clones_and_adoption"):
            for name, (param, interval) in destination_owned.items():
                original, original_interval = source_owned[name]
                assert interval == original_interval
                state = source_child.optimizer.state.get(original.main_param, {})
                master = original.main_param.detach().clone()
                first = state["exp_avg"].clone() if initialized else None
                second = state["exp_avg_sq"].clone() if initialized else None
                destination_child.bind_received_shard(
                    param, master=master, exp_avg=first, exp_avg_sq=second, step=None
                )
                received_payloads[name] = (master, first, second)
                assert param.main_param is master
                if initialized:
                    assert destination_child.optimizer.state[master]["exp_avg"] is first
                    assert destination_child.optimizer.state[master]["exp_avg_sq"] is second
        torch.cuda.synchronize()
        with _measure(samples, "activate_gradients_and_optimizer"):
            destination.activate_deferred_buffers()
            destination_child.activate_received_state(control)
        assert len(destination.backward_hook_handles) == len(list(destination.parameters()))
        for buffer in destination.buffers:
            assert buffer.grad_data is not None and buffer.buckets
            for param, (start, _, _) in buffer.param_index_map.items():
                assert param.main_grad.data_ptr() == buffer.grad_data[start:].data_ptr()
        for key, payload in backing.items():
            assert destination.buffers_by_key[key].param_data is payload
        _assert_equal(source, destination, source_child, destination_child)

        expected_loss = _step(source, source_optimizer, pgs, 1)
        with _measure(samples, "first_resumed_native_step"):
            actual_loss = _step(destination, destination_optimizer, pgs, 1)
        torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
        _assert_equal(source, destination, source_child, destination_child)
        for name, (master, first, second) in received_payloads.items():
            param = destination_owned[name][0]
            assert param.main_param is master
            if initialized:
                assert destination_child.optimizer.state[master]["exp_avg"] is first
                assert destination_child.optimizer.state[master]["exp_avg_sq"] is second
        record_property("phase_a_cuda_bytes", json.dumps(samples, sort_keys=True))
        print(f"Phase A rank={Utils.rank} initialized={initialized}: {json.dumps(samples)}")
    finally:
        Utils.destroy_model_parallel()
