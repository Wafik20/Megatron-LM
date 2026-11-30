# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Opt-in physical-capacity gate, not arbitrary-state migration or an accuracy oracle.

Run each direction in a fresh two-rank process; see phase_b_reports/capacity.md.
Conventional dense GPT geometry uses an explicit test-only contiguous-run cap.
"""

import copy
import hashlib
import json
import os
import resource
import time

import pytest
import torch

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.resharding import execution as state_execution
from megatron.core.resharding.copy_services.nccl_copy_service import NCCLCopyService
from megatron.core.resharding.training_state import (
    _flat_runs,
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
from tests.unit_tests.resharding.test_training_state_nccl import _ddp, _optimizer, _step
from tests.unit_tests.resharding.test_training_state_redistribution import _charge, _gather
from tests.unit_tests.test_utilities import Utils

GIB = 1024**3
# Test-only provisional allowances, not a production allocator/workspace contract.
WORKSPACE_BYTES = 2 * GIB
SCRATCH_BYTES = 64 * 1024**2
# Provisional metadata-collective workspace, charged before admission (not assertion slack).
CONTROL_BYTES = 8 * 1024
CHECK_ELEMENTS = 256 * 1024
RUN_LIMIT = 2_000_000


def _capacity_model(pgs, deferred):
    config = TransformerConfig(
        num_layers=14,
        tensor_model_parallel_size=pgs.tp.size(),
        pipeline_model_parallel_size=1,
        hidden_size=4096,
        num_attention_heads=32,
        ffn_hidden_size=16384,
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
        model.bfloat16()
    return model


def _scalar(descriptor):
    tag = int.from_bytes(hashlib.sha256(descriptor.canonical_name.encode()).digest()[:2], "little")
    value = ((tag % 31) - 15) / 65536 + 0.0000001
    if "norm" in descriptor.canonical_name and descriptor.canonical_name.endswith("weight"):
        value += 1.0
    if descriptor.state_kind == "exp_avg":
        return value / 100
    if descriptor.state_kind == "exp_avg_sq":
        return 0.1 + (tag % 31) / 10000
    return value


def _check_scalar(descriptor, tensor):
    # No whole-payload clones or global arange: at most CHECK_ELEMENTS booleans.
    for start in range(0, tensor.numel(), CHECK_ELEMENTS):
        assert bool(torch.all(tensor[start : start + CHECK_ELEMENTS] == _scalar(descriptor)))


def _ranges(tensors):
    return sorted({(t.untyped_storage().data_ptr(), t.untyped_storage().nbytes()) for t in tensors})


def _reused_bytes(old, new):
    # Both lists contain distinct, non-overlapping physical storage allocations.
    return sum(max(0, min(a + n, b + m) - max(a, b)) for a, n in old for b, m in new)


def _allocator_evidence(tensors=()):
    """Bounded metadata only; no payload reads, history tracking, or disk dump."""
    pointers = {t.untyped_storage().data_ptr() for t in tensors}
    requested, charged, active_count = 0, 0, 0
    excess, selected = [], []
    for segment in torch.cuda.memory_snapshot():
        if segment["device"] != torch.cuda.current_device():
            continue
        for block in segment["blocks"]:
            if block["state"] != "active_allocated":
                continue
            active_count += 1
            size, request = block["size"], block["requested_size"]
            requested += request
            charged += size
            row = {key: block[key] for key in ("address", "size", "requested_size", "state")}
            row["excess_over_512_charge"] = size - _charge(request)
            if row["excess_over_512_charge"] > 0:
                excess.append(row)
            if block["address"] in pointers:
                selected.append(row)
    return dict(
        active_count=active_count, active_requested=requested, active_charged=charged,
        excess_count=len(excess),
        largest_excess=sorted(excess, key=lambda x: x["excess_over_512_charge"], reverse=True)[:16],
        selected_count=len(selected), selected=selected[:16],
    )


def _finish_phase(phases, name):
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    phases[name] = dict(
        peak=torch.cuda.max_memory_allocated(), reserved_peak=torch.cuda.max_memory_reserved(),
        allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
        driver_free=free, total=total, allocator=_allocator_evidence(),
    )
    # The whole attempt maximum is preserved as max(phases[*].peak), never discarded.
    torch.cuda.reset_peak_memory_stats()


@pytest.mark.skipif(os.environ.get("MEGATRON_PHASE_B_CAPACITY") != "1", reason="opt-in 2x40GiB gate")
@pytest.mark.parametrize("source_tp,target_tp", [(1, 2), (2, 1)])
def test_native_training_state_capacity(source_tp, target_tp, record_property, monkeypatch):
    assert torch.cuda.is_available() and Utils.world_size == 2
    assert torch.cuda.get_allocator_backend() == "native", "512-byte charge assumes native allocator"
    assert not os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "Use default allocator rounding for this gate"
    assert not os.environ.get("PYTORCH_ALLOC_CONF"), "Use default allocator rounding for this gate"
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    assert 38 * GIB <= total <= 41 * GIB, "Physical 40GiB-class GPUs required; do not fake the budget"
    Utils.initialize_model_parallel(source_tp, 1)
    try:
        source_pgs = ProcessGroupCollection.use_mpu_process_groups()
        model_parallel_cuda_manual_seed(1234)
        torch.cuda.reset_peak_memory_stats()
        source = _ddp(_capacity_model(source_pgs, False), source_pgs, False)
        source_optimizer, source_child = _optimizer(source, source_pgs, False)
        _step(source, source_optimizer, source_pgs, 0, micro_batch_size=2 // source_pgs.dp.size())
        torch.cuda.synchronize()
        warmup_peak = torch.cuda.max_memory_allocated()
        assert warmup_peak + total // 10 <= total
        control = copy.deepcopy(source_child.state_dict())
        control["state_initialized"] = True
        source_descriptors, source_bindings = describe_training_state(
            source.module, source_child, Utils.rank, source_pgs
        )
        with torch.no_grad():
            for descriptor in source_descriptors:
                source_bindings[descriptor.binding_key].fill_(_scalar(descriptor))
                _check_scalar(descriptor, source_bindings[descriptor.binding_key])
        source_storage = _ranges(list(source_bindings.values()) + [b.grad_data for b in source.buffers])
        payload_bytes = sum(n for _, n in source_storage)
        # In reverse, the physical large target (TP1) is near capacity, not the TP2 source.
        if source_tp == 1:
            assert payload_bytes >= 0.75 * total
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(target_tp, 1)
        target_pgs = ProcessGroupCollection.use_mpu_process_groups()
        model_parallel_cuda_manual_seed(1234)
        destination = _ddp(_capacity_model(target_pgs, True), target_pgs, True)
        destinations, absent = describe_training_state(
            destination.module, None, Utils.rank, target_pgs,
            destination=True, ddp_buffers=destination.buffers,
        )
        assert not absent
        sources = [d for items in _gather(source_descriptors) for d in items]
        targets = [d for items in _gather(destinations) for d in items]
        service = NCCLCopyService()
        service._ensure_nccl_connected()
        verified = verify_training_state_replicas(
            sources, source_bindings, service=service,
            max_scratch_bytes=SCRATCH_BYTES, max_runs=RUN_LIMIT,
        )
        planning_start = time.monotonic()
        run_count = sum(len(_flat_runs(d, RUN_LIMIT)) for d in sources + targets)
        assert run_count <= RUN_LIMIT
        plans = plan_training_state_transfers(
            sources, targets, verified_replicas=verified, max_runs=RUN_LIMIT
        )
        geometry_seconds = time.monotonic() - planning_start
        source_units = {
            d.allocation_id: AllocationSpec(d.allocation_id, d.metadata.owner_rank, _charge(d.allocation_id[-1]))
            for d in sources
        }
        local_units = {}
        for descriptor in destinations:
            allocation = descriptor.allocation_id
            size = (destination.buffers[allocation[2]].numel * 2
                    if allocation[1] == "destination-model-buffer" else descriptor.numel * 4)
            local_units[allocation] = AllocationSpec(allocation, Utils.rank, _charge(size))
        target_units = [u for units in _gather(list(local_units.values())) for u in units]
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        initial = torch.cuda.memory_allocated()
        initial_reserved = torch.cuda.memory_reserved()
        initial_allocator = _allocator_evidence(source_bindings.values())
        free, total = torch.cuda.mem_get_info()
        gradients = sum(_charge(b.grad_data.untyped_storage().nbytes()) for b in source.buffers)
        delayed = sum(_charge(b.numel * 4) for b in destination.buffers) + WORKSPACE_BYTES
        snapshots = _gather((initial, free, total, gradients, delayed))
        arguments = dict(
            source_allocations=list(source_units.values()),
            destination_allocations=target_units,
            usable_bytes={r: x[0] + x[1] for r, x in enumerate(snapshots)},
            initial_live_bytes={r: x[0] + CONTROL_BYTES for r, x in enumerate(snapshots)},
            releasable_gradient_bytes={r: x[3] for r, x in enumerate(snapshots)},
            final_delayed_bytes={r: x[4] for r, x in enumerate(snapshots)},
            reserve_bytes={r: x[2] // 10 for r, x in enumerate(snapshots)},
            max_scratch_bytes=SCRATCH_BYTES,
        )
        # Real resident pressure, not a fabricated tiny budget. No training payload staging.
        pressure_bytes = free - total // 10 + SCRATCH_BYTES
        assert pressure_bytes > 0
        torch.cuda.reset_peak_memory_stats()
        pressure = torch.empty(pressure_bytes, dtype=torch.uint8, device="cuda")
        pressure.fill_(1)
        torch.cuda.synchronize()
        pressured = _gather(torch.cuda.memory_allocated())
        rejected_arguments = dict(
            arguments, initial_live_bytes={r: value + CONTROL_BYTES for r, value in enumerate(pressured)}
        )
        before = _ranges(source_bindings.values())
        with pytest.raises(ValueError, match="initial live state"):
            plan_training_state_schedule(sources, targets, plans, **rejected_arguments)
        assert not source._retired and source.backward_hook_handles
        assert before == _ranges(source_bindings.values())
        assert all(b.param_data is None and b.grad_data is None for b in destination.buffers)
        for descriptor in source_descriptors:
            _check_scalar(descriptor, source_bindings[descriptor.binding_key])
        pressure_peak = torch.cuda.max_memory_allocated()
        del pressure
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        positive_start = time.monotonic()
        phases, verifier_live = {}, {}
        positive_initial = torch.cuda.memory_allocated()
        verifier_bound = positive_initial + SCRATCH_BYTES + CONTROL_BYTES + arguments["reserve_bytes"][Utils.rank]
        assert all(_gather(verifier_bound <= arguments["usable_bytes"][Utils.rank])), "Verifier preflight exceeds physical budget"
        original_window = state_execution.execute_transfer_window

        def observe_verifier_window(*args, **kwargs):
            allocated = torch.cuda.memory_allocated()
            if allocated > verifier_live.get("allocated", -1):
                scratch = kwargs["dst_bindings"]
                verifier_live.update(
                    allocated=allocated,
                    scratch_requested=sum(t.numel() * t.element_size() for t in scratch.values()),
                    allocator=_allocator_evidence(scratch.values()),
                )
            return original_window(*args, **kwargs)

        # Observe verifier scratch while live, without changing allocation/transport.
        with monkeypatch.context() as patch:
            patch.setattr(state_execution, "execute_transfer_window", observe_verifier_window)
            verified_again = verify_training_state_replicas(
                sources, source_bindings, service=service,
                max_scratch_bytes=SCRATCH_BYTES, max_runs=RUN_LIMIT,
            )
        assert verified_again == verified
        _finish_phase(phases, "verification")
        verifier_peak = phases["verification"]["peak"]
        verifier_seconds = time.monotonic() - positive_start
        schedule = plan_training_state_schedule(sources, targets, plans, **arguments)
        whole_bound = max(verifier_bound, schedule.peak_bytes[Utils.rank])
        assert all(_gather(whole_bound <= schedule.usable_bytes[Utils.rank]))
        received, retirements = execute_training_state_schedule(
            schedule, source_ddp=source, source_descriptors=source_descriptors,
            source_bindings=source_bindings, destination_ddp=destination,
            destination_descriptors=destinations, service=service,
        )
        assert not source_bindings and retirements
        for event in retirements:
            assert event["storage_bytes_after"] == 0
            assert event["allocated_before"] - event["allocated_after"] >= _charge(event["original_storage_bytes"])
        for descriptor in destinations:
            _check_scalar(descriptor, received[descriptor.binding_key])
        _finish_phase(phases, "transfer_and_scalar_check")
        destination_optimizer, destination_child = _optimizer(destination, target_pgs, True)
        for name, parameter in destination.module.named_parameters():
            if f"master:{name}" in received:
                destination_child.bind_received_shard(
                    parameter, master=received[f"master:{name}"],
                    exp_avg=received[f"exp_avg:{name}"], exp_avg_sq=received[f"exp_avg_sq:{name}"], step=None,
                )
        destination.activate_deferred_buffers()
        destination_child.activate_received_state(control)
        activated_bytes = torch.cuda.memory_allocated()
        if target_tp == 1:
            assert activated_bytes >= 0.75 * total
        reused = _reused_bytes(source_storage, _ranges(list(received.values()) + [b.grad_data for b in destination.buffers]))
        _finish_phase(phases, "activation")
        loss = _step(destination, destination_optimizer, target_pgs, 1, micro_batch_size=2 // target_pgs.dp.size())
        torch.cuda.synchronize()
        _finish_phase(phases, "first_step")
        peak = max(stage["peak"] for stage in phases.values())
        destructive_peak = max(stage["peak"] for name, stage in phases.items() if name != "verification")
        final_free, _ = torch.cuda.mem_get_info()
        reserve = schedule.reserve_bytes[Utils.rank]
        measurement = dict(
            source_tp=source_tp, target_tp=target_tp, source_training_state_bytes=payload_bytes,
            initial=initial, initial_reserved=initial_reserved, total=total, free=free,
            final_allocated=torch.cuda.memory_allocated(), final_reserved=torch.cuda.memory_reserved(),
            final_driver_free=final_free, warmup_peak=warmup_peak,
            transition_peak=peak, transition_reserved_peak=max(s["reserved_peak"] for s in phases.values()),
            phases=phases, initial_allocator=initial_allocator, verifier_live=verifier_live,
            positive_initial=positive_initial, destructive_peak=destructive_peak,
            charged_initial=arguments["initial_live_bytes"][Utils.rank],
            control_allowance_bytes=CONTROL_BYTES,
            verifier_bound_including_reserve=verifier_bound,
            whole_admitted_bound_including_reserve=whole_bound,
            activated_bytes=activated_bytes, reused_address_bytes=reused,
            pressure_bytes=pressure_bytes, pressure_initial_bytes=pressured, pressure_peak=pressure_peak,
            verifier_peak=verifier_peak, verifier_seconds=verifier_seconds,
            positive_seconds=time.monotonic() - positive_start,
            admitted_peak_including_reserve=schedule.peak_bytes[Utils.rank], reserve=reserve,
            run_count=run_count, geometry_seconds=geometry_seconds,
            planning_cpu_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            retirements=retirements, loss=loss.item(),
        )
        record_property("phase_b_capacity", json.dumps(measurement))
        print(f"Phase B capacity rank={Utils.rank}: {json.dumps(measurement)}", flush=True)
        assert peak + reserve <= schedule.usable_bytes[Utils.rank]
        for name, stage in phases.items():
            phase_bound = verifier_bound if name == "verification" else schedule.peak_bytes[Utils.rank]
            assert stage["peak"] + reserve <= phase_bound, name
        assert peak + reserve <= whole_bound
    finally:
        Utils.destroy_model_parallel()
