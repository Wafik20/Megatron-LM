# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Native small-model transport/retirement gate, not near-capacity feasibility.

The independent deterministic GPU oracle establishes replica equality before
planning. Production arbitrary-state replica verification remains a separate gate.
"""

import copy
import hashlib
import json
import math

import pytest
import torch
import torch.distributed as dist

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.resharding.copy_services.nccl_copy_service import NCCLCopyService
from megatron.core.resharding.training_state import (
    describe_training_state,
    execute_training_state_schedule,
    plan_training_state_transfers,
)
from megatron.core.resharding.training_state_schedule import (
    AllocationSpec,
    plan_training_state_schedule,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.resharding.test_training_state import payload
from tests.unit_tests.resharding.test_training_state_nccl import (
    _assert_equal,
    _ddp,
    _model,
    _optimizer,
    _step,
)
from tests.unit_tests.test_utilities import Utils


def _gather(value):
    result = [None] * dist.get_world_size()
    dist.all_gather_object(result, value)
    return result


def _oracle(descriptor):
    # Independent native TP split/chunk oracle. Only tiny test payloads are materialized.
    meta = descriptor.metadata
    shape = list(meta.shape)
    if meta.is_tp:
        shape[meta.partition_dim] *= len(meta.tensor_parallel_group_ranks)
    offset = (
        int.from_bytes(hashlib.sha256(descriptor.canonical_name.encode()).digest()[:2], "little")
        % 31
    )
    values = (
        torch.arange(math.prod(shape), device="cuda", dtype=torch.float32) % 97
    ) / 10000 + offset / 1000
    if descriptor.state_kind == "exp_avg":
        values = values / 10
    elif descriptor.state_kind == "exp_avg_sq":
        values = values.square() + 0.1
    # model and master derive from the same high-precision values.
    return payload(values.reshape(shape), descriptor).to(descriptor.dtype)


def _charge(nbytes):
    # Test environment: native allocator default 512-byte rounding. Not a general allocator contract.
    return ((nbytes + 511) // 512) * 512


@pytest.mark.parametrize("source_tp,target_tp", [(1, 1), (1, 2), (2, 1)])
def test_native_state_redistribution(source_tp, target_tp, record_property):
    assert torch.cuda.is_available()
    assert Utils.world_size == 2, "This gate requires exactly two GPUs"
    Utils.initialize_model_parallel(source_tp, 1)
    try:
        source_pgs = ProcessGroupCollection.use_mpu_process_groups()
        model_parallel_cuda_manual_seed(1234)
        source = _ddp(_model(source_pgs, False), source_pgs, False)
        source_optimizer, source_child = _optimizer(source, source_pgs, False)
        _step(source, source_optimizer, source_pgs, 0, micro_batch_size=4 // source_pgs.dp.size())
        control = copy.deepcopy(source_child.state_dict())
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
        # Saved explicit source groups remain live; destination installs its own mesh.
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(target_tp, 1)
        destination_pgs = ProcessGroupCollection.use_mpu_process_groups()
        model_parallel_cuda_manual_seed(1234)
        destination = _ddp(_model(destination_pgs, True), destination_pgs, True)
        destination_descriptors, absent_bindings = describe_training_state(
            destination.module,
            None,
            Utils.rank,
            destination_pgs,
            destination=True,
            ddp_buffers=destination.buffers,
        )
        assert not absent_bindings
        # Separate tiny destination-layout oracle; its residency is included in
        # measurements, and this test is explicitly not the capacity gate.
        reference = _ddp(_model(destination_pgs, False), destination_pgs, False)
        reference_optimizer, reference_child = _optimizer(reference, destination_pgs, False)
        _step(
            reference,
            reference_optimizer,
            destination_pgs,
            0,
            micro_batch_size=4 // destination_pgs.dp.size(),
        )
        reference_descriptors, reference_bindings = describe_training_state(
            reference.module, reference_child, Utils.rank, destination_pgs
        )
        with torch.no_grad():
            for descriptor in reference_descriptors:
                reference_bindings[descriptor.binding_key].copy_(_oracle(descriptor))
        del reference_bindings
        all_sources = [d for items in _gather(source_descriptors) for d in items]
        all_destinations = [d for items in _gather(destination_descriptors) for d in items]
        # Every live source binding was compared exactly against the same independent oracle.
        plans = plan_training_state_transfers(
            all_sources, all_destinations, verified_replicas={d.identity for d in all_sources}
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
        service = NCCLCopyService()
        service._ensure_nccl_connected()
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
        # A single-rank bad binding must reject collectively before hooks/storage change.
        first_key = next(iter(source_bindings))
        original_binding = source_bindings[first_key]
        if Utils.rank == 0:
            source_bindings[first_key] = original_binding[:-1]
        with pytest.raises(RuntimeError):
            execute_training_state_schedule(
                schedule,
                source_ddp=source,
                source_descriptors=source_descriptors,
                source_bindings=source_bindings,
                destination_ddp=destination,
                destination_descriptors=destination_descriptors,
                service=service,
            )
        assert not source._retired
        assert source.backward_hook_handles
        source_bindings[first_key] = original_binding
        assert all(t.untyped_storage().nbytes() > 0 for t in source_bindings.values())
        del original_binding
        torch.cuda.reset_peak_memory_stats()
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
        assert retirements
        for retirement in retirements:
            assert retirement["storage_bytes_after"] == 0
            assert retirement["allocated_before"] - retirement["allocated_after"] >= _charge(
                retirement["original_storage_bytes"]
            )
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
        _assert_equal(reference, destination, reference_child, destination_child)
        expected_loss = _step(
            reference,
            reference_optimizer,
            destination_pgs,
            1,
            micro_batch_size=4 // destination_pgs.dp.size(),
        )
        loss = _step(
            destination,
            destination_optimizer,
            destination_pgs,
            1,
            micro_batch_size=4 // destination_pgs.dp.size(),
        )
        torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
        _assert_equal(reference, destination, reference_child, destination_child)
        torch.cuda.synchronize()
        measured_peak = torch.cuda.max_memory_allocated()
        assert measured_peak <= schedule.peak_bytes[Utils.rank]
        assert (
            measured_peak + schedule.reserve_bytes[Utils.rank] <= schedule.usable_bytes[Utils.rank]
        )
        measurement = {
            "source_tp": source_tp,
            "target_tp": target_tp,
            "peak": torch.cuda.max_memory_allocated(),
            "retirements": retirements,
            "loss": loss.item(),
        }
        record_property("phase_b_retirement", json.dumps(measurement))
        print(f"Phase B rank={Utils.rank}: {json.dumps(measurement)}")
    finally:
        Utils.destroy_model_parallel()
