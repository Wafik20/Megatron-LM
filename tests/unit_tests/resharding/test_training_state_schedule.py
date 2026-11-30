# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""CPU-only metadata checks; native GPU lifecycle is tested separately."""

from dataclasses import replace

import pytest

from megatron.core.resharding.training_state import plan_training_state_transfers
from megatron.core.resharding.training_state_schedule import (
    AllocationSpec,
    plan_training_state_schedule,
)
from tests.unit_tests.resharding.test_training_state import descriptor


def schedule(
    src,
    dst,
    *,
    budget=10000,
    scratch=64,
    final=0,
    gradients=0,
    reserve=0,
    src_units=None,
    dst_units=None,
    plans=None,
    task_cap=256,
):
    src = [replace(d, allocation_id=(d.metadata.owner_rank, "source", d.binding_key)) for d in src]
    dst = [replace(d, allocation_id=(d.metadata.owner_rank, "target", d.binding_key)) for d in dst]
    if src_units is None:
        src_units = [
            AllocationSpec(d.allocation_id, d.metadata.owner_rank, d.numel * 4) for d in src
        ]
    else:
        src = [replace(d, allocation_id=src_units[0].allocation_id) for d in src]
    if dst_units is None:
        dst_units = [
            AllocationSpec(d.allocation_id, d.metadata.owner_rank, d.numel * 4) for d in dst
        ]
    ranks = {d.metadata.owner_rank for d in src + dst}
    live = {r: sum(u.nbytes for u in src_units if u.owner_rank == r) + gradients for r in ranks}
    plans = plans if plans is not None else plan_training_state_transfers(src, dst)
    return plan_training_state_schedule(
        src,
        dst,
        plans,
        source_allocations=src_units,
        destination_allocations=dst_units,
        usable_bytes={r: budget for r in ranks},
        initial_live_bytes=live,
        releasable_gradient_bytes={r: gradients for r in ranks},
        final_delayed_bytes={r: final for r in ranks},
        reserve_bytes={r: reserve for r in ranks},
        max_scratch_bytes=scratch,
        max_tasks_per_window=task_cap,
    )


def test_fanout_retains_parent_through_last_consumer():
    result = schedule(
        [descriptor(0, (16,))], [descriptor(0, (16,)), descriptor(1, (16,))], scratch=16
    )
    steps = result.steps
    transfers = [i for i, step in enumerate(steps) if step.kind == "transfer"]
    retires = [i for i, step in enumerate(steps) if step.kind == "retire"]
    assert min(retires) > max(transfers)
    assert all(step.scratch_bytes.get(r, 0) <= 16 for step in steps for r in (0, 1))
    sends = {op.task_id: op for plan in result.plans.values() for op in plan.send_ops}
    receives = {op.task_id: op for plan in result.plans.values() for op in plan.recv_ops}
    assert sends.keys() == receives.keys()
    assert len(sends) == 12  # Eight local 2-element windows, four remote 4-element windows.
    assert result.final_live_bytes == {0: 64, 1: 64}


def test_cycle_fixed_order_feasible_and_infeasible():
    src = [
        descriptor(0, (16,), name="a", canonical="a"),
        descriptor(1, (16,), name="b", canonical="b"),
    ]
    dst = [
        descriptor(1, (16,), name="a", canonical="a"),
        descriptor(0, (16,), name="b", canonical="b"),
    ]
    result = schedule(src, dst, budget=144, scratch=16)
    assert result.peak_bytes == {0: 80, 1: 144}
    with pytest.raises(ValueError, match="This ordering cannot fit"):
        schedule(src, dst, budget=127)


def test_large_shared_embedding_parent_charged_once_and_never_partially_freed():
    src = [
        descriptor(0, (8,), name="embedding", canonical="embedding"),
        descriptor(0, (8,), name="layer", canonical="layer"),
    ]
    dst = [
        descriptor(0, (8,), name="embedding", canonical="embedding"),
        descriptor(0, (8,), name="layer", canonical="layer"),
    ]
    unit = AllocationSpec((0, "large-parent"), 0, 1024)
    result = schedule(src, dst, src_units=[unit], budget=1104, scratch=16)
    transfers = [s for s in result.steps if s.kind == "transfer"]
    assert all(s.live_bytes[0] == 1088 for s in transfers)
    assert sum(s.kind == "retire" for s in result.steps) == 1
    assert result.peak_bytes[0] == 1104
    with pytest.raises(ValueError, match="This ordering cannot fit"):
        schedule(src, dst, src_units=[unit], budget=1087)


def test_final_gradients_control_and_reserve_admission():
    src, dst = [descriptor(0, (16,))], [descriptor(0, (16,))]
    result = schedule(src, dst, budget=160, final=80, gradients=16, reserve=16)
    assert result.final_live_bytes == {0: 144}
    assert result.peak_bytes == {0: 160}
    assert result.steps[0].kind == "retire_gradients"
    assert result.steps[0].live_bytes == {0: 64}
    with pytest.raises(ValueError, match="activate"):
        schedule(src, dst, budget=159, final=80, gradients=16, reserve=16)


def test_zero_consumer_parent_retires_before_allocation():
    src, dst = [descriptor(0, (8,))], [descriptor(0, (8,))]
    units = [AllocationSpec((0, "used"), 0, 32), AllocationSpec((0, "unused"), 0, 1024)]
    result = schedule(src, dst, src_units=units, budget=1060)
    assert result.steps[1].kind == "retire"
    assert result.steps[1].allocation_id == (0, "unused")
    assert result.final_live_bytes == {0: 32}


def test_small_tasks_batch_and_task_cap():
    src = [descriptor(0, (1,), name=str(i), canonical=str(i)) for i in range(12)]
    dst = [descriptor(1, (1,), name=str(i), canonical=str(i)) for i in range(12)]
    unit = AllocationSpec((0, "parent"), 0, 48)
    result = schedule(src, dst, src_units=[unit], task_cap=5, scratch=64)
    windows = [s for s in result.steps if s.kind == "transfer"]
    assert [len(s.plans[0].send_ops) for s in windows] == [5, 5, 2]
    assert result.plans[0].num_batches == 3


@pytest.mark.parametrize("failure", ["missing", "duplicate", "coverage", "bounds", "unit"])
def test_malformed_inputs_reject_without_mutating_plans(failure):
    src, dst = [descriptor(0, (8,))], [descriptor(0, (8,))]
    plans = plan_training_state_transfers(src, dst)
    if failure == "missing":
        plans[0].send_ops[0].param_name = "missing"
    elif failure == "duplicate":
        plans[0].send_ops.append(plans[0].send_ops[0])
    elif failure == "coverage":
        plans[0].recv_ops.clear()
    elif failure == "bounds":
        plans[0].send_ops[0].my_slice = (slice(0, 9),)
    units = [AllocationSpec((0, "source"), 0, 1)] if failure == "unit" else None
    before = repr(plans)
    with pytest.raises(ValueError):
        schedule(src, dst, plans=plans, src_units=units)
    assert repr(plans) == before
