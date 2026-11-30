# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Tensorless, fixed-order whole-allocation admission for training-state transfer."""

from collections import defaultdict
from dataclasses import dataclass, replace

import torch

from .copy_services.nccl_copy_service import NCCLCopyService
from .utils import ReshardPlan


@dataclass(frozen=True)
class AllocationSpec:
    """One indivisible physical allocation, possibly backing several bindings."""

    allocation_id: tuple
    owner_rank: int
    nbytes: int


@dataclass(frozen=True)
class ScheduleStep:
    """Execution instruction; retire requires synchronized completion first."""

    kind: str
    allocation_id: tuple | None
    plans: dict
    live_bytes: dict
    scratch_bytes: dict


@dataclass(frozen=True)
class TrainingStateSchedule:
    """Admitted instructions and the complete plan for CopyService.set_plan."""

    steps: tuple
    plans: dict
    peak_bytes: dict
    final_live_bytes: dict
    usable_bytes: dict
    reserve_bytes: dict
    source_allocations: tuple
    destination_allocations: tuple


def _element_size(descriptor):
    if descriptor.dtype == torch.bfloat16:
        return 2
    if descriptor.dtype == torch.float32:
        return 4
    raise ValueError("Training-state schedule supports BF16/FP32 only")


def _bounds(parts, size):
    if not isinstance(parts, tuple) or len(parts) != 1:
        raise ValueError("Schedule requires flat transfer slices")
    part = parts[0]
    if not isinstance(part, slice) or part.step not in (None, 1):
        raise ValueError("Schedule requires unit-stride slices")
    start = 0 if part.start is None else part.start
    stop = size if part.stop is None else part.stop
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= size:
        raise ValueError("Transfer slice out of range")
    return start, stop


def plan_training_state_schedule(
    sources,
    destinations,
    plans,
    *,
    source_allocations,
    destination_allocations,
    usable_bytes,
    initial_live_bytes,
    releasable_gradient_bytes,
    final_delayed_bytes,
    reserve_bytes,
    max_scratch_bytes,
    max_tasks_per_window=NCCLCopyService.TASK_WINDOW,
):
    """Admit sorted-source order, or reject *this ordering*, without mutation.

    Every byte map must contain exactly the admitted ranks. ``initial_live_bytes``
    includes all source allocations and releasable source gradients exactly once,
    plus any other existing live bytes. Destination allocations must not exist yet.
    ``usable_bytes`` is an absolute budget, not free memory. ``reserve_bytes`` is
    charged in addition to live bytes; do not also subtract it from that budget.
    ``final_delayed_bytes`` covers newly allocated destination gradients/control.

    Allocation IDs must be disjoint across source/destination and mutually sortable.
    Aliased descriptors share one spec. Their individual binding sizes are checked;
    physical offsets/alias validity remain the descriptor producer's responsibility.
    All destination bindings must have exactly-once receive coverage. Source replica
    bindings may have no consumers. The geometry planner establishes logical coverage
    and replica consistency before this allocation planner is called.

    Tasks are greedily batched within each source allocation. A conservative
    send-plus-receive scratch bound
    is charged even though ordinary flat contiguous bindings use direct transport.
    The executor must complete/synchronize each window before the next window and
    before retiring a whole source allocation. No view/chunk retires its parent.
    """
    ranks = set(usable_bytes)
    maps = (
        usable_bytes,
        initial_live_bytes,
        releasable_gradient_bytes,
        final_delayed_bytes,
        reserve_bytes,
    )
    if not ranks or any(type(r) is not int or r < 0 for r in ranks):
        raise ValueError("Budget ranks must be nonnegative integers")
    for values in maps:
        if set(values) != ranks or any(type(v) is not int or v < 0 for v in values.values()):
            raise ValueError("Byte maps must cover all ranks with nonnegative integer bytes")
    if type(max_scratch_bytes) is not int or max_scratch_bytes <= 0:
        raise ValueError("max_scratch_bytes must be a positive integer")
    if type(max_tasks_per_window) is not int or max_tasks_per_window <= 0:
        raise ValueError("max_tasks_per_window must be a positive integer")
    if not set(plans) <= ranks:
        raise ValueError("Plan rank missing from budgets")

    def units(specs):
        result = {}
        for spec in specs:
            if not isinstance(spec.allocation_id, tuple) or not spec.allocation_id:
                raise ValueError("Allocation ID must be a nonempty tuple")
            if spec.allocation_id in result:
                raise ValueError("Duplicate allocation spec")
            if spec.owner_rank not in ranks or type(spec.nbytes) is not int or spec.nbytes <= 0:
                raise ValueError("Allocation owner or size out of range")
            result[spec.allocation_id] = spec
        return result

    src_units, dst_units = units(source_allocations), units(destination_allocations)
    if src_units.keys() & dst_units.keys():
        raise ValueError("Source and destination allocations must be disjoint")
    try:
        source_order = sorted(src_units)
        sorted(dst_units)
    except TypeError as error:
        raise ValueError("Allocation IDs must be mutually sortable") from error

    def bindings(descriptors, allocations):
        result = {}
        for descriptor in descriptors:
            rank = descriptor.metadata.owner_rank
            key = rank, descriptor.binding_key
            if key in result:
                raise ValueError("Duplicate binding descriptor")
            unit = allocations.get(descriptor.allocation_id)
            if unit is None or unit.owner_rank != rank:
                raise ValueError("Missing allocation or allocation owner mismatch")
            if descriptor.numel <= 0 or descriptor.numel * _element_size(descriptor) > unit.nbytes:
                raise ValueError("Binding size exceeds whole allocation or is empty")
            result[key] = descriptor
        return result

    src, dst = bindings(sources, src_units), bindings(destinations, dst_units)
    sends, receives = {}, {}
    for rank, plan in plans.items():
        for ops, descriptors, tasks, sending in (
            (plan.send_ops, src, sends, True),
            (plan.recv_ops, dst, receives, False),
        ):
            for op in ops:
                if op.is_send != sending or type(op.task_id) is not int or op.task_id < 0:
                    raise ValueError("Invalid task direction or ID")
                if op.task_id in tasks:
                    raise ValueError("Duplicate transfer task ID")
                descriptor = descriptors.get((rank, op.param_name))
                if descriptor is None:
                    raise ValueError("Missing transfer binding descriptor")
                _bounds(op.my_slice, descriptor.numel)
                tasks[op.task_id] = rank, op, descriptor
    if sends.keys() != receives.keys():
        raise ValueError("Send/receive task coverage mismatch")
    consumers = defaultdict(list)
    coverage = defaultdict(list)
    for task_id in sorted(sends):
        srank, send, source = sends[task_id]
        drank, recv, destination = receives[task_id]
        sb = _bounds(send.my_slice, source.numel)
        db = _bounds(recv.my_slice, destination.numel)
        if (
            send.peer_rank != drank
            or recv.peer_rank != srank
            or _bounds(send.peer_slice, destination.numel) != db
            or _bounds(recv.peer_slice, source.numel) != sb
            or sb[1] - sb[0] != db[1] - db[0]
            or source.dtype != destination.dtype
            or source.identity != destination.identity
        ):
            raise ValueError("Transfer task pairing/coverage mismatch")
        coverage[drank, recv.param_name].append(db)
        consumers[source.allocation_id].append((srank, send, source, drank, recv, destination))
    for key, descriptor in dst.items():
        position = 0
        for start, stop in sorted(coverage[key]):
            if start != position:
                raise ValueError("Destination coverage mismatch: gap or overlap")
            position = stop
        if position != descriptor.numel:
            raise ValueError("Destination coverage mismatch: incomplete binding")

    live = dict(initial_live_bytes)
    for rank in ranks:
        required = sum(u.nbytes for u in src_units.values() if u.owner_rank == rank)
        required += releasable_gradient_bytes[rank]
        if live[rank] < required:
            raise ValueError("Initial live bytes omit source allocations or releasable gradients")
    peak = dict(live)
    steps = []
    full_plans = {rank: ReshardPlan([], []) for rank in sorted(ranks)}

    def admit(label, scratch=None):
        scratch = scratch or {}
        for rank in sorted(ranks):
            charged = live[rank] + scratch.get(rank, 0) + reserve_bytes[rank]
            peak[rank] = max(peak[rank], charged)
            if charged > usable_bytes[rank]:
                raise ValueError(
                    f"This ordering cannot fit: {label}, rank {rank}, required {charged} bytes, "
                    f"budget {usable_bytes[rank]} bytes, shortfall {charged - usable_bytes[rank]} bytes"
                )

    def emit(kind, allocation_id=None, window=None, scratch=None):
        admit(f"{kind} {allocation_id}", scratch)
        steps.append(ScheduleStep(kind, allocation_id, window or {}, dict(live), scratch or {}))

    admit("initial live state")
    for rank in ranks:
        live[rank] -= releasable_gradient_bytes[rank]
    emit("retire_gradients")

    def retire(allocation_id):
        unit = src_units[allocation_id]
        live[unit.owner_rank] -= unit.nbytes
        emit("retire", allocation_id)

    for allocation_id in source_order:
        if not consumers[allocation_id]:
            retire(allocation_id)
    allocated = set()
    next_task = 0
    next_batch = 0
    for allocation_id in source_order:
        tasks = consumers[allocation_id]
        if not tasks:
            continue
        needed = sorted({task[5].allocation_id for task in tasks} - allocated)
        for destination_id in needed:
            unit = dst_units[destination_id]
            live[unit.owner_rank] += unit.nbytes
            emit("allocate", destination_id)
            allocated.add(destination_id)
        window = {rank: ReshardPlan([], []) for rank in sorted(ranks)}
        scratch = {}
        window_tasks = 0

        def flush():
            nonlocal window, scratch, window_tasks, next_batch
            if window_tasks:
                emit("transfer", allocation_id, window, scratch)
                next_batch += 1
                window = {rank: ReshardPlan([], []) for rank in sorted(ranks)}
                scratch = {}
                window_tasks = 0

        for srank, send, source, drank, recv, destination in tasks:
            element_size = _element_size(source)
            multiplier = 2 if srank == drank else 1
            start, stop = _bounds(send.my_slice, source.numel)
            dst_start, _ = _bounds(recv.my_slice, destination.numel)
            offset = 0
            while offset < stop - start:
                if window_tasks >= max_tasks_per_window:
                    flush()
                count = stop - start - offset
                for rank in {srank, drank}:
                    headroom = usable_bytes[rank] - reserve_bytes[rank] - live[rank]
                    available = min(max_scratch_bytes, headroom) - scratch.get(rank, 0)
                    count = min(count, available // (multiplier * element_size))
                if count < 1:
                    if window_tasks:
                        flush()
                        continue
                    raise ValueError(f"This ordering cannot fit: transfer {allocation_id} scratch")
                ss = (slice(start + offset, start + offset + count),)
                ds = (slice(dst_start + offset, dst_start + offset + count),)
                batch_id = next_batch
                sop = replace(
                    send, my_slice=ss, peer_slice=ds, task_id=next_task, batch_id=batch_id
                )
                rop = replace(
                    recv, my_slice=ds, peer_slice=ss, task_id=next_task, batch_id=batch_id
                )
                window[srank].send_ops.append(sop)
                window[drank].recv_ops.append(rop)
                full_plans[srank].send_ops.append(sop)
                full_plans[drank].recv_ops.append(rop)
                scratch[srank] = scratch.get(srank, 0) + count * element_size
                scratch[drank] = scratch.get(drank, 0) + count * element_size
                next_task += 1
                window_tasks += 1
                offset += count
        flush()
        retire(allocation_id)
    # Include destination units with no bindings (for example padding-only storage).
    for allocation_id in sorted(dst_units.keys() - allocated):
        unit = dst_units[allocation_id]
        live[unit.owner_rank] += unit.nbytes
        emit("allocate", allocation_id)
    for rank in ranks:
        live[rank] += final_delayed_bytes[rank]
    emit("activate")
    for plan in full_plans.values():
        plan.total_tasks = next_task
        plan.num_batches = next_batch
    return TrainingStateSchedule(
        tuple(steps),
        full_plans,
        peak,
        dict(live),
        dict(usable_bytes),
        dict(reserve_bytes),
        tuple(src_units[key] for key in source_order),
        tuple(dst_units[key] for key in sorted(dst_units)),
    )
