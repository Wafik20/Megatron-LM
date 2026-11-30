# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Tensorless dense GPT/Adam ownership and flat-slice transfer planning.

Bindings are separate live, one-dimensional views. Never gather bindings with
``all_gather_object``. Replica equality requires a live boundary check, not an inference from
tensorless ownership metadata. ``verify_training_state_replicas`` provides that
non-destructive collective check.
"""

import heapq
import math
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass

import torch

from .shard_planner import _global_shape, _local_segments
from .utils import (
    ParameterMetadata,
    ReshardPlan,
    TransferOp,
    _build_layer_module_prefix_map,
    extract_param_metadata,
    named_persistent_buffers,
)


@dataclass(frozen=True)
class TrainingStateDescriptor:
    """One binding owns [flat_start, flat_stop) of the original TP-local param.

    ``allocation_id`` identifies the entire physical backing allocation, not a
    view. Destination IDs are symbolic until allocation. ``metadata.dtype`` is
    the model dtype; ``dtype`` is the binding dtype (FP32 for Adam).
    """

    metadata: ParameterMetadata
    state_kind: str
    canonical_name: str
    flat_start: int
    flat_stop: int
    binding_key: str
    allocation_id: tuple
    dtype: torch.dtype

    @property
    def numel(self):
        """Number of elements in the flat binding."""
        return self.flat_stop - self.flat_start

    @property
    def identity(self):
        """Logical identity shared by replicas and tied endpoints."""
        return self.canonical_name, self.state_kind


def _allocation_id(tensor, rank):
    storage = tensor.untyped_storage()
    return (rank, str(tensor.device), storage.data_ptr(), storage.nbytes())


def describe_training_state(
    model,
    optimizer,
    owner_rank,
    pg_collection,
    *,
    destination=False,
    state_initialized=True,
    ddp_buffers=None,
):
    """Describe an unwrapped native GPT and its native distributed Adam optimizer.

    A destination may be meta/deferred: gbuf ranges already computed by the
    native optimizer are authoritative and no CUDA allocation is performed.
    Source Adam moments must exist unless the caller explicitly establishes
    zero-update lazy state via ``state_initialized=False``. Scalar steps and
    optimizer control state are deliberately outside this payload interface.
    """
    descriptors, bindings = [], {}
    prefix_map = _build_layer_module_prefix_map(model)
    rank_cache = {}
    tied = bool(getattr(model, "share_embeddings_and_output_weights", False))
    if optimizer is None and not destination:
        raise ValueError("Source description requires the native optimizer")
    buffers_for_layout = optimizer.buffers if optimizer is not None else ddp_buffers
    if buffers_for_layout is None:
        raise ValueError("Meta destination requires deferred DDP buffers")
    if destination:
        from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

        owned_ranges = {}
        for buffer in buffers_for_layout:
            for buckets in DistributedOptimizer._build_gbuf_range_map(buffer).values():
                for bucket in buckets:
                    owned_ranges.update(bucket["param_map"])
    buffer_ids = {}
    for index, buffer in enumerate(buffers_for_layout):
        for param in buffer.param_index_map:
            buffer_ids[param] = (owner_rank, "destination-model-buffer", index)

    def append(meta, kind, canonical, start, stop, tensor, allocation_id):
        key = f"{kind}:{meta.name}"
        dtype = meta.dtype if kind in ("model", "buffer") else torch.float32
        if not destination:
            if tensor is None or tensor.is_meta or not tensor.is_contiguous():
                raise ValueError(f"{key}: missing or noncontiguous source payload")
            if tensor.dtype != dtype or tensor.numel() != stop - start:
                raise ValueError(f"{key}: source payload shape/dtype mismatch")
            allocation_id = _allocation_id(tensor, owner_rank)
            bindings[key] = tensor.detach().view(-1)
        descriptors.append(
            TrainingStateDescriptor(meta, kind, canonical, start, stop, key, allocation_id, dtype)
        )

    tensors = list(model.named_parameters())
    buffers = [(name, tensor) for name, _, _, tensor in named_persistent_buffers(model)]
    for name, param in tensors + buffers:
        is_buffer = name in {n for n, _ in buffers}
        meta = extract_param_metadata(
            param,
            name,
            owner_rank,
            pg_collection,
            layer_module_prefix_map=prefix_map,
            _rank_list_cache=rank_cache,
        )
        canonical = meta.resolved_name or name
        if tied and canonical in ("output_layer.weight", "embedding.word_embeddings.weight"):
            canonical = "embedding.word_embeddings.weight"
        append(
            meta,
            "buffer" if is_buffer else "model",
            canonical,
            0,
            param.numel(),
            param,
            buffer_ids.get(param, (owner_rank, "destination-model", name)),
        )
        if is_buffer or not param.requires_grad:
            continue
        if param.dtype != torch.bfloat16:
            raise ValueError("Training-state adapter supports BF16 model parameters only")
        if destination:
            if param not in owned_ranges:
                continue
            owned = owned_ranges[param]["param"]
            master, state = None, {}
        else:
            if param not in optimizer.model_param_gbuf_map:
                continue  # This DP rank owns no fragment, not missing optimizer state.
            owned = optimizer._get_model_param_range_map(param)["param"]
            group, order = optimizer.model_param_group_index_map[param]
            master = optimizer.shard_fp32_from_float16_groups[group][order]
            state = optimizer.optimizer.state.get(master, {})
        if not destination and not state_initialized and state:
            raise ValueError("Lazy Adam declaration conflicts with initialized state")
        for kind in ("master", "exp_avg", "exp_avg_sq"):
            if kind != "master" and not state_initialized:
                continue
            tensor = master if kind == "master" else state.get(kind)
            append(
                meta,
                kind,
                canonical,
                owned.start,
                owned.end,
                tensor,
                (owner_rank, "destination-adam", name, kind),
            )
    return descriptors, bindings


def _flat_runs(descriptor, max_runs):
    """Yield (global flat start, binding flat start, length) contiguous runs.

    Dense GPT uses vectors/matrices. Column-sharded matrices require one run
    per row/component, never one Python object per element. Full-width row
    blocks collapse algebraically without walking their rows.
    """
    meta = descriptor.metadata
    if meta.is_gtp or meta.is_ep or len(meta.shape) not in (1, 2):
        raise ValueError("Training-state geometry supports dense GPT vectors/matrices only")
    if any(size <= 0 for size in meta.shape):
        raise ValueError("Empty parameter shapes are unsupported")
    if not 0 <= descriptor.flat_start < descriptor.flat_stop <= math.prod(meta.shape):
        raise ValueError("Invalid owned flat interval")
    shape = _global_shape(meta)
    rows = _local_segments(meta, 0)
    runs = []

    def add(global_start, local_start, length):
        start = max(local_start, descriptor.flat_start)
        stop = min(local_start + length, descriptor.flat_stop)
        if start >= stop:
            return
        run = (global_start + start - local_start, start - descriptor.flat_start, stop - start)
        if runs and runs[-1][0] + runs[-1][2] == run[0] and runs[-1][1] + runs[-1][2] == run[1]:
            old = runs[-1]
            runs[-1] = (old[0], old[1], old[2] + run[2])
        else:
            if len(runs) >= max_runs:
                raise ValueError("Training-state contiguous-run metadata limit exceeded")
            runs.append(run)

    if len(shape) == 1:
        for row in rows:
            add(row.global_start, row.local_start, row.length)
    else:
        local_width, global_width = meta.shape[1], shape[1]
        columns = _local_segments(meta, 1)
        for row in rows:
            if len(columns) == 1 and columns[0].length == local_width == global_width:
                add(
                    row.global_start * global_width,
                    row.local_start * local_width,
                    row.length * local_width,
                )
                continue
            first_row = max(row.local_start, descriptor.flat_start // local_width)
            last_row = min(
                row.local_start + row.length, (descriptor.flat_stop - 1) // local_width + 1
            )
            # Each row/component is a real discontinuity in global storage.
            if (last_row - first_row) * len(columns) > max_runs + 2:
                raise ValueError("Training-state contiguous-run metadata limit exceeded")
            for local_row in range(first_row, last_row):
                global_row = row.global_start + local_row - row.local_start
                for column in columns:
                    add(
                        global_row * global_width + column.global_start,
                        local_row * local_width + column.local_start,
                        column.length,
                    )
    return sorted(runs)


def _authoritative_runs(descriptors, runs, verified, max_runs):
    """Sweep source endpoints; retain every disjoint DP fragment and check replicas."""
    events = defaultdict(list)
    entries = []
    for descriptor in descriptors:
        for global_start, local_start, length in runs[id(descriptor)]:
            index = len(entries)
            entries.append((descriptor, global_start, local_start))
            events[global_start].append((True, index))
            events[global_start + length].append((False, index))
    active, heap, result = set(), [], []
    points = sorted(events)
    for i, point in enumerate(points[:-1]):
        for adding, index in events[point]:
            if adding:
                active.add(index)
                descriptor = entries[index][0]
                heapq.heappush(
                    heap, (descriptor.metadata.owner_rank, descriptor.binding_key, index)
                )
            else:
                active.remove(index)
        while heap and heap[0][2] not in active:
            heapq.heappop(heap)
        end = points[i + 1]
        if not active:
            raise ValueError("Missing source state coverage")
        if len(active) > 1 and descriptors[0].identity not in verified:
            raise ValueError(
                f"Replica consistency prerequisite not verified: {descriptors[0].identity}"
            )
        descriptor, global_start, local_start = entries[heap[0][2]]
        result.append((point, end, descriptor, local_start + point - global_start))
        if len(result) > max_runs:
            raise ValueError("Training-state contiguous-run metadata limit exceeded")
    if (
        not points
        or points[0] != 0
        or points[-1] != math.prod(_global_shape(descriptors[0].metadata))
    ):
        raise ValueError("Missing source state coverage")
    return result


def plan_training_state_transfers(
    sources, destinations, *, verified_replicas=frozenset(), max_runs=100000
):
    """Return ordinary flat-binding ReshardPlans for all source/destination ranks.

    ``verified_replicas`` contains (canonical_name, state_kind) identities whose
    overlapping source values the caller has checked for equality *this boundary*.
    Merely declaring a parameter tied/replicated is not verification. A missing
    prerequisite rejects the plan before destructive mutation. No tensors are
    inspected or allocated here. ``max_runs`` bounds total input runs and output
    transfers; unsupported metadata growth is a hard preflight rejection.
    """
    if max_runs <= 0:
        raise ValueError("max_runs must be positive")
    sources, destinations = list(sources), list(destinations)
    groups = []
    runs = {}
    count = 0
    for side in (sources, destinations):
        grouped = defaultdict(list)
        seen = set()
        for descriptor in side:
            key = descriptor.metadata.owner_rank, descriptor.binding_key
            if key in seen:
                raise ValueError("Duplicate local training-state binding")
            seen.add(key)
            grouped[descriptor.identity].append(descriptor)
            runs[id(descriptor)] = _flat_runs(descriptor, max_runs)
            count += len(runs[id(descriptor)])
            if count > max_runs:
                raise ValueError("Training-state contiguous-run metadata limit exceeded")
        groups.append(grouped)
    src_groups, dst_groups = groups
    if src_groups.keys() != dst_groups.keys():
        raise ValueError("Source/destination state inventory mismatch (missing state)")
    plans = {d.metadata.owner_rank: ReshardPlan([], []) for d in sources + destinations}
    task_id = 0
    for batch_id, identity in enumerate(sorted(src_groups)):
        srcs, dsts = src_groups[identity], dst_groups[identity]
        reference = srcs[0]
        for descriptor in srcs + dsts:
            if _global_shape(descriptor.metadata) != _global_shape(reference.metadata):
                raise ValueError(f"{identity}: logical shape mismatch")
            if descriptor.dtype != reference.dtype:
                raise ValueError(f"{identity}: payload dtype mismatch")
        authoritative = _authoritative_runs(srcs, runs, verified_replicas, max_runs)
        # Destination union must also cover the logical tensor, though fanout is valid.
        _authoritative_runs(dsts, runs, {identity}, max_runs)
        source_ends = [run[1] for run in authoritative]
        for dst in sorted(dsts, key=lambda d: (d.metadata.owner_rank, d.binding_key)):
            pieces = []
            for start, local_start, length in runs[id(dst)]:
                end = start + length
                index = bisect_right(source_ends, start)
                position = start
                while position < end:
                    left, right, src, src_local = authoritative[index]
                    stop = min(end, right)
                    piece = (
                        src,
                        src_local + position - left,
                        local_start + position - start,
                        stop - position,
                    )
                    if (
                        pieces
                        and pieces[-1][0] is src
                        and pieces[-1][1] + pieces[-1][3] == piece[1]
                        and pieces[-1][2] + pieces[-1][3] == piece[2]
                    ):
                        old = pieces[-1]
                        pieces[-1] = (src, old[1], old[2], old[3] + piece[3])
                    else:
                        pieces.append(piece)
                    position = stop
                    index += 1
            if sum(p[3] for p in pieces) != dst.numel:
                raise ValueError("Incomplete or overlapping destination coverage")
            for src, src_start, dst_start, length in pieces:
                if task_id >= max_runs:
                    raise ValueError("Training-state transfer metadata limit exceeded")
                src_slice, dst_slice = (slice(src_start, src_start + length),), (
                    slice(dst_start, dst_start + length),
                )
                plans[src.metadata.owner_rank].send_ops.append(
                    TransferOp(
                        src.binding_key,
                        dst.metadata.owner_rank,
                        True,
                        src_slice,
                        dst_slice,
                        task_id=task_id,
                        batch_id=batch_id,
                    )
                )
                plans[dst.metadata.owner_rank].recv_ops.append(
                    TransferOp(
                        dst.binding_key,
                        src.metadata.owner_rank,
                        False,
                        dst_slice,
                        src_slice,
                        task_id=task_id,
                        batch_id=batch_id,
                    )
                )
                task_id += 1
    for plan in plans.values():
        plan.total_tasks = task_id
        plan.num_batches = len(src_groups)
    return plans


def verify_training_state_replicas(
    sources, source_bindings, *, service, max_scratch_bytes=64 * 1024 * 1024, max_runs=100000
):
    """Collectively check source overlaps without changing any source storage.

    All ranks provide identical full tensorless ``sources`` and only their local
    live bindings. Training must be quiescent until migration finishes. Returned
    identities may be passed to ``plan_training_state_transfers`` at this boundary
    only; they do not admit a destructive schedule. Disjoint Adam DP fragments
    are coverage, not replicas. Tied endpoints and partial overlaps are checked.

    Receives use bounded GPU scratch, never CPU/disk payload staging. The 64 MiB
    default is a provisional aggregate per-rank receive/comparison scratch cap,
    including an elementwise bool mask and 4096 bytes of comparison workspace.
    Receive and mask allocations are charged at 512-byte granularity. Communicator
    internals, control collectives, and allocator reservation are separate.
    Comparison uses explicit torch.eq output followed by torch.all, with the
    same equality semantics as torch.equal (NaNs therefore reject). Validation
    and mismatches fail on every group rank.
    """
    import hashlib

    from .copy_services.nccl_copy_service import NCCLCopyService
    from .execution import execute_transfer_window

    rank = torch.distributed.get_rank()
    sources = list(sources)
    error, signature, windows = None, None, None
    try:
        if not isinstance(service, NCCLCopyService):
            raise ValueError("Replica verification requires NCCLCopyService")
        # Provisional native-environment accounting, checked by the peak-memory
        # regression. Different allocator rounding/non-split behavior may require
        # a new admission bound; this is not a universal allocator guarantee.
        allocation_granularity = 512
        comparison_workspace = 4096
        minimum_cap = comparison_workspace + 2 * allocation_granularity
        if type(max_scratch_bytes) is not int or max_scratch_bytes < minimum_cap:
            raise ValueError(
                f"Replica scratch cap must be an integer of at least {minimum_cap} bytes"
            )

        # CUDA torch.equal may materialize a one-byte-per-element comparison
        # mask plus reduction scalars. These coexist with all window receives.
        def rounded_bytes(size):
            return (
                (size + allocation_granularity - 1) // allocation_granularity
            ) * allocation_granularity

        device = torch.device("cuda", torch.cuda.current_device())
        ranks = set(
            torch.distributed.get_process_group_ranks(
                service.group or torch.distributed.group.WORLD
            )
        )
        if any(d.metadata.owner_rank not in ranks for d in sources):
            raise ValueError("Source rank outside verification process group")
        local = {d.binding_key: d for d in sources if d.metadata.owner_rank == rank}
        if set(source_bindings) != set(local):
            raise ValueError("Source live binding inventory differs from descriptors")
        for key, descriptor in local.items():
            tensor = source_bindings[key]
            if (
                type(tensor) not in (torch.Tensor, torch.nn.Parameter)
                or tensor.device != device
                or tensor.layout != torch.strided
                or tensor.dtype not in (torch.bfloat16, torch.float32)
                or tensor.dtype != descriptor.dtype
                or tensor.shape != (descriptor.numel,)
                or not tensor.is_contiguous()
                or _allocation_id(tensor, rank) != descriptor.allocation_id
            ):
                raise ValueError(f"{key}: stale or unsupported source binding/storage")
        identities = frozenset(d.identity for d in sources)
        # Permission here selects authoritative coverage only. It is never exposed
        # to the caller until the original, untouched replicas actually compare.
        candidates = plan_training_state_transfers(
            sources, sources, verified_replicas=identities, max_runs=max_runs
        )
        sends = {
            op.task_id: (owner, op) for owner, plan in candidates.items() for op in plan.send_ops
        }
        receives = {
            op.task_id: (owner, op) for owner, plan in candidates.items() for op in plan.recv_ops
        }
        descriptors = {(d.metadata.owner_rank, d.binding_key): d for d in sources}
        windows, window, charges = [], [], defaultdict(int)
        comparison_masks = defaultdict(int)
        task_id = 0
        for original_id in sorted(sends):
            sender, send = sends[original_id]
            receiver, recv = receives[original_id]
            if (
                sender == receiver
                and send.param_name == recv.param_name
                and send.my_slice == recv.my_slice
            ):
                continue
            dtype = descriptors[receiver, recv.param_name].dtype
            itemsize = 2 if dtype == torch.bfloat16 else 4
            limit = max(
                allocation_granularity // itemsize,
                (
                    (max_scratch_bytes - comparison_workspace)
                    // (itemsize + 1)
                    // allocation_granularity
                )
                * allocation_granularity,
            )
            length = send.my_slice[0].stop - send.my_slice[0].start
            for offset in range(0, length, limit):
                count = min(limit, length - offset)
                nbytes = rounded_bytes(count * itemsize)
                mask_bytes = rounded_bytes(count)
                peak = (
                    charges[receiver]
                    + nbytes
                    + max(comparison_masks[receiver], mask_bytes)
                    + comparison_workspace
                )
                if window and (peak > max_scratch_bytes or len(window) >= 256):
                    windows.append(window)
                    window, charges = [], defaultdict(int)
                    comparison_masks = defaultdict(int)
                if task_id >= max_runs:
                    raise ValueError("Replica verification transfer metadata limit exceeded")
                window.append(
                    (
                        task_id,
                        sender,
                        receiver,
                        send.param_name,
                        recv.param_name,
                        send.my_slice[0].start + offset,
                        recv.my_slice[0].start + offset,
                        count,
                        dtype,
                    )
                )
                charges[receiver] += nbytes
                comparison_masks[receiver] = max(comparison_masks[receiver], mask_bytes)
                task_id += 1
        if window:
            windows.append(window)
        signature = hashlib.sha256(
            repr((sources, max_scratch_bytes, max_runs)).encode()
        ).hexdigest()
    except Exception as exc:
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
    controls = [None] * torch.distributed.get_world_size(group=service.group)
    torch.distributed.all_gather_object(controls, (error, signature), group=service.group)
    failures = [entry[0] for entry in controls if entry[0] is not None]
    if failures:
        raise RuntimeError("Replica verification validation failed: " + "; ".join(failures))
    if len({entry[1] for entry in controls}) != 1:
        raise RuntimeError("Replica verification metadata/cap differs across ranks")

    plan = ReshardPlan([], [])
    plan.total_tasks, plan.num_batches = task_id, max(2, len(windows))
    service.set_plan(plan)
    # One backing allocation is reused across windows. Explicit comparison output
    # avoids torch.equal's hidden mask allocation and allocator block reuse peaks.
    window_bytes = []
    for window in windows:
        receives = [(count, dtype) for _, _, receiver, _, _, _, _, count, dtype in window
                    if receiver == rank]
        receive_bytes = sum(rounded_bytes(count * (2 if dtype == torch.bfloat16 else 4))
                            for count, dtype in receives)
        mask_bytes = max((rounded_bytes(count) for count, _ in receives), default=0)
        window_bytes.append((receive_bytes, mask_bytes))
    backing_bytes = max((recv + mask for recv, mask in window_bytes), default=0)
    backing, allocation_error = None, None
    try:
        if backing_bytes:
            before = torch.cuda.memory_allocated(device)
            backing = torch.empty(backing_bytes, dtype=torch.uint8, device=device)
            charged = torch.cuda.memory_allocated(device) - before
            if charged + comparison_workspace > max_scratch_bytes:
                raise RuntimeError(
                    f"Replica scratch allocation charge {charged} plus comparison workspace "
                    f"{comparison_workspace} exceeds cap {max_scratch_bytes}"
                )
    except Exception as exc:
        allocation_error = f"rank {rank}: {type(exc).__name__}: {exc}"
    allocation_errors = [None] * torch.distributed.get_world_size(group=service.group)
    torch.distributed.all_gather_object(allocation_errors, allocation_error, group=service.group)
    failures = [entry for entry in allocation_errors if entry is not None]
    if failures:
        raise RuntimeError("Replica scratch admission failed: " + "; ".join(failures))

    matched = True
    for window, (receive_bytes, mask_bytes) in zip(windows, window_bytes):
        send_ops, recv_ops, scratch, comparisons = [], [], {}, []
        receive_offset = 0
        mask = backing[receive_bytes:receive_bytes + mask_bytes].view(torch.bool) if mask_bytes else None
        for tid, sender, receiver, src, dst, start, target, count, dtype in window:
            src_slice, dst_slice = (slice(start, start + count),), (slice(0, count),)
            key = str(tid)
            if sender == rank:
                send_ops.append(TransferOp(src, receiver, True, src_slice, dst_slice, task_id=tid))
            if receiver == rank:
                nbytes = count * (2 if dtype == torch.bfloat16 else 4)
                scratch[key] = backing[receive_offset:receive_offset + nbytes].view(dtype)
                receive_offset += rounded_bytes(nbytes)
                recv_ops.append(TransferOp(key, sender, False, dst_slice, src_slice, task_id=tid))
                comparisons.append((key, dst, target, count))
        execute_transfer_window(
            send_ops,
            recv_ops,
            src_bindings=source_bindings,
            dst_bindings=scratch,
            service=service,
            max_scratch_bytes=0,
        )
        for key, dst, target, count in comparisons:
            torch.eq(scratch[key], source_bindings[dst][target : target + count], out=mask[:count])
            equal = bool(torch.all(mask[:count]).item())
            matched = equal and matched  # Never short circuit later comparisons.
        scratch.clear()
    results = [None] * torch.distributed.get_world_size(group=service.group)
    torch.distributed.all_gather_object(results, matched, group=service.group)
    if not all(results):
        raise RuntimeError("Training-state source replica mismatch")
    return identities


def execute_training_state_schedule(
    schedule,
    *,
    source_ddp,
    source_descriptors,
    source_bindings,
    destination_ddp,
    destination_descriptors,
    service,
):
    """Execute an already globally admitted native training-state storage schedule.

    This destructive helper is NOT a complete migration entry point. The caller
    must quiesce training and check source replica equality at this boundary
    before planning/admission. Errors after retirement are terminal: stale source
    module/optimizer aliases intentionally point at zero-sized storage.

    ``source_bindings`` is consumed in place. Returned destination bindings own
    final storage. The final activate event is admission only: the caller must
    activate deferred DDP gradients, construct the native optimizer against final
    Parameters, bind received Adam shards, and activate saved control state.
    """
    from .copy_services.nccl_copy_service import NCCLCopyService
    from .execution import execute_transfer_window

    rank = torch.distributed.get_rank()

    def prepare_local():
        device = torch.device("cuda", torch.cuda.current_device())
        if not isinstance(service, NCCLCopyService):
            raise ValueError("Training-state execution requires ordinary NCCLCopyService")
        if source_ddp is destination_ddp or source_ddp._retired or destination_ddp._retired:
            raise ValueError("Execution requires distinct live source and deferred destination DDP")
        for ddp in (source_ddp, destination_ddp):
            config = ddp.ddp_config
            if (
                config.overlap_grad_reduce
                or config.overlap_param_gather
                or config.delay_wgrad_compute
                or not config.use_distributed_optimizer
                or config.num_distributed_optimizer_instances != 1
                or ddp.expert_parallel_buffers
            ):
                raise ValueError("Training-state execution requires ordinary non-overlap dense DDP")
            if any(buffer.nccl_ub or buffer.get_nccl_mem_pools() for buffer in ddp.buffers):
                raise ValueError("Registered NCCL buffer storage cannot be retired by this helper")
        if (
            not destination_ddp.defer_allocation
            or destination_ddp._deferred_buffers_active
            or any(
                buffer.param_data is not None or buffer.grad_data is not None
                for buffer in destination_ddp.buffers
            )
        ):
            raise ValueError("Destination must have entirely deferred parameter/gradient buffers")

        source = {d.binding_key: d for d in source_descriptors}
        destination = {d.binding_key: d for d in destination_descriptors}
        if len(source) != len(source_descriptors) or len(destination) != len(
            destination_descriptors
        ):
            raise ValueError("Duplicate local descriptors")
        if set(source_bindings) != set(source):
            raise ValueError("Source live binding inventory differs from descriptors")
        source_by_allocation, destination_by_allocation = defaultdict(list), defaultdict(list)
        for descriptors, grouped in (
            (source, source_by_allocation),
            (destination, destination_by_allocation),
        ):
            for descriptor in descriptors.values():
                if descriptor.metadata.owner_rank != rank:
                    raise ValueError("Runtime descriptors must be local")
                expected_dtype = (
                    torch.bfloat16 if descriptor.state_kind == "model" else torch.float32
                )
                if (
                    descriptor.state_kind not in ("model", "master", "exp_avg", "exp_avg_sq")
                    or descriptor.dtype != expected_dtype
                ):
                    raise ValueError(
                        "Runtime supports buffered BF16 model and FP32 Adam state only"
                    )
                grouped[descriptor.allocation_id].append(descriptor.binding_key)

        if any(
            getattr(param, "is_gtp_weight_remat", False) for param in source_ddp.params_with_grad
        ):
            raise ValueError("Source retirement does not support externally managed GTP hooks")
        source_buffer_ids = set()
        for buffer in source_ddp.buffers:
            if buffer.param_data is None or buffer.param_data.device != device:
                raise ValueError("Source DDP parameter storage is missing or on another device")
            source_buffer_ids.add(_allocation_id(buffer.param_data, rank))
            if (
                buffer.grad_data is not None
                and _allocation_id(buffer.grad_data, rank) in source_by_allocation
            ):
                raise ValueError("Source gradients alias transferable payload storage")
        for key, descriptor in source.items():
            tensor = source_bindings[key]
            if (
                tensor.device != device
                or tensor.dtype != descriptor.dtype
                or tensor.shape != (descriptor.numel,)
                or not tensor.is_contiguous()
                or _allocation_id(tensor, rank) != descriptor.allocation_id
                or not tensor.untyped_storage().resizable()
            ):
                raise ValueError(f"{key}: stale or unsupported source binding/storage")
            if descriptor.state_kind == "model":
                if descriptor.allocation_id not in source_buffer_ids:
                    raise ValueError("Unbuffered source model parameters are unsupported")
                param = source_ddp.module.get_parameter(descriptor.metadata.name)
                if (
                    param.data_ptr() != tensor.data_ptr()
                    or param.numel() != descriptor.numel
                    or descriptor.flat_start != 0
                ):
                    raise ValueError("Source model binding is not its native complete parameter")

        destination_buffers = {}
        for index, buffer in enumerate(destination_ddp.buffers):
            allocation_id = (rank, "destination-model-buffer", index)
            buffer_key = next(
                key
                for key, candidate in destination_ddp.buffers_by_key.items()
                if candidate is buffer
            )
            destination_buffers[allocation_id] = (buffer_key, buffer)
        for allocation_id, keys in destination_by_allocation.items():
            for key in keys:
                descriptor = destination[key]
                if descriptor.state_kind == "model":
                    if allocation_id not in destination_buffers:
                        raise ValueError("Unbuffered destination model parameters are unsupported")
                    _, buffer = destination_buffers[allocation_id]
                    param = destination_ddp.module.get_parameter(descriptor.metadata.name)
                    if (
                        param not in buffer.param_index_map
                        or not param.is_meta
                        or tuple(param.shape) != descriptor.metadata.shape
                        or descriptor.flat_start != 0
                        or descriptor.numel != param.numel()
                        or buffer.param_dtype != torch.bfloat16
                    ):
                        raise ValueError(
                            "Destination descriptor differs from native deferred layout"
                        )
                elif len(keys) != 1 or allocation_id != (
                    rank,
                    "destination-adam",
                    descriptor.metadata.name,
                    descriptor.state_kind,
                ):
                    raise ValueError(
                        "Adam destination allocation must own exactly one native shard"
                    )

        # Validate local lifetimes in the admitted global event stream before making
        # the source inert. No tensor dictionary is copied into this validation.
        retired, allocated = set(), set()
        kinds = [step.kind for step in schedule.steps]
        if (
            not kinds
            or kinds[0] != "retire_gradients"
            or kinds[-1] != "activate"
            or kinds.count("retire_gradients") != 1
            or kinds.count("activate") != 1
        ):
            raise ValueError("Invalid gradient-retirement/activation event order")
        for step in schedule.steps:
            allocation_id = step.allocation_id
            if step.kind == "allocate" and allocation_id[0] == rank:
                if allocation_id in allocated or allocation_id not in destination_by_allocation:
                    raise ValueError("Unexpected or duplicate destination allocation")
                allocated.add(allocation_id)
            elif step.kind == "retire" and allocation_id[0] == rank:
                if allocation_id in retired or allocation_id not in source_by_allocation:
                    raise ValueError("Unexpected or duplicate source retirement")
                retired.add(allocation_id)
            elif step.kind == "transfer":
                plan = step.plans[rank]
                for op in plan.send_ops:
                    if (
                        op.param_name not in source
                        or source[op.param_name].allocation_id in retired
                    ):
                        raise ValueError("Transfer references missing or already retired source")
                for op in plan.recv_ops:
                    if (
                        op.param_name not in destination
                        or destination[op.param_name].allocation_id not in allocated
                    ):
                        raise ValueError("Transfer references unallocated destination")
            elif step.kind not in ("allocate", "retire", "retire_gradients", "activate"):
                raise ValueError("Unknown training-state schedule event")
        if retired != set(source_by_allocation) or allocated != set(destination_by_allocation):
            raise ValueError("Schedule does not allocate/retire the complete local inventory")

        source_specs = {
            spec.allocation_id: spec
            for spec in schedule.source_allocations
            if spec.owner_rank == rank
        }
        destination_specs = {
            spec.allocation_id: spec
            for spec in schedule.destination_allocations
            if spec.owner_rank == rank
        }
        if set(source_specs) != set(source_by_allocation) or set(destination_specs) != set(
            destination_by_allocation
        ):
            raise ValueError("Admitted allocation inventory differs from runtime bindings")
        for allocation_id, spec in source_specs.items():
            key = source_by_allocation[allocation_id][0]
            if source_bindings[key].untyped_storage().nbytes() > spec.nbytes:
                raise ValueError("Source allocation charge is smaller than its backing storage")
        for allocation_id, spec in destination_specs.items():
            if allocation_id in destination_buffers:
                expected_bytes = destination_buffers[allocation_id][1].numel * 2
            else:
                expected_bytes = destination[destination_by_allocation[allocation_id][0]].numel * 4
            if expected_bytes > spec.nbytes:
                raise ValueError("Destination allocation charge is smaller than its native layout")
        ceiling = schedule.usable_bytes[rank] - schedule.reserve_bytes[rank]

        def check_allocated():
            allocated_bytes = torch.cuda.memory_allocated(device)
            if allocated_bytes > ceiling:
                raise RuntimeError(
                    f"Actual allocated {allocated_bytes} exceeds admitted ceiling {ceiling}"
                )
            return allocated_bytes

        torch.cuda.synchronize(device)
        check_allocated()
        service.set_plan(schedule.plans[rank])
        return (
            device,
            source_by_allocation,
            destination_by_allocation,
            destination_buffers,
            destination,
            check_allocated,
        )

    context, local_error = None, None
    try:
        context = prepare_local()
    except Exception as error:
        local_error = f"rank {rank}: {type(error).__name__}: {error}"
    # Only bounded control information crosses this collective. In particular,
    # the runtime context and live payload binding dictionaries remain local.
    errors = [None] * torch.distributed.get_world_size(group=service.group)
    torch.distributed.all_gather_object(errors, local_error, group=service.group)
    failures = [error for error in errors if error is not None]
    if failures:
        raise RuntimeError("Training-state local validation failed: " + "; ".join(failures))
    (
        device,
        source_by_allocation,
        destination_by_allocation,
        destination_buffers,
        destination,
        check_allocated,
    ) = context

    source_ddp.retire_for_redistribution()
    destination_bindings, measurements = {}, []
    for step_index, step in enumerate(schedule.steps):
        allocation_id = step.allocation_id
        if step.kind == "retire_gradients":
            torch.cuda.synchronize(device)
            source_ddp.offload_grad_buffers(synchronize=False, empty_cache=False)
        elif step.kind == "allocate" and allocation_id[0] == rank:
            keys = destination_by_allocation[allocation_id]
            if allocation_id in destination_buffers:
                buffer_key, buffer = destination_buffers[allocation_id]
                param_data = torch.zeros(buffer.numel, dtype=torch.bfloat16, device=device)
                destination_ddp.bind_param_buffer(buffer_key, param_data)
                for key in keys:
                    name = destination[key].metadata.name
                    destination_bindings[key] = (
                        destination_ddp.module.get_parameter(name).detach().view(-1)
                    )
                del param_data
            else:
                key = keys[0]
                destination_bindings[key] = torch.empty(
                    destination[key].numel, dtype=torch.float32, device=device
                )
        elif step.kind == "transfer":
            plan = step.plans[rank]
            execute_transfer_window(
                plan.send_ops,
                plan.recv_ops,
                src_bindings={
                    op.param_name: source_bindings[op.param_name] for op in plan.send_ops
                },
                dst_bindings={
                    op.param_name: destination_bindings[op.param_name] for op in plan.recv_ops
                },
                service=service,
                max_scratch_bytes=step.scratch_bytes.get(rank, 0),
            )
            torch.cuda.synchronize(device)
        elif step.kind == "retire" and allocation_id[0] == rank:
            torch.cuda.synchronize(device)
            keys = source_by_allocation[allocation_id]
            storage = source_bindings[keys[0]].untyped_storage()
            before = torch.cuda.memory_allocated(device)
            original_bytes = storage.nbytes()
            storage.resize_(0)
            if storage.nbytes() != 0:
                raise RuntimeError("Source backing allocation did not retire")
            for key in keys:
                del source_bindings[key]
            measurements.append(
                {
                    "step": step_index,
                    "allocation_id": allocation_id,
                    "original_storage_bytes": original_bytes,
                    "storage_bytes_after": storage.nbytes(),
                    "allocated_before": before,
                    "allocated_after": torch.cuda.memory_allocated(device),
                }
            )
            del storage
        check_allocated()
    torch.cuda.synchronize(device)
    return destination_bindings, measurements
