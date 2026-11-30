# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Flat Adam fragments crossing rows and independently TP-sharded components."""

import math
import pickle
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from megatron.core.resharding.training_state import (
    TrainingStateDescriptor,
    describe_training_state,
    plan_training_state_transfers,
)
from megatron.core.resharding.utils import ParameterMetadata


def descriptor(
    rank,
    shape,
    *,
    tp=None,
    dim=0,
    stride=1,
    start=0,
    stop=None,
    kind="master",
    name="weight",
    canonical="weight",
    dtype=torch.float32,
):
    meta = ParameterMetadata(
        name,
        shape,
        torch.bfloat16,
        2,
        owner_rank=rank,
        is_tp=tp is not None,
        partition_dim=dim,
        partition_stride=stride,
        tensor_parallel_group_ranks=tp,
        resolved_name=canonical,
    )
    return TrainingStateDescriptor(
        meta,
        kind,
        canonical,
        start,
        math.prod(shape) if stop is None else stop,
        f"{kind}:{name}",
        (rank, name, kind),
        dtype,
    )


def payload(global_tensor, desc):
    """Independent TP oracle using split/chunk, then native DP flat slicing."""
    meta = desc.metadata
    local = global_tensor
    if meta.is_tp:
        tp_size = len(meta.tensor_parallel_group_ranks)
        rank = meta.tensor_parallel_group_ranks.index(meta.owner_rank)
        local = torch.cat(
            [
                component.chunk(tp_size, dim=meta.partition_dim)[rank]
                for component in global_tensor.chunk(meta.partition_stride, dim=meta.partition_dim)
            ],
            dim=meta.partition_dim,
        )
    return local.contiguous().view(-1)[desc.flat_start : desc.flat_stop].clone()


def check_transfer(src, dst, shape, verified=frozenset()):
    plans = plan_training_state_transfers(src, dst, verified_replicas=verified)
    global_tensor = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    source = {(d.metadata.owner_rank, d.binding_key): payload(global_tensor, d) for d in src}
    target = {(d.metadata.owner_rank, d.binding_key): torch.full((d.numel,), -1.0) for d in dst}
    seen = {key: torch.zeros_like(value) for key, value in target.items()}
    sends = {op.task_id: (rank, op) for rank, plan in plans.items() for op in plan.send_ops}
    for rank, plan in plans.items():
        for recv in plan.recv_ops:
            peer, send = sends[recv.task_id]
            assert recv.peer_rank == peer and send.peer_rank == rank
            assert send.my_slice == recv.peer_slice
            key = rank, recv.param_name
            target[key][recv.my_slice] = source[peer, send.param_name][send.my_slice]
            seen[key][recv.my_slice] += 1
    for desc in dst:
        key = desc.metadata.owner_rank, desc.binding_key
        assert torch.equal(target[key], payload(global_tensor, desc))
        assert torch.all(seen[key] == 1)
    return plans


@pytest.mark.parametrize("dim,stride", [(0, 1), (1, 1), (0, 2), (1, 2)])
def test_tp_dp_fragment_redistribution(dim, stride):
    shape = (8, 8)
    local_shape = (4, 8) if dim == 0 else (8, 4)
    src = []
    # TP2/DP2 -> TP1/DP4; DP boundary cuts a row and packed component.
    for rank in range(4):
        tp = [0, 1] if rank < 2 else [2, 3]
        start, stop = (0, 17) if rank < 2 else (17, 32)
        src.append(
            descriptor(rank, local_shape, tp=tp, dim=dim, stride=stride, start=start, stop=stop)
        )
    dst = [
        descriptor(rank, shape, start=start, stop=stop, name="pp_local.weight")
        for rank, (start, stop) in enumerate([(0, 9), (9, 31), (31, 48), (48, 64)])
    ]
    check_transfer(src, dst, shape)
    check_transfer(dst, src, shape)


def test_tied_fanout_and_untied_identity():
    src = [descriptor(0, (4, 4), name="embedding.word_embeddings.weight")]
    dst = [
        descriptor(0, (4, 4), name="embedding.word_embeddings.weight"),
        descriptor(1, (4, 4), name="output_layer.weight"),
    ]
    check_transfer(src, dst, (4, 4))
    untied = replace(dst[1], canonical_name="output_layer.weight")
    with pytest.raises(ValueError, match="inventory mismatch"):
        plan_training_state_transfers(src, [dst[0], untied])


def test_replica_prerequisite_and_deterministic_authority():
    src = [descriptor(1, (4, 4)), descriptor(0, (4, 4))]
    dst = [descriptor(2, (4, 4))]
    with pytest.raises(ValueError, match="Replica consistency prerequisite"):
        plan_training_state_transfers(src, dst)
    plans = check_transfer(src, dst, (4, 4), {("weight", "master")})
    assert not plans[1].send_ops
    assert len(plans[0].send_ops) == 1


def test_partial_replicas_do_not_drop_dp_fragments():
    src = [descriptor(0, (16,), stop=9), descriptor(1, (16,), start=7)]
    dst = [descriptor(2, (16,))]
    plans = check_transfer(src, dst, (16,), {("weight", "master")})
    assert sum(op.my_slice[0].stop - op.my_slice[0].start for op in plans[1].send_ops) == 7


@pytest.mark.parametrize("start,stop", [(1, 16), (0, 15), (0, 7)])
def test_missing_source_coverage(start, stop):
    with pytest.raises(ValueError, match="Missing source state coverage"):
        plan_training_state_transfers(
            [descriptor(0, (16,), start=start, stop=stop)], [descriptor(1, (16,))]
        )


def test_internal_coverage_gap():
    with pytest.raises(ValueError, match="Missing source state coverage"):
        plan_training_state_transfers(
            [descriptor(0, (16,), stop=7), descriptor(1, (16,), start=8)], [descriptor(2, (16,))]
        )


@pytest.mark.parametrize(
    "change,message",
    [
        (
            {
                "metadata": ParameterMetadata("weight", (8,), torch.bfloat16, 2, owner_rank=1),
                "flat_stop": 8,
            },
            "logical shape mismatch",
        ),
        ({"dtype": torch.bfloat16}, "payload dtype mismatch"),
        ({"state_kind": "exp_avg"}, "inventory mismatch"),
    ],
)
def test_mismatch_rejection(change, message):
    src = descriptor(0, (16,))
    dst = replace(descriptor(1, (16,)), **change)
    with pytest.raises(ValueError, match=message):
        plan_training_state_transfers([src], [dst])


def test_metadata_bound_and_full_width_coalescing():
    src = [descriptor(rank, (1000, 2), tp=[0, 1], dim=1) for rank in range(2)]
    with pytest.raises(ValueError, match="metadata limit"):
        plan_training_state_transfers(src, [descriptor(2, (1000, 4))], max_runs=100)
    src = [descriptor(rank, (1000, 4), tp=[0, 1]) for rank in range(2)]
    plans = plan_training_state_transfers(src, [descriptor(2, (2000, 4))], max_runs=10)
    assert plans[2].total_tasks == 2


@pytest.mark.parametrize("state_initialized", [False, True])
def test_meta_destination_uses_native_gbuf_ranges(monkeypatch, state_initialized):
    import megatron.core.resharding.training_state as training_state

    model = torch.nn.Linear(4, 4, bias=False, device="meta", dtype=torch.bfloat16)
    buffer = SimpleNamespace(
        param_index_map={model.weight: (0, 16, 0)},
        bucket_indices=[(0, 16)],
        param_dtype=torch.bfloat16,
        num_optimizer_shards=2,
        data_parallel_group=SimpleNamespace(rank=lambda: 1, size=lambda: 2),
    )
    monkeypatch.setattr(
        training_state,
        "extract_param_metadata",
        lambda p, n, r, pg, **kw: ParameterMetadata(
            n, tuple(p.shape), p.dtype, p.element_size(), owner_rank=r
        ),
    )
    descriptors, bindings = describe_training_state(
        model,
        None,
        1,
        None,
        destination=True,
        state_initialized=state_initialized,
        ddp_buffers=[buffer],
    )
    assert not bindings
    assert {d.state_kind for d in descriptors} == (
        {"model", "master", "exp_avg", "exp_avg_sq"} if state_initialized else {"model", "master"}
    )
    for desc in descriptors:
        if desc.state_kind == "model":
            assert (desc.flat_start, desc.flat_stop) == (0, 16)
            assert desc.allocation_id == (1, "destination-model-buffer", 0)
        else:
            assert (desc.flat_start, desc.flat_stop) == (8, 16)
    assert pickle.loads(pickle.dumps(descriptors)) == descriptors
