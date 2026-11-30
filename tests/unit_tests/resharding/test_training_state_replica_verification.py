# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Two-rank NCCL source verification; tiny CPU payloads below are test oracles only."""

from dataclasses import replace

import pytest
import torch

from megatron.core.resharding.copy_services.nccl_copy_service import NCCLCopyService
from megatron.core.resharding.training_state import (
    _allocation_id,
    plan_training_state_transfers,
    verify_training_state_replicas,
)
from tests.unit_tests.resharding.test_training_state import descriptor, payload
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize(
    "failure", [None, "model", "exp_avg", "exp_avg_sq", "packed", "binding", "cap"]
)
def test_source_replica_verification(failure):
    assert torch.cuda.is_available()
    assert Utils.world_size == 2, "This gate requires exactly two GPUs"
    Utils.initialize_model_parallel(1, 1)
    try:
        rank = torch.distributed.get_rank()
        descriptions = []
        for owner in range(2):
            descriptions.append(
                descriptor(
                    owner,
                    (8, 8),
                    kind="model",
                    dtype=torch.bfloat16,
                    name="embedding" if owner == 0 else "output",
                )
            )
            for kind in ("exp_avg", "exp_avg_sq", "master"):
                # Moments overlap across a row boundary; master fragments do not.
                start = 0 if owner == 0 else (32 if kind == "master" else 29)
                stop = (32 if kind == "master" else 37) if owner == 0 else 64
                descriptions.append(descriptor(owner, (8, 8), kind=kind, start=start, stop=stop))
            descriptions.append(
                descriptor(
                    owner, (8, 4), tp=[0, 1], dim=1, stride=2, name="packed", canonical="packed"
                )
            )
        # A differently laid-out tied endpoint overlaps both packed TP shards.
        descriptions.append(descriptor(1, (8, 8), name="packed_endpoint", canonical="packed"))
        bindings, local, oracle = {}, [], {}
        global_tensor = torch.arange(64, dtype=torch.float32).reshape(8, 8)
        for desc in descriptions:
            if desc.metadata.owner_rank != rank:
                continue
            value = payload(global_tensor, desc).to(device="cuda", dtype=desc.dtype)
            if rank == 1 and (
                desc.state_kind == failure
                or (failure == "packed" and desc.binding_key == "master:packed_endpoint")
            ):
                value[0] += 1
            bindings[desc.binding_key] = value
            oracle[desc.binding_key] = (
                value.clone()
            )  # Tiny immutability oracle, not runtime staging.
            local.append(replace(desc, allocation_id=_allocation_id(value, rank)))
        gathered = [None, None]
        torch.distributed.all_gather_object(gathered, local)
        sources = [desc for group in gathered for desc in group]
        storage_before = {key: _allocation_id(value, rank) for key, value in bindings.items()}
        if failure == "binding" and rank == 1:
            bindings.pop("master:weight")
        service = NCCLCopyService()
        cap = 8704 if failure == "cap" and rank == 1 else 8192
        if failure:
            expected = (
                "validation failed"
                if failure == "binding"
                else ("metadata/cap differs" if failure == "cap" else "replica mismatch")
            )
            with pytest.raises(RuntimeError, match=expected):
                verify_training_state_replicas(
                    sources, bindings, service=service, max_scratch_bytes=cap
                )
        else:
            verified = verify_training_state_replicas(
                sources, bindings, service=service, max_scratch_bytes=cap
            )
            assert verified == frozenset(desc.identity for desc in sources)
            assert plan_training_state_transfers(sources, sources, verified_replicas=verified)
        for key, value in bindings.items():
            assert _allocation_id(value, rank) == storage_before[key]
            assert torch.equal(value, oracle[key])
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("mismatch", [False, True])
def test_large_bf16_verification_scratch_peak(mismatch, record_property):
    """Include torch.equal's temporary mask in the aggregate verification cap."""
    assert torch.cuda.is_available()
    assert Utils.world_size == 2, "This gate requires exactly two GPUs"
    Utils.initialize_model_parallel(1, 1)
    try:
        rank = torch.distributed.get_rank()
        # 128 MiB per replica exceeds the default cap and needs several chunks.
        value = torch.ones(64 * 1024 * 1024, dtype=torch.bfloat16, device="cuda")
        if mismatch and rank == 1:
            value[-1] = 2
        desc = descriptor(rank, (value.numel(),), kind="model", dtype=torch.bfloat16)
        desc = replace(desc, allocation_id=_allocation_id(value, rank))
        sources = [None, None]
        torch.distributed.all_gather_object(sources, desc)
        service = NCCLCopyService()
        service.run()  # Exclude one-time communicator initialization, not verification.
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        cap = 64 * 1024 * 1024
        if mismatch:
            with pytest.raises(RuntimeError, match="replica mismatch"):
                verify_training_state_replicas(
                    sources, {desc.binding_key: value}, service=service, max_scratch_bytes=cap
                )
        else:
            assert verify_training_state_replicas(
                sources, {desc.binding_key: value}, service=service, max_scratch_bytes=cap
            ) == frozenset({desc.identity})
        torch.cuda.synchronize()
        peak_delta = torch.cuda.max_memory_allocated() - baseline
        # Bounded two-rank metadata/error/result object collectives are control,
        # not receive/comparison payload scratch; explicitly allow 8 KiB here.
        control_allowance = 8192
        record_property("verification_peak_delta", peak_delta)
        record_property("verification_scratch_cap", cap)
        record_property("verification_control_allowance", control_allowance)
        unchanged = (
            _allocation_id(value, rank) == desc.allocation_id
            and bool(torch.all(value[:-1] == 1))
            and value[-1].item() == (2 if mismatch and rank == 1 else 1)
        )
        outcomes = [None, None]
        torch.distributed.all_gather_object(outcomes, (peak_delta, unchanged))
        assert all(peak <= cap + control_allowance for peak, _ in outcomes), outcomes
        assert all(intact for _, intact in outcomes), outcomes
    finally:
        Utils.destroy_model_parallel()
