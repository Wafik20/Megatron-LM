# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Learned MBS-only state and same-target next-update oracle; exactly two GPUs."""

import copy

import numpy as np
import pytest
import torch.distributed as dist

import elastic_pretrain as driver
from megatron.core import parallel_state
from megatron.training import checkpointing
from tests.unit_tests.resharding.test_disk_checkpoint_switch import (
    _advance,
    _assert_learned,
    _bootstrap,
    _clone,
    _controls,
    _counters,
    _equal,
    _isolated_training_globals,
    _layout,
    _restore_rng,
    _rng,
    _save_oracle,
    _work,
)


def _live_state(runtime):
    return _clone(dict(
        models=[model.state_dict() for model in runtime.model],
        masters=[[param for group in child.optimizer.param_groups for param in group["params"]]
                 if child.optimizer is not None else []
                 for child in runtime.optimizer.chained_optimizers],
        adam=[child.optimizer.state_dict() if child.optimizer is not None else {}
              for child in runtime.optimizer.chained_optimizers],
        controls=_controls(runtime),
    ))


@pytest.mark.parametrize("source_mbs,target_mbs", [(1, 2), (2, 1)], ids=["1-to-2", "2-to-1"])
def test_learned_mbs_only_2gpu(monkeypatch, tmp_path, source_mbs, target_mbs):
    work = _work(tmp_path, f"learned-mbs-{source_mbs}-to-{target_mbs}")
    args = _bootstrap(monkeypatch, work, 2, ("--micro-batch-size", str(source_mbs)))
    runtime = driver.build_runtime(args)
    counters = _counters()
    try:
        _advance(runtime, args, counters, 2)
        _assert_learned(runtime)
        # Independent native reference checkpoint exists BEFORE the no-I/O MBS
        # transition. It is an oracle only, never used by the tested switch.
        _save_oracle(runtime, args, work / "reference_boundary")
        boundary = _live_state(runtime)
        boundary_rng = _rng()
        boundary_counters = copy.deepcopy(counters)
        boundary_progress = (args.iteration, args.consumed_train_samples,
                             args.consumed_valid_samples, args.num_floating_point_operations_so_far)
        source, target = _layout(mbs=source_mbs), _layout(mbs=target_mbs)
        owners = (id(runtime), id(runtime.optimizer), tuple(map(id, runtime.model)))

        def forbidden(*args, **kwargs):
            pytest.fail("MBS-only switching must not save, load, or rebuild model state")

        with monkeypatch.context() as patch:
            patch.setattr(driver, "checkpoint_roundtrip", forbidden)
            patch.setattr(driver, "build_runtime", forbidden)
            patch.setattr(checkpointing, "save_checkpoint", forbidden)
            patch.setattr(checkpointing, "load_checkpoint", forbidden)
            runtime, serial, metrics = driver.switch_runtime(
                runtime, args, source, target, str(work), 1, counters, 7)
        assert owners == (id(runtime), id(runtime.optimizer), tuple(map(id, runtime.model)))
        assert serial == 7 and metrics["kind"] == "mbs-only"
        assert args.micro_batch_size == target_mbs
        assert boundary_progress == (args.iteration, args.consumed_train_samples,
                                     args.consumed_valid_samples, args.num_floating_point_operations_so_far)
        assert counters == boundary_counters
        _equal(_live_state(runtime), boundary)
        after_rng = _rng()
        _equal(after_rng[0], boundary_rng[0])
        assert after_rng[1][0] == boundary_rng[1][0]
        assert np.array_equal(after_rng[1][1], boundary_rng[1][1])
        assert after_rng[1][2:] == boundary_rng[1][2:]
        _equal(after_rng[2:], boundary_rng[2:])

        actual_step = _advance(runtime, args, counters)["steps"][0]
        actual_state = _live_state(runtime)
        actual_counters = copy.deepcopy(counters)
        actual_progress = (args.iteration, args.consumed_train_samples)
        driver.release_runtime(runtime)
        parallel_state.destroy_model_parallel(destroy_process_groups=True)
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1,
                                                 pipeline_model_parallel_size=1, order=target["order"])
        driver.reconfigure_microbatches_for_phase(args, dist.get_rank())
        args.load = str(work / "reference_boundary")
        runtime = driver.build_runtime(args, checkpointing_context={})
        counters = copy.deepcopy(boundary_counters)
        _restore_rng(boundary_rng)
        reference_step = _advance(runtime, args, counters)["steps"][0]
        for key in ("loss", "iteration", "skipped"):
            assert actual_step[key] == reference_step[key]
        assert np.isfinite(actual_step["loss"]) and actual_step["loss"] > 0
        _equal(actual_state, _live_state(runtime))
        assert actual_counters == counters
        assert actual_progress == (args.iteration, args.consumed_train_samples)
        print(f"MBS_GATE rank={dist.get_rank()} source={source_mbs} target={target_mbs} state=exact loss=exact")
    finally:
        driver.release_runtime(runtime)
        parallel_state.destroy_model_parallel(destroy_process_groups=True)
