# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Native disk driver gates. Select an explicit world-size ID with torchrun.

CPU canonical checkpoint copies are an unmeasured correctness oracle. These tests
make no claim about production switching memory or indexed-data continuity.
"""

import copy
import gc
import os
import random
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
from transformer_engine.pytorch.optimizers import FusedAdam

import elastic_pretrain as driver
from megatron.core import parallel_state
from megatron.core.dist_checkpointing import (
    load_common_state_dict,
    load_plain_tensors,
    load_tensors_metadata,
)
from megatron.core.num_microbatches_calculator import destroy_num_microbatches_calculator
from megatron.core.rerun_state_machine import destroy_rerun_state_machine
from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
from megatron.training import get_args
from megatron.training.argument_utils import pretrain_cfg_container_from_args
from megatron.training.arguments import parse_and_validate_args
from megatron.training.checkpointing import save_checkpoint
from megatron.training.global_vars import (
    destroy_global_vars,
    initialize_runtime_services,
    set_run_config,
)
from megatron.training.initialize import initialize_megatron

ORDER = "tp-cp-ep-dp-pp"


@pytest.fixture(autouse=True)
def _isolated_training_globals():
    # Native destructors reset the one-shot bootstrap between cases; WORLD stays
    # owned by the distributed pytest session.
    destroy_global_vars()
    destroy_num_microbatches_calculator()
    destroy_rerun_state_machine()
    yield
    destroy_rerun_state_machine()
    destroy_num_microbatches_calculator()
    destroy_global_vars()


def _layout(tp=1, pp=1, mbs=1, order=ORDER):
    return dict(tp=tp, pp=pp, dp=dist.get_world_size() // (tp * pp),
                order=order, micro_batch_size=mbs)


def _bootstrap(monkeypatch, work, world_size, extra=()):
    assert int(os.environ["WORLD_SIZE"]) == world_size, "Select the matching GPU-count test ID"
    argv = [
        "disk-checkpoint-test", "--num-layers", "4", "--hidden-size", "32",
        "--num-attention-heads", "4", "--ffn-hidden-size", "64",
        "--seq-length", "8", "--max-position-embeddings", "8",
        "--micro-batch-size", "1", "--global-batch-size", "8",
        "--train-iters", "20", "--lr", "0.001", "--min-lr", "0.0001",
        "--lr-decay-style", "linear", "--lr-decay-iters", "20",
        "--tokenizer-type", "NullTokenizer", "--vocab-size", "64",
        "--make-vocab-size-divisible-by", "1", "--mock-data",
        "--bf16", "--use-distributed-optimizer", "--transformer-impl", "local",
        "--attention-backend", "unfused", "--rerun-mode", "disabled",
        "--position-embedding-type", "learned_absolute", "--hidden-dropout", "0",
        "--attention-dropout", "0", "--no-gradient-accumulation-fusion",
        "--no-masked-softmax-fusion", "--no-bias-gelu-fusion", "--no-bias-dropout-fusion",
        "--ckpt-format", "torch_dist", "--dist-ckpt-optim-fully-reshardable",
        "--save-interval", "1000", "--save", str(work / "initial"),
        "--seed", "1234", *extra,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    args = parse_and_validate_args()
    driver.validate_scope(args)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    set_run_config(pretrain_cfg_container_from_args(args))
    initialize_runtime_services(args, training=True)
    initialize_megatron(training=True, model_parallel_order=ORDER)
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    identity = str(device.uuid)
    identities = [None] * world_size
    dist.all_gather_object(identities, identity)
    assert len(set(identities)) == world_size, f"Ranks share a physical GPU: {identities}"
    print(f"DISK_DEVICE rank={dist.get_rank()} uuid={identity}")
    return get_args()


def _counters():
    return dict(attempted_steps=0, successful_steps=0, skipped_steps=0)


def _advance(runtime, args, counters, steps=1):
    start = args.iteration
    result = driver.run_phase(
        runtime, args, dict(start_step=start, end_step=start + steps, phase=1), counters)
    assert args.iteration == start + steps
    return result


def _clone(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_clone(item) for item in value)
    return copy.deepcopy(value)


def _equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            _equal(a, b)
    else:
        assert actual == expected


def _rng():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state().clone(),
            torch.cuda.get_rng_state().clone(), _clone(get_cuda_rng_tracker().get_states()))


def _restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    torch.cuda.set_rng_state(state[3])
    get_cuda_rng_tracker().set_states(state[4])


def _save_oracle(runtime, args, path):
    old_save = args.save
    args.save = str(path)
    try:
        save_checkpoint(args.iteration, runtime.model, runtime.optimizer, runtime.scheduler,
                        getattr(args, "num_floating_point_operations_so_far", 0),
                        checkpointing_context={})
    finally:
        args.save = old_save
    dist.barrier()
    checkpoint = path / f"iter_{args.iteration:07d}"
    metadata = load_tensors_metadata(checkpoint)
    loaded = load_plain_tensors(checkpoint)
    # Native load merges common state even for the plain-tensor helper. Select
    # exactly every canonical tensor advertised by native checkpoint metadata,
    # including model buffers; common runtime args contain changing paths.
    tensors = {key: loaded[key] for key in metadata}
    assert tensors and all(isinstance(value, torch.Tensor) for value in tensors.values())
    kinds = {}
    for kind in ("param", "fp32_param", "exp_avg", "exp_avg_sq"):
        prefix = f"optimizer.state.{kind}."
        kinds[kind] = {key[len(prefix):] for key in tensors if key.startswith(prefix)}
    masters = kinds["param"] | kinds["fp32_param"]
    assert masters, "Native oracle must include FP32 master tensors"
    assert masters == kinds["exp_avg"] == kinds["exp_avg_sq"], "Incomplete Adam tensor coverage"
    assert masters.issubset(tensors), "Every optimized tensor must also have model state"
    return tensors


def _controls(runtime):
    return _clone(dict(optimizer=runtime.optimizer.state_dict(),
                       scheduler=runtime.scheduler.state_dict()))


def _payload_refs(runtime):
    refs = [weakref.ref(runtime.optimizer)]
    for model in runtime.model:
        refs.append(weakref.ref(model))
        refs.extend(weakref.ref(param) for param in model.parameters())
    for child in runtime.optimizer.chained_optimizers:
        if child.optimizer is None:  # Native empty-owner stub.
            continue
        for group in child.optimizer.param_groups:
            refs.extend(weakref.ref(param) for param in group["params"])
        for state in child.optimizer.state.values():
            refs.extend(weakref.ref(value) for value in state.values()
                        if isinstance(value, torch.Tensor))
    return refs


def _assert_learned(runtime):
    masters, moments = [], []
    for child in runtime.optimizer.chained_optimizers:
        if child.optimizer is None:  # Native empty-owner stub.
            continue
        assert isinstance(child.optimizer, FusedAdam)
        for param, state in child.optimizer.state.items():
            masters.append(not torch.equal(param, param.bfloat16().float()))
            moments.append(bool(torch.count_nonzero(state["exp_avg"]).item()))
    learned = torch.tensor([any(masters), any(moments)], device="cuda", dtype=torch.int)
    dist.all_reduce(learned, op=dist.ReduceOp.MAX)
    assert learned.tolist() == [1, 1], "Need learned moments and non-BF16-reconstructible masters"


def _checkpoint_root(attempt):
    roots = sorted(p.parent for p in Path(attempt).rglob("latest_checkpointed_iteration.txt"))
    assert len(roots) == 1, roots
    return roots[0]


def _roundtrip(monkeypatch, work, world_size, target_tp, target_pp=1, extra=(),
               initial_tp=1, initial_pp=1, target_order=ORDER):
    args = _bootstrap(monkeypatch, work, world_size,
                      (*extra, "--tensor-model-parallel-size", str(initial_tp),
                       "--pipeline-model-parallel-size", str(initial_pp)))
    counters = _counters()
    runtime = driver.build_runtime(args)
    try:
        _advance(runtime, args, counters, 2)
        _assert_learned(runtime)
        source = _layout(initial_tp, initial_pp)
        target = _layout(target_tp, target_pp, order=target_order)
        boundary = _save_oracle(runtime, args, work / "oracle_boundary")
        boundary_controls = _controls(runtime)
        frozen_counters = copy.deepcopy(counters)
        source_iteration = args.iteration
        consumed = args.consumed_train_samples
        rng = _rng()
        refs = _payload_refs(runtime)
        original_build = driver.build_runtime
        builds = []

        def check_released(*a, **kw):
            gc.collect()
            assert all(ref() is None for ref in refs), "Source payload owner survived release"
            builds.append(True)
            return original_build(*a, **kw)

        with monkeypatch.context() as patch:
            patch.setattr(driver, "build_runtime", check_released)
            attempt = driver.create_attempt_directory(str(work / "switch"))
            transition = driver.checkpoint_roundtrip if source == target else driver.switch_runtime
            runtime, activation, metrics = transition(
                runtime, args, source, target, attempt, 1, counters, 0,
            )
        driver.finish_switch_measurement(metrics)  # Oracle allocations are not production telemetry.
        assert builds == [True]
        assert counters == frozen_counters
        assert args.iteration == source_iteration
        assert args.consumed_train_samples == consumed
        assert activation == int(source != target)
        assert dist.get_world_size() == world_size  # WORLD survives retirement.
        dist.barrier()
        ready = _save_oracle(runtime, args, work / "oracle_ready")
        _equal(ready, boundary)
        _equal(_controls(runtime), boundary_controls)
        if source == target:
            actual_rng = _rng()
            _equal(actual_rng[0], rng[0])
            assert np.array_equal(actual_rng[1][1], rng[1][1])
            _equal(actual_rng[2:], rng[2:])
        resume_rng = _rng()
        actual_steps = _advance(runtime, args, counters)["steps"]
        actual = _save_oracle(runtime, args, work / "oracle_actual_update")
        actual_controls = _controls(runtime)
        actual_counters = copy.deepcopy(counters)
        actual_consumed = args.consumed_train_samples
        driver.release_runtime(runtime)
        del runtime
        parallel_state.destroy_model_parallel(destroy_process_groups=True)
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=target["tp"],
            pipeline_model_parallel_size=target["pp"],
            order=target["order"],
        )
        driver.reconfigure_microbatches_for_phase(args, dist.get_rank())
        driver.observed_layout(target)

        # Independent native reload into the SAME target. No source-layout update
        # is used as a numerical reference across TP/DP arithmetic changes.
        switch_root = _checkpoint_root(work / "switch")
        common = load_common_state_dict(switch_root / f"iter_{source_iteration:07d}")
        expected = common["elastic_switch"]
        context = dict(elastic_switch_expected=expected, elastic_switch_validated=False)
        args.load = str(switch_root)
        runtime = driver.build_runtime(args, checkpointing_context=context)
        assert context["elastic_switch_validated"] is True
        counters = copy.deepcopy(frozen_counters)
        _restore_rng(resume_rng)
        reference_steps = _advance(runtime, args, counters)["steps"]
        assert len(actual_steps) == len(reference_steps) == 1
        for actual_step, reference_step in zip(actual_steps, reference_steps):
            for key in ("loss", "skipped", "iteration"):
                assert actual_step[key] == reference_step[key]
            # The logger broadcasts the final PP stage loss. Missing losses
            # become zero; this fixture must produce a finite positive CE loss.
            assert np.isfinite(actual_step["loss"]) and actual_step["loss"] > 0
        reference = _save_oracle(runtime, args, work / "oracle_reference_update")
        _equal(actual, reference)
        _equal(actual_controls, _controls(runtime))
        assert actual_counters == counters
        assert actual_consumed == args.consumed_train_samples
        # Repeated reverse/forward transitions at the same committed iteration
        # must create distinct native roots and preserve the learned state.
        if world_size > 1:
            for serial, (previous, destination) in enumerate(
                [(target, source), (source, target)], start=2
            ):
                before = _save_oracle(runtime, args, work / f"oracle_cycle_{serial}_before")
                before_controls = _controls(runtime)
                before_counters = copy.deepcopy(counters)
                cycle = driver.create_attempt_directory(str(work / f"cycle_{serial}"))
                runtime, activation, cycle_metrics = driver.switch_runtime(
                    runtime, args, previous, destination, cycle, serial, counters, activation,
                )
                driver.finish_switch_measurement(cycle_metrics)
                after = _save_oracle(runtime, args, work / f"oracle_cycle_{serial}_after")
                _equal(after, before)
                _equal(_controls(runtime), before_controls)
                assert counters == before_counters
                assert activation == serial
        print(f"DISK_GATE rank={dist.get_rank()} world={world_size} boundary=exact next_update=exact loss=exact")
    finally:
        if "runtime" in locals():
            driver.release_runtime(runtime)
        parallel_state.destroy_model_parallel(destroy_process_groups=True)


def _work(tmp_path, name):
    # Retained on failures and success. Rank-zero path is broadcast after WORLD init.
    # pytest temporary roots differ across torchrun processes, so use an explicit
    # shared scratch root supplied by the launcher, never a guessed node-local path.
    root = os.environ.get("DISK_SWITCH_TEST_DIR")
    assert root, "Set DISK_SWITCH_TEST_DIR to an attempt-unique shared directory"
    path = Path(root) / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_driver_same_layout_1gpu(monkeypatch, tmp_path):
    _roundtrip(monkeypatch, _work(tmp_path, "same-layout"), 1, 1)


def test_driver_tp_roundtrip_2gpu(monkeypatch, tmp_path):
    _roundtrip(monkeypatch, _work(tmp_path, "tp"), 2, 2)


def test_driver_tp_reverse_2gpu(monkeypatch, tmp_path):
    _roundtrip(monkeypatch, _work(tmp_path, "tp-reverse"), 2, 1, initial_tp=2)


def test_driver_pp_2gpu(monkeypatch, tmp_path):
    _roundtrip(monkeypatch, _work(tmp_path, "pp-two-gpu"), 2, 1, 2)


def test_driver_pp_reverse_2gpu(monkeypatch, tmp_path):
    _roundtrip(monkeypatch, _work(tmp_path, "pp-reverse-two-gpu"), 2, 1, initial_pp=2)


@pytest.mark.parametrize("target", [(1, 2), (2, 2)], ids=["pp", "tp-pp"])
def test_driver_pipeline_4gpu(monkeypatch, tmp_path, target):
    _roundtrip(monkeypatch, _work(tmp_path, f"pipeline-{target[0]}"), 4, *target)


@pytest.mark.parametrize("source", [(1, 2), (2, 2)], ids=["pp", "tp-pp"])
def test_driver_pipeline_reverse_4gpu(monkeypatch, tmp_path, source):
    _roundtrip(monkeypatch, _work(tmp_path, f"pipeline-reverse-{source[0]}"),
               4, 1, initial_tp=source[0], initial_pp=source[1])


def test_lazy_optimizer_rejected_1gpu(monkeypatch, tmp_path):
    work = _work(tmp_path, "lazy")
    args = _bootstrap(monkeypatch, work, 1)
    runtime = driver.build_runtime(args)
    try:
        refs = _payload_refs(runtime)
        attempt = driver.create_attempt_directory(str(work / "switch"))
        with pytest.raises((ValueError, RuntimeError), match="(?i)(uninitialized|missing|lazy|moment)"):
            driver.checkpoint_roundtrip(runtime, args, _layout(), _layout(), attempt,
                                        1, _counters(), 0)
        assert all(ref() is not None for ref in refs)
        assert not list((work / "switch").rglob("latest_checkpointed_iteration.txt"))
    finally:
        driver.release_runtime(runtime)
        parallel_state.destroy_model_parallel(destroy_process_groups=True)


def test_driver_order_only_4gpu(monkeypatch, tmp_path):
    _roundtrip(monkeypatch, _work(tmp_path, "order-only"), 4, 2,
               initial_tp=2, target_order="dp-tp-cp-ep-pp")


def test_driver_swiglu_untied_4gpu(monkeypatch, tmp_path):
    _roundtrip(monkeypatch, _work(tmp_path, "swiglu-untied"), 4, 2, 2,
               extra=("--swiglu", "--untie-embeddings-and-output-weights"))


def _record():
    return dict(schema_version=1, switch_serial=1, iteration=2,
                consumed_train_samples=16, consumed_valid_samples=0,
                attempted_steps=2, successful_steps=2, skipped_steps=0,
                seed=1234, data_seed=1234, rng_activation_serial=0,
                source_layout=dict(tp=1, pp=1, dp=1, order=ORDER,
                                   memberships=[dict(tp=[0], pp=[0], dp=[0])]),
                global_batch_size=8, seq_length=8)


@pytest.mark.parametrize("mutation", ["missing", "version", "iteration", "membership"],
                         ids=["missing", "unknown-version", "progress", "ordered-membership"])
def test_metadata_validation_1gpu(mutation):
    from megatron.training.checkpointing import _validate_elastic_switch_record

    assert int(os.environ["WORLD_SIZE"]) == 1
    expected = _record()
    actual = copy.deepcopy(expected)
    if mutation == "missing":
        del actual["seed"]
    elif mutation == "version":
        actual["schema_version"] = 2
    elif mutation == "iteration":
        actual["iteration"] += 1
    else:
        actual["source_layout"]["memberships"][0]["tp"] = [1]
    with pytest.raises(ValueError):
        _validate_elastic_switch_record(actual, expected)
    _validate_elastic_switch_record(expected, copy.deepcopy(expected))


def test_noop_mbs_before_learning_2gpu(monkeypatch, tmp_path):
    work = _work(tmp_path, "noop-mbs")
    args = _bootstrap(monkeypatch, work, 2)
    runtime = driver.build_runtime(args)
    counters = _counters()
    try:
        original = runtime
        progress = (args.iteration, args.consumed_train_samples)

        def forbidden_checkpoint(*args, **kwargs):
            pytest.fail("No-op/MBS-only path attempted checkpoint lifecycle")

        with monkeypatch.context() as patch:
            patch.setattr(driver, "checkpoint_roundtrip", forbidden_checkpoint)
            runtime, serial, _ = driver.switch_runtime(
                runtime, args, _layout(), _layout(), str(work), 1, counters, 0)
            assert runtime is original and serial == 0
            runtime, serial, _ = driver.switch_runtime(
                runtime, args, _layout(), _layout(mbs=2), str(work), 1, counters, 0)
            assert runtime is original and serial == 0
        assert progress == (args.iteration, args.consumed_train_samples)
        assert counters == _counters()
        assert args.micro_batch_size == 2
        _advance(runtime, args, counters)
        assert counters == dict(attempted_steps=1, successful_steps=1, skipped_steps=0)
        assert args.consumed_train_samples == 8
    finally:
        driver.release_runtime(runtime)
        parallel_state.destroy_model_parallel(destroy_process_groups=True)


def test_skipped_update_before_switch_2gpu(monkeypatch, tmp_path):
    work = _work(tmp_path, "skipped-update")
    args = _bootstrap(monkeypatch, work, 2)
    runtime = driver.build_runtime(args)
    counters = _counters()
    try:
        _advance(runtime, args, counters, 2)
        learned = _save_oracle(runtime, args, work / "learned")
        controls = _controls(runtime)
        with monkeypatch.context() as patch:
            patch.setattr(runtime.optimizer, "step", lambda: (False, None, None))
            _advance(runtime, args, counters)
        assert counters == dict(attempted_steps=3, successful_steps=2, skipped_steps=1)
        assert args.consumed_train_samples == 24
        _equal(_controls(runtime), controls)
        _equal(_save_oracle(runtime, args, work / "skipped"), learned)
        attempt = driver.create_attempt_directory(str(work / "switch"))
        runtime, serial, metrics = driver.switch_runtime(
            runtime, args, _layout(), _layout(tp=2), attempt, 1, counters, 0)
        driver.finish_switch_measurement(metrics)
        assert serial == 1
        assert counters == dict(attempted_steps=3, successful_steps=2, skipped_steps=1)
        assert args.iteration == 3 and args.consumed_train_samples == 24
        _equal(_save_oracle(runtime, args, work / "restored"), learned)
        _equal(_controls(runtime), controls)
    finally:
        driver.release_runtime(runtime)
        parallel_state.destroy_model_parallel(destroy_process_groups=True)


@pytest.mark.parametrize("stage", ["save", "load"])
def test_terminal_failure_1gpu(monkeypatch, tmp_path, stage):
    from megatron.training import checkpointing

    work = _work(tmp_path, f"failure-{stage}")
    args = _bootstrap(monkeypatch, work, 1)
    runtime = driver.build_runtime(args)
    counters = _counters()
    try:
        _advance(runtime, args, counters, 2)
        refs = _payload_refs(runtime)
        attempt = driver.create_attempt_directory(str(work / "switch"))

        def fail(*args, **kwargs):
            raise RuntimeError(f"injected-{stage}-failure")

        with monkeypatch.context() as patch:
            if stage == "save":
                patch.setattr(checkpointing, "save_checkpoint", fail)
            else:
                patch.setattr(driver, "build_runtime", fail)
            with pytest.raises(RuntimeError, match=f"injected-{stage}-failure"):
                driver.checkpoint_roundtrip(runtime, args, _layout(), _layout(), attempt,
                                            1, counters, 0)
        gc.collect()
        assert all((ref() is not None) == (stage == "save") for ref in refs)
        assert counters == dict(attempted_steps=2, successful_steps=2, skipped_steps=0)
        assert list(Path(attempt).glob("failed_switch_*_rank_*.json"))
    finally:
        driver.release_runtime(runtime)
        parallel_state.destroy_model_parallel(destroy_process_groups=True)
