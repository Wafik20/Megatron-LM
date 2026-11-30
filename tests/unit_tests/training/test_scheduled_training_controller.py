# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Actual controller contracts with isolated runtime/collective seams.

These are control tests, not native pretrain payload-retirement acceptance.
"""

import gc
import random
import weakref
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

import elastic_pretrain as driver
import megatron.training as training
from megatron.training.scheduled_training import ScheduledTrainingController
from megatron.training.time_schedule import AttemptClock, normalize_schedule


@pytest.fixture
def controller(monkeypatch, tmp_path):
    args = SimpleNamespace(consumed_train_samples=0, seq_length=8, iteration=0, load=None)
    monkeypatch.setattr(training, "get_args", lambda: args)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "broadcast_object_list", lambda payload, src: None)
    monkeypatch.setattr(dist, "barrier", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    elapsed = [0.0]
    clock = AttemptClock.start(monotonic=lambda: elapsed[0],
                               utc_now=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc))
    entries = [dict(start_s=0, end_s=10, tp=1, pp=1, dp=1,
                    order="tp-cp-ep-dp-pp", micro_batch_size=1),
               dict(start_s=10, end_s=20, tp=1, pp=1, dp=1,
                    order="tp-cp-ep-dp-pp", micro_batch_size=2)]
    schedule = normalize_schedule(entries, world_size=1, global_batch_size=8)
    instance = ScheduledTrainingController(schedule, 128, clock, str(tmp_path), str(tmp_path))
    return instance, args, elapsed


def test_boundary_token_precedence_and_final_retention(controller):
    owner, args, elapsed = controller
    assert owner.boundary(0, 0) is False
    elapsed[0] = 10
    assert owner.boundary(0, 0) is True
    assert owner.pending_target["micro_batch_size"] == 2
    assert args.iteration == 0 and args.consumed_train_samples == 0
    owner.active_layout = dict(owner.pending_target)
    elapsed[0] = 25
    assert owner.boundary(0, 0) is False
    assert owner.boundary(0, 0) is False
    assert sum(event["kind"] == "schedule_end_retained" for event in owner.events) == 1
    args.consumed_train_samples = 16
    owner.active_layout = owner._layout(owner.schedule[0])
    assert owner.boundary(2, 1) is False
    assert owner.pending_target is None


def test_nonzero_rank_uses_broadcast_not_local_clock(controller, monkeypatch):
    owner, _, _ = controller
    monkeypatch.setattr(dist, "get_rank", lambda: 1)

    def forbidden_read():
        pytest.fail("Nonzero rank read its own decision clock")

    owner.clock = SimpleNamespace(read=forbidden_read)

    def broadcast(payload, src):
        assert src == 0
        payload[0] = dict(decision_serial=1, elapsed=12, utc="2026-01-01T00:00:12+00:00",
                          trace=None, index=1, past_end=False)

    monkeypatch.setattr(dist, "broadcast_object_list", broadcast)
    assert owner.boundary(0, 0) is True
    assert owner.pending_target["micro_batch_size"] == 2


def test_commit_uses_committed_progress_and_counts_skips(controller):
    owner, args, _ = controller
    for index, skipped in enumerate((False, True, False), start=1):
        args.iteration = index
        args.consumed_train_samples = index * 8
        owner.commit(skipped)
    assert owner.counters == dict(attempted_steps=3, successful_steps=2, skipped_steps=1)
    assert [event["next_sample_start"] for event in owner.events] == [8, 16, 24]
    assert args.consumed_train_samples == 24 and args.iteration == 3


class Payload:
    pass


def test_mbs_iterator_release_and_deferred_rng_activation(controller, monkeypatch):
    owner, args, elapsed = controller
    elapsed[0] = 12
    assert owner.boundary(0, 0)
    runtime = SimpleNamespace(model=Payload(), optimizer=Payload(), data_iterator=Payload())
    old_iterator = weakref.ref(runtime.data_iterator)
    model_ref, optimizer_ref = weakref.ref(runtime.model), weakref.ref(runtime.optimizer)
    captured = random.getstate()
    actions = []
    monkeypatch.setattr(driver, "capture_rng", lambda: random.getstate())
    monkeypatch.setattr(driver, "update_args_for_phase", lambda *a, **kw: actions.append("args"))
    monkeypatch.setattr(driver, "reconfigure_microbatches_for_phase", lambda *a: actions.append("microbatches"))
    monkeypatch.setattr(driver, "observed_layout", lambda target: {"memberships": [[0]]})

    def restore(args, state, changed, serial, memberships):
        assert changed is False and serial == 0
        random.setstate(state)
        actions.append("activate")

    monkeypatch.setattr(driver, "activate_rng", restore)

    def build_iterator():
        gc.collect()
        assert old_iterator() is None
        actions.append("iterator")
        random.random()  # Native iterator/preamble may consume model RNG.
        return Payload()

    def forbidden(*args, **kwargs):
        pytest.fail("MBS-only handoff constructed/checkpointed a model")

    monkeypatch.setattr(driver, "checkpoint_roundtrip", forbidden)
    returned = owner.transition(runtime, runtime_builder=forbidden, iterator_builder=build_iterator)
    assert returned is runtime
    assert runtime.model is model_ref() and runtime.optimizer is optimizer_ref()
    assert owner.rng_activation_serial == 0 and owner.switch_serial == 0
    assert owner._pending_rng is not None and actions == ["args", "microbatches", "iterator"]
    assert random.getstate() != captured
    random.random()  # Generation preamble before activate_rng.
    owner.activate_rng()
    assert random.getstate() == captured
    assert owner._pending_rng is None and actions[-1] == "activate"
    owner.activate_rng()
    assert actions.count("activate") == 1
    # Controller must not become a hidden payload owner after handoff.
    runtime_ref = weakref.ref(runtime.model)
    del returned, runtime
    gc.collect()
    assert runtime_ref() is None and optimizer_ref() is None


def test_pending_rng_is_independent_of_mutable_boundary(controller, monkeypatch):
    owner, _, _ = controller
    captured = {"state": [1, 2]}
    memberships = [[0]]
    owner._queue_rng(captured, False, 0, memberships)
    captured["state"].append(3)
    memberships[0].append(1)
    observed = []
    monkeypatch.setattr(driver, "activate_rng", lambda args, *state: observed.append(state))
    owner.activate_rng()
    assert observed == [({"state": [1, 2]}, False, 0, [[0]])]


def test_transition_without_handoff_fails(controller):
    owner, _, _ = controller
    with pytest.raises(RuntimeError, match="pending target"):
        owner.transition(None, runtime_builder=None, iterator_builder=None)


def test_real_native_train_returns_before_step_and_terminal_hooks(monkeypatch):
    """Call the actual native train function, not a copied/alternate step loop."""
    import importlib

    native = importlib.import_module("megatron.training.training")
    events = []
    args = SimpleNamespace(
        iteration=3, consumed_train_samples=24, train_samples=None, train_iters=10,
        seq_length=8, save=None, async_save=False, num_floating_point_operations_so_far=128,
        hybrid_context_parallel=False, overlap_grad_reduce=False, overlap_param_gather=False,
        gpu_sniff_test_interval=None, manual_gc=False, log_straggler=False,
        cuda_graph_impl="none", moe_expert_rank_capacity_factor=None,
        optimizer_cuda_graph=False, check_weight_hash_across_dp_replicas_interval=None,
    )
    cfg = SimpleNamespace(
        rl=SimpleNamespace(perform_rl_step=False),
        profiling=SimpleNamespace(run_workload_inspector_server=False, use_pytorch_profiler=False),
        logger=SimpleNamespace(log_throughput=False, log_energy=False, moe_routing_trace_path=None),
    )
    train_state = SimpleNamespace(iteration=3, num_floating_point_operations_so_far=128)
    timer = SimpleNamespace(start=lambda **kw: events.append("timer-start"),
                            stop=lambda **kw: events.append("timer-stop"), active_time=lambda: 0)
    callbacks = SimpleNamespace(trigger=lambda event, **kw: events.append(event))
    monkeypatch.setattr(native, "normalize_callbacks", lambda value: callbacks)
    for name, value in dict(get_args=args, get_run_config=cfg, get_train_state=train_state,
                            get_energy_monitor=None, get_one_logger=None,
                            get_rerun_state_machine=SimpleNamespace(current_iteration=3)).items():
        monkeypatch.setattr(native, name, lambda value=value: value)
    monkeypatch.setattr(native, "get_timers", lambda: lambda *a, **kw: timer)
    monkeypatch.setattr(native, "write_args_to_tensorboard", lambda: events.append("write-args"))
    monkeypatch.setattr(native, "get_attr_wrapped_model", lambda *a: None)
    monkeypatch.setattr(native, "get_num_microbatches", lambda: 1)
    monkeypatch.setattr(native, "get_forward_backward_func", lambda **kw: None)
    monkeypatch.setattr(native, "should_disable_forward_pre_hook", lambda args: False)
    monkeypatch.setattr(native, "print_datetime", lambda *a: None)
    for name in ("_end_otel_startup_span", "_start_otel_train_span", "_end_otel_train_span"):
        monkeypatch.setattr(native, name, lambda name=name: events.append(name))
    monkeypatch.setattr(native.one_logger_utils, "on_train_start", lambda **kw: events.append("logger-start"))

    def forbidden_step(*args, **kwargs):
        pytest.fail("Native train executed a step after an expired-target handoff")

    monkeypatch.setattr(native, "train_step", forbidden_step)

    class Model:
        def train(self):
            random.random()
            events.append("preamble")

    class Optimizer:
        def scale_loss(self, value):
            return value

    model, optimizer = Model(), Optimizer()
    model_ref, optimizer_ref = weakref.ref(model), weakref.ref(optimizer)
    config = SimpleNamespace(finalize_model_grads_func=None)
    captured = random.getstate()

    def activate():
        random.setstate(captured)
        events.append("activate")

    def boundary(iteration, flops):
        assert random.getstate() == captured
        assert (iteration, flops) == (3, 128)
        events.append("boundary")
        return True

    controller = SimpleNamespace(started=False, continuation={}, activate_rng=activate,
                                 boundary=boundary)
    for _ in range(2):
        result = native.train(
            forward_step_func=None, model=[model], optimizer=optimizer,
            opt_param_scheduler=None, train_data_iterator=None, valid_data_iterator=None,
            process_non_loss_data_func=None, config=config, checkpointing_context={},
            non_loss_data_func=None, callback_manager=callbacks, phase_controller=controller)
        assert result == (3, 128)
    assert events.count("on_train_start") == events.count("logger-start") == 1
    assert events.count("write-args") == 1
    assert events.count("preamble") == events.count("activate") == events.count("boundary") == 2
    assert events.count("timer-stop") == 2
    assert "on_train_end" not in events
    assert train_state.iteration == args.iteration == 3
    assert train_state.num_floating_point_operations_so_far == 128
    assert all(isinstance(value, (int, float, bool)) for value in controller.continuation.values())
    del config, model, optimizer
    gc.collect()
    assert model_ref() is None and optimizer_ref() is None
