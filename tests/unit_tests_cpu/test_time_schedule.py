# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU-only schedule contracts, isolated from training's eager CUDA imports.

Load the stdlib-only module by file: importing megatron.training executes its
runtime __init__.py. Placement outside unit_tests also avoids GPU/data fixtures.
"""

import importlib.util
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "megatron/training/time_schedule.py"
SPEC = importlib.util.spec_from_file_location("_time_schedule_cpu_test", MODULE_PATH)
schedule_api = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = schedule_api
SPEC.loader.exec_module(schedule_api)


def _entries():
    return [
        dict(start_s=0, end_s=10, tp=1, dp=4, pp=1,
             order="tp-cp-ep-dp-pp", micro_batch_size=1),
        dict(start_s=10, end_s=20, tp=2, dp=2, pp=1,
             order="dp-tp-cp-ep-pp", micro_batch_size=2),
        dict(start_s=20, end_s=30, tp=2, dp=1, pp=2,
             order="tp-cp-ep-pp-dp", micro_batch_size=4),
    ]


def _normalize(entries=None, **overrides):
    options = dict(world_size=4, global_batch_size=8, num_layers=4,
                   num_attention_heads=4, num_query_groups=4)
    options.update(overrides)
    return schedule_api.normalize_schedule(_entries() if entries is None else entries, **options)


def test_normalization_freezes_independent_intervals():
    entries = _entries()
    schedule = _normalize(entries)
    assert isinstance(schedule, tuple) and len(schedule) == 3
    entries[0]["tp"] = 99
    assert schedule[0].tp == 1
    with pytest.raises((AttributeError, TypeError)):
        schedule[0].tp = 2
    assert schedule[1].order == "dp-tp-cp-ep-pp"


@pytest.mark.parametrize("elapsed,index,past_end", [
    (0, 0, False), (9.999, 0, False), (10, 1, False),
    (19.999, 1, False), (20, 2, False), (29.999, 2, False),
    (30, 2, True), (1000, 2, True),
])
def test_interval_bounds_and_final_retention(elapsed, index, past_end):
    schedule = _normalize()
    selection = schedule_api.select_interval(schedule, elapsed)
    assert selection.index == index
    assert selection.interval == schedule[index]
    assert selection.past_end is past_end


@pytest.mark.parametrize("elapsed", [-1, float("nan"), float("inf"), True])
def test_invalid_elapsed_rejected(elapsed):
    with pytest.raises((ValueError, TypeError)):
        schedule_api.select_interval(_normalize(), elapsed)


@pytest.mark.parametrize("field,value", [
    ("start_s", True), ("end_s", False), ("end_s", float("nan")),
    ("end_s", float("inf")), ("start_s", -1), ("end_s", 0),
    ("tp", True), ("tp", 0), ("tp", 1.5), ("dp", False),
    ("dp", 3), ("pp", -1), ("micro_batch_size", True),
    ("micro_batch_size", 3), ("order", "tp-tp-dp-pp"),
    ("order", "tp-dp-unknown-pp"),
])
def test_invalid_interval_fields(field, value):
    entries = _entries()
    entries[0][field] = value
    with pytest.raises((ValueError, TypeError)):
        _normalize(entries)


@pytest.mark.parametrize("change", ["empty", "gap", "overlap", "nonzero-start", "missing", "step-schema"])
def test_invalid_schedule_structure(change):
    entries = _entries()
    if change == "empty":
        entries = []
    elif change == "gap":
        entries[1]["start_s"] = 11
    elif change == "overlap":
        entries[1]["start_s"] = 9
    elif change == "nonzero-start":
        entries[0]["start_s"] = 1
    elif change == "missing":
        del entries[0]["dp"]
    else:
        entries[0]["start_step"] = entries[0].pop("start_s")
    with pytest.raises((ValueError, TypeError)):
        _normalize(entries)


@pytest.mark.parametrize("options", [
    dict(world_size=3), dict(world_size=True), dict(global_batch_size=7),
    dict(global_batch_size=False), dict(num_layers=3),
    dict(num_attention_heads=3), dict(num_query_groups=3),
])
def test_model_world_and_batch_constraints(options):
    with pytest.raises((ValueError, TypeError)):
        _normalize(**options)


def test_expired_startup_and_rebuild_select_current_not_next():
    schedule = _normalize()
    # Startup has already consumed the first interval; rebuilding that target
    # consumes another interval. Neither decision catches up on expired work.
    initial = schedule_api.select_interval(schedule, 12)
    rebuilt = schedule_api.select_interval(schedule, 25)
    assert (initial.index, rebuilt.index) == (1, 2)
    assert schedule_api.select_interval(schedule, 45).interval == schedule[-1]


@pytest.mark.parametrize("target", [0, -64, 65, True, 128.5, float("inf")])
def test_invalid_token_target(target):
    with pytest.raises((ValueError, TypeError)):
        schedule_api.validate_token_target(target, global_batch_size=8, seq_length=8)


def test_exact_token_budget_and_completion_precedence():
    assert schedule_api.validate_token_target(192, global_batch_size=8, seq_length=8) == 3
    schedule = _normalize()
    assert schedule_api.select_for_progress(
        schedule, 1000, consumed_tokens=128, token_target=192).index == 2
    assert schedule_api.select_for_progress(
        schedule, float("nan"), consumed_tokens=192, token_target=192) is None


def test_attempt_clock_includes_initialization_and_rebuild_without_reset():
    now = [100.0]
    origin = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    trace = datetime(2020, 1, 1, 2, tzinfo=timezone(timedelta(hours=2)))
    utc_calls = []

    def utc_now():
        utc_calls.append(True)
        return origin

    clock = schedule_api.AttemptClock.start(
        monotonic=lambda: now[0], utc_now=utc_now, trace_start=trace)
    now[0] += 12  # Initialization happens after origin capture.
    initialized = clock.read()
    now[0] += 13  # Save/rebuild elapsed must not create a new origin.
    rebuilt = clock.read()
    assert (initialized.elapsed_seconds, rebuilt.elapsed_seconds) == (12, 25)
    assert initialized.utc_time == origin + timedelta(seconds=12)
    assert rebuilt.utc_time == origin + timedelta(seconds=25)
    assert rebuilt.trace_time == datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=25)
    assert rebuilt.trace_time - initialized.trace_time == timedelta(seconds=13)
    assert len(utc_calls) == 1
    assert schedule_api.select_interval(_normalize(), initialized.elapsed_seconds).index == 1
    assert schedule_api.select_interval(_normalize(), rebuilt.elapsed_seconds).index == 2


@pytest.mark.parametrize("trace", ["2020-01-01T00:00:00", datetime(2020, 1, 1), "not-a-time"])
def test_naive_or_invalid_trace_origin_rejected(trace):
    with pytest.raises((ValueError, TypeError)):
        schedule_api.AttemptClock.start(trace_start=trace)


def test_iso_trace_origin_and_optional_trace():
    origin = datetime(2026, 1, 1, tzinfo=timezone.utc)
    clock = schedule_api.AttemptClock.start(
        monotonic=lambda: 10, utc_now=lambda: origin, trace_start="2020-01-01T02:00:00+02:00")
    assert clock.read().trace_time == datetime(2020, 1, 1, tzinfo=timezone.utc)
    no_trace = schedule_api.AttemptClock.start(monotonic=lambda: 10, utc_now=lambda: origin)
    assert no_trace.read().trace_time is None


@pytest.mark.parametrize("consumed", [-1, True, 1.5])
def test_invalid_consumed_tokens(consumed):
    with pytest.raises((ValueError, TypeError)):
        schedule_api.select_for_progress(_normalize(), 0, consumed_tokens=consumed, token_target=192)


def test_unknown_keys_and_noncanonical_order_rejected():
    for field, value in (("extra", 1), ("order", " tp-cp-ep-dp-pp")):
        entries = _entries()
        entries[0][field] = value
        with pytest.raises((ValueError, TypeError)):
            _normalize(entries)


def test_naive_utc_origin_and_regressing_monotonic_rejected():
    with pytest.raises((ValueError, TypeError)):
        schedule_api.AttemptClock.start(utc_now=lambda: datetime(2026, 1, 1))
    now = [10]
    clock = schedule_api.AttemptClock.start(monotonic=lambda: now[0])
    now[0] = 9
    with pytest.raises(ValueError):
        clock.read()
