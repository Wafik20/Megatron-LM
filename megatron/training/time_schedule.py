# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Pure elapsed-schedule contracts; the native controller owns rank-zero authority.

This module performs no training, distributed communication, sleeping, or I/O.
Normalize once, then reselect from the immutable intervals at every safe boundary.
"""

import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, Mapping, Sequence


@dataclass(frozen=True)
class TimeInterval:
    start_s: float
    end_s: float
    tp: int
    dp: int
    pp: int
    order: str
    micro_batch_size: int


@dataclass(frozen=True)
class Selection:
    index: int
    interval: TimeInterval
    past_end: bool


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer (not bool)")
    return value


def _finite_time(value, name):
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number (not bool)")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def normalize_schedule(
    entries: Sequence[Mapping],
    *,
    world_size: int,
    global_batch_size: int,
    num_layers: int | None = None,
    num_attention_heads: int | None = None,
    num_query_groups: int | None = None,
) -> tuple[TimeInterval, ...]:
    """Copy and validate contiguous zero-origin intervals without tolerances.

    Optional model dimensions enforce the plain noninterleaved GPT divisibility
    contract. Feature-scope and actual group membership checks belong to the
    native controller, not this pure input validator.
    """
    _positive_int(world_size, "world_size")
    _positive_int(global_batch_size, "global_batch_size")
    for name, value in (
        ("num_layers", num_layers),
        ("num_attention_heads", num_attention_heads),
        ("num_query_groups", num_query_groups),
    ):
        if value is not None:
            _positive_int(value, name)
    if not entries:
        raise ValueError("Schedule must contain at least one interval")
    fields = {"start_s", "end_s", "tp", "dp", "pp", "order", "micro_batch_size"}
    normalized = []
    previous_end = 0.0
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping) or set(entry) != fields:
            raise ValueError(f"Interval {index} requires exactly {sorted(fields)}")
        start = _finite_time(entry["start_s"], "start_s")
        end = _finite_time(entry["end_s"], "end_s")
        if start != previous_end or end <= start:
            raise ValueError("Intervals must be contiguous from zero with increasing ends")
        tp, dp, pp, mbs = (
            _positive_int(entry[name], name)
            for name in ("tp", "dp", "pp", "micro_batch_size")
        )
        if tp * dp * pp != world_size:
            raise ValueError("TP * DP * PP must equal world_size")
        if global_batch_size % (dp * mbs):
            raise ValueError("DP * micro_batch_size must divide global_batch_size")
        if num_layers is not None and num_layers % pp:
            raise ValueError("PP must divide num_layers")
        if num_attention_heads is not None and num_attention_heads % tp:
            raise ValueError("TP must divide num_attention_heads")
        if num_query_groups is not None and num_query_groups % tp:
            raise ValueError("TP must divide num_query_groups")
        order = entry["order"]
        if not isinstance(order, str) or sorted(order.split("-")) != ["cp", "dp", "ep", "pp", "tp"]:
            raise ValueError("order must be a permutation of tp-cp-ep-dp-pp")
        normalized.append(TimeInterval(start, end, tp, dp, pp, order, mbs))
        previous_end = end
    return tuple(normalized)


def validate_token_target(target: int, *, global_batch_size: int, seq_length: int) -> int:
    """Return the exact fixed-batch step budget, without rounding tokens."""
    _positive_int(target, "token_target")
    _positive_int(global_batch_size, "global_batch_size")
    _positive_int(seq_length, "seq_length")
    tokens_per_step = global_batch_size * seq_length
    if target % tokens_per_step:
        raise ValueError("Token target must be divisible by global_batch_size * seq_length")
    return target // tokens_per_step


def select_interval(schedule: tuple[TimeInterval, ...], elapsed: float) -> Selection:
    """Select current interval; expired entries are never replayed or stretched.

    Input is the result of normalize_schedule. After schedule end retain the
    final interval and signal past_end so the caller can warn once.
    """
    elapsed = _finite_time(elapsed, "elapsed")
    if elapsed < 0:
        raise ValueError("elapsed must be nonnegative")
    if not schedule:
        raise ValueError("Schedule must contain at least one interval")
    for index, interval in enumerate(schedule):
        if elapsed < interval.end_s:
            return Selection(index, interval, False)
    return Selection(len(schedule) - 1, schedule[-1], True)


def select_for_progress(
    schedule: tuple[TimeInterval, ...],
    elapsed: float,
    *,
    consumed_tokens: int,
    token_target: int,
) -> Selection | None:
    """Completion wins over all schedule decisions, including a pending switch."""
    _positive_int(token_target, "token_target")
    if type(consumed_tokens) is not int or consumed_tokens < 0:
        raise ValueError("consumed_tokens must be a nonnegative integer")
    if consumed_tokens >= token_target:
        return None
    return select_interval(schedule, elapsed)


def _as_utc(value, name):
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"{name} must be an aware ISO timestamp") from exc
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must include a timezone")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class ClockReading:
    elapsed_seconds: float
    utc_time: datetime
    trace_time: datetime | None


@dataclass(frozen=True)
class AttemptClock:
    """Attempt origin captured by the caller before initialization.

    Only rank zero should instantiate/use this clock for distributed decisions.
    UTC and trace mappings advance one second per monotonic second; later wall
    clock adjustments cannot move the schedule. Pairing two clock reads is not
    an atomic clock synchronization guarantee.
    """

    monotonic_origin: float
    utc_origin: datetime
    trace_start: datetime | None
    _monotonic: Callable[[], float] = field(repr=False, compare=False)

    @classmethod
    def start(
        cls,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        utc_now: Callable[[], datetime] | None = None,
        trace_start: datetime | str | None = None,
    ) -> "AttemptClock":
        origin = _finite_time(monotonic(), "monotonic origin")
        utc = _as_utc(utc_now() if utc_now is not None else datetime.now(timezone.utc), "UTC origin")
        trace = None if trace_start is None else _as_utc(trace_start, "trace_start")
        return cls(origin, utc, trace, monotonic)

    def read(self) -> ClockReading:
        elapsed = _finite_time(self._monotonic(), "monotonic reading") - self.monotonic_origin
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Monotonic reading precedes origin or exceeds finite range")
        delta = timedelta(seconds=elapsed)
        return ClockReading(
            elapsed,
            self.utc_origin + delta,
            None if self.trace_start is None else self.trace_start + delta,
        )
