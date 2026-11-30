"""Opt-in stage timings for herbarium sheet processing.

The three permanent keys (detection_s, llm_s, total_s) are recorded by
process_sheet itself. This module adds the detailed breakdown, the batch log,
and the guards that keep a measurement failure from changing the result.
"""

from __future__ import annotations

import json
import logging
import math
import os
import queue
import sys
import threading
import time
from collections.abc import Callable
from contextvars import ContextVar, Token
from typing import Any, TypeGuard, TypeVar

_ENV = "MYVOUVIS_TIMING"
_ON = frozenset({"1", "true", "yes", "on"})

PERMANENT_KEYS = ("detection_s", "llm_s", "total_s")
_NULLABLE = frozenset({"llm_s", "unaccounted_s"})
_DETAILED_EXCLUSIVE = (
    "materialize_s",
    "select_label_s",
    "image_size_s",
    "typus_s",
    "crop_s",
    "dwc_s",
)
_BREAKDOWN = (
    "detect_copy_s",
    "detect_model_load_s",
    "detect_decode_s",
    "detect_preprocess_s",
    "detect_infer_s",
    "detect_nms_s",
    "detect_annotate_s",
    "detect_parse_s",
    "llm_b64_s",
    "llm_http_s",
    "llm_parse_s",
)
ALLOWED_KEYS = frozenset(
    (*PERMANENT_KEYS, *_DETAILED_EXCLUSIVE, "unaccounted_s", *_BREAKDOWN)
)
STAGE_NAMES = ALLOWED_KEYS
_BATCH_DURATIONS = ("s3_download_s", "compute_s", "db_save_s", "s3_cleanup_s")
_BATCH_STAGES = frozenset({"s3_download", "compute", "db_save", "s3_cleanup", *STAGE_NAMES})
_MAX_TIMING_BYTES = 4096
QUEUE_MAX = 64

_T = TypeVar("_T")

_BUCKET: ContextVar[TimingBucket | None] = ContextVar("pipeline_timing_bucket", default=None)
_FAILED: ContextVar[str | None] = ContextVar("pipeline_timing_failed_stage", default=None)

_stream: Any = sys.stdout
_queue: queue.Queue[dict[str, Any]] | None = None
_writer: threading.Thread | None = None
_writer_lock = threading.Lock()
_logging_unavailable = False
_logger_ready = False


class TimingBucket:
    """Per-sheet breakdown. Not the permanent detection/llm/total clocks."""

    def __init__(self) -> None:
        self.values: dict[str, float | None] = {}
        self.entered: set[str] = set()
        self.failed: set[str] = set()
        self.current: str | None = None
        self.token: Token[TimingBucket | None] | None = None


def timing_enabled() -> bool:
    """True only for MYVOUVIS_TIMING of 1, true, yes, or on."""
    try:
        raw = os.environ.get(_ENV, "")
        return raw.strip().casefold() in _ON
    except Exception:
        return False


def active_bucket() -> TimingBucket | None:
    try:
        return _BUCKET.get()
    except Exception:
        return None


def push_bucket() -> TimingBucket | None:
    try:
        clear_failure_stage()
        bucket = TimingBucket()
        bucket.token = _BUCKET.set(bucket)
        return bucket
    except Exception:
        return None


def _reset_bucket(token: Token[TimingBucket | None]) -> None:
    _BUCKET.reset(token)


def pop_bucket(bucket: TimingBucket | None) -> None:
    if bucket is None:
        return
    token = bucket.token
    if token is not None:
        try:
            _reset_bucket(token)
            return
        except Exception:
            pass
    try:
        _BUCKET.set(None)
    except Exception:
        pass


def note_failure_stage(name: str) -> None:
    try:
        if name in _BATCH_STAGES:
            _FAILED.set(name)
    except Exception:
        return


def take_failure_stage() -> str | None:
    name: str | None
    try:
        name = _FAILED.get()
    except Exception:
        name = None
    clear_failure_stage()
    if isinstance(name, str) and name in _BATCH_STAGES:
        return name
    return None


def clear_failure_stage() -> None:
    try:
        _FAILED.set(None)
    except Exception:
        return


def observe(bucket: TimingBucket | None, key: str, fn: Callable[[], _T]) -> _T:
    """Run fn once. Clock failures omit the key and never replace fn's outcome."""
    if bucket is None:
        return fn()
    start: float | None = None
    try:
        start = time.perf_counter()
        bucket.current = key
        bucket.entered.add(key)
    except Exception:
        start = None
        try:
            bucket.entered.add(key)
            bucket.failed.add(key)
        except Exception:
            pass
    try:
        return fn()
    finally:
        _finish_stage(bucket, key, start)


def _finish_stage(bucket: TimingBucket, key: str, start: float | None) -> None:
    try:
        if start is None:
            bucket.failed.add(key)
        else:
            dur = round(time.perf_counter() - start, 3)
            if isinstance(dur, float) and math.isfinite(dur):
                bucket.values[key] = dur
            else:
                bucket.failed.add(key)
    except Exception:
        try:
            bucket.failed.add(key)
        except Exception:
            pass
    try:
        if sys.exc_info()[1] is not None:
            note_failure_stage(key)
        else:
            bucket.current = None
    except Exception:
        pass


def _is_number(value: object) -> TypeGuard[int | float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, float) and not math.isfinite(value):
        return False
    return True


def _value_ok(key: str, value: object) -> bool:
    if value is None:
        return key in _NULLABLE
    return _is_number(value)


def _unaccounted(
    permanent: dict[str, float | None],
    bucket: TimingBucket,
) -> float | None:
    total = permanent.get("total_s")
    detection = permanent.get("detection_s")
    if not _is_number(total) or not _is_number(detection):
        return None
    llm = permanent.get("llm_s")
    if llm is not None and not _is_number(llm):
        return None
    acc = float(detection)
    if _is_number(llm):
        acc += float(llm)
    for key in _DETAILED_EXCLUSIVE:
        if key not in bucket.entered:
            continue
        measured = bucket.values.get(key)
        if key in bucket.failed or not _is_number(measured):
            return None
        acc += float(measured)
    remainder = round(float(total) - acc, 3)
    if remainder < -0.001:
        return None
    return remainder


def _within_size(payload: dict[str, float | None]) -> bool:
    try:
        encoded = json.dumps(payload)
    except (TypeError, ValueError):
        return False
    return len(encoded.encode("utf-8")) <= _MAX_TIMING_BYTES


def _detailed_ok(payload: dict[str, float | None]) -> bool:
    for key in PERMANENT_KEYS:
        if key not in payload or not _value_ok(key, payload[key]):
            return False
    for key, value in payload.items():
        if key not in ALLOWED_KEYS or not _value_ok(key, value):
            return False
    return _within_size(payload)


def assemble_timing(
    permanent: dict[str, float | None],
    bucket: TimingBucket | None,
) -> dict[str, float | None]:
    """Merge a breakdown into the three permanent keys, or keep those three."""
    base = dict(permanent)
    if bucket is None:
        return base
    try:
        merged: dict[str, float | None] = dict(base)
        for key, value in bucket.values.items():
            if key in PERMANENT_KEYS:
                continue
            merged[key] = value
        merged["unaccounted_s"] = _unaccounted(base, bucket)
        if _detailed_ok(merged):
            return merged
    except Exception:
        return base
    return base


def preflight_payload(
    payload: dict[str, Any],
    sanitize: Callable[[Any], Any],
) -> dict[str, Any]:
    """Drop a breakdown that the real serializer rejects. One shape, no insert."""
    try:
        timing = payload.get("timing")
        if not isinstance(timing, dict) or not any(k not in PERMANENT_KEYS for k in timing):
            return payload
        json.dumps(sanitize(payload))
        return payload
    except Exception:
        pass
    try:
        timing = payload.get("timing")
        reduced: dict[str, Any] = {}
        if isinstance(timing, dict):
            reduced = {k: timing[k] for k in PERMANENT_KEYS if k in timing}
        stripped = {k: v for k, v in payload.items() if k != "timing"}
        stripped["timing"] = reduced
        json.dumps(sanitize(stripped))
        return stripped
    except Exception:
        return payload


class BatchSummary:
    def __init__(self) -> None:
        self.n = 0
        self.sums: dict[str, float] = {}
        self.maxes: dict[str, float] = {}
        self.slowest: list[tuple[float, int]] = []

    def add(self, photo_id: int, timing: dict[str, Any]) -> None:
        self.n += 1
        for key, value in timing.items():
            if key in ("event", "failed_stage", "exception_type", "photo_id"):
                continue
            if not _is_number(value):
                continue
            number = float(value)
            self.sums[key] = self.sums.get(key, 0.0) + number
            current = self.maxes.get(key)
            self.maxes[key] = number if current is None else max(current, number)
        total = timing.get("total_s")
        if _is_number(total):
            self.slowest.append((float(total), int(photo_id)))
            self.slowest.sort(key=lambda item: item[0], reverse=True)
            del self.slowest[5:]

    def as_event(self) -> dict[str, Any]:
        return {
            "event": "batch_timing",
            "n": self.n,
            "sums": {k: round(v, 3) for k, v in self.sums.items()},
            "max": {k: round(v, 3) for k, v in self.maxes.items()},
            "slowest": [
                {"photo_id": photo_id, "total_s": round(total, 3)}
                for total, photo_id in self.slowest
            ],
        }


def sheet_event(
    photo_id: int,
    sheet_timing: dict[str, Any] | None,
    stages: dict[str, float],
    failed_stage: str | None,
    exception_type: str | None,
) -> dict[str, Any]:
    event: dict[str, Any] = {"event": "sheet_timing", "photo_id": int(photo_id)}
    if isinstance(sheet_timing, dict):
        for key, value in sheet_timing.items():
            if key in ALLOWED_KEYS and _value_ok(key, value):
                event[key] = value
    for key in _BATCH_DURATIONS:
        value = stages.get(key)
        if _is_number(value):
            event[key] = value
    if exception_type is not None:
        if isinstance(failed_stage, str) and failed_stage in _BATCH_STAGES:
            event["failed_stage"] = failed_stage
        else:
            event["failed_stage"] = "compute"
        event["exception_type"] = exception_type
    return event


def _configure_logger() -> logging.Logger:
    global _logger_ready
    logger = logging.getLogger("pipeline.timing")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if _logger_ready and logger.handlers:
        return logger
    handler = logging.StreamHandler(_stream)
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    _logger_ready = True
    return logger


def _write_item(item: dict[str, Any]) -> None:
    try:
        line = json.dumps(item)
    except (TypeError, ValueError):
        return
    try:
        _configure_logger().info(line)
    except Exception:
        return


def _writer_loop() -> None:
    local_queue = _queue
    if local_queue is None:
        return
    while True:
        try:
            item = local_queue.get()
        except Exception:
            continue
        _write_item(item)


def _ensure_writer() -> bool:
    global _queue, _writer, _logging_unavailable
    if _logging_unavailable:
        return False
    with _writer_lock:
        if _logging_unavailable:
            return False
        if _writer is not None and _writer.is_alive():
            return True
        if _writer is not None and not _writer.is_alive():
            _logging_unavailable = True
            return False
        try:
            _configure_logger()
            _queue = queue.Queue(maxsize=QUEUE_MAX)
            thread = threading.Thread(target=_writer_loop, name="pipeline-timing", daemon=True)
            thread.start()
            _writer = thread
            return True
        except Exception:
            _logging_unavailable = True
            return False


def emit(event: dict[str, Any]) -> None:
    """Non-blocking enqueue. Drops the event if the writer cannot take it."""
    try:
        if _logging_unavailable:
            return
        if not _ensure_writer():
            return
        if _writer is None or not _writer.is_alive() or _queue is None:
            return
        _queue.put_nowait(event)
    except queue.Full:
        return
    except Exception:
        return


def emit_batch(summary: BatchSummary) -> None:
    try:
        emit(summary.as_event())
    except Exception:
        return


def stamp(stages: dict[str, float], key: str, start: float | None) -> None:
    """Record one batch-stage duration. Never raises."""
    try:
        if start is None:
            return
        dur = round(time.perf_counter() - start, 3)
        if isinstance(dur, float) and math.isfinite(dur):
            stages[key] = dur
    except Exception:
        return


def begin() -> float | None:
    try:
        return time.perf_counter()
    except Exception:
        return None


def reset_timing_state() -> None:
    """Test helper. Does not join a blocked writer thread."""
    global _writer, _queue, _logging_unavailable, _logger_ready, _stream
    _logging_unavailable = False
    _queue = None
    _writer = None
    _logger_ready = False
    _stream = sys.stdout
    try:
        _BUCKET.set(None)
    except Exception:
        pass
    clear_failure_stage()
    logger = logging.getLogger("pipeline.timing")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
