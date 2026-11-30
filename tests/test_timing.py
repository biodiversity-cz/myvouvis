from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

import pipeline.timing as timing
from bots.base.abstract import AbstractDatabot
from core.infrastructure.database.base_database import BaseDatabase
from pipeline.deps import PipelineDeps
from pipeline.sheet import process_sheet
from pipeline.timing import (
    PERMANENT_KEYS,
    TimingBucket,
    active_bucket,
    assemble_timing,
    observe,
    preflight_payload,
    reset_timing_state,
)
from pipeline.types import Detection, OutputMode
from settings import Settings


@pytest.fixture(autouse=True)
def _isolated_timing(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("MYVOUVIS_TIMING", raising=False)
    reset_timing_state()
    yield
    reset_timing_state()


def _png(tmp_path: Path) -> Path:
    img = tmp_path / "sheet.png"
    Image.new("RGB", (80, 60), color="white").save(img)
    return img


def _deps(
    detector: Any,
    llm: Any | None = None,
) -> PipelineDeps:
    def _llm(_data: bytes, _mime: str) -> dict[str, str]:
        return {"scientificName": "Bellis perennis"}

    return PipelineDeps(
        settings=Settings(openai_api_key="test"),
        detector=detector,
        llm=llm or _llm,
        label_category="label",
    )


def _label() -> Detection:
    return Detection(bbox=(10, 10, 40, 40), category="label", confidence=0.9)


def _permanent() -> dict[str, float | None]:
    return {"detection_s": 1.0, "llm_s": 2.0, "total_s": 4.0}


class _Sanitizer:
    def sanitize(self, obj: Any) -> Any:
        return BaseDatabase.sanitize(self, obj)


class _DB:
    def __init__(self, records: list[dict[str, Any]] | None = None) -> None:
        self.records = records if records is not None else [
            {"id": 7, "databot_thumb_filename": "a.jpg"}
        ]
        self.success: list[Any] = []
        self.errors: list[str] = []
        self._sanitizer = _Sanitizer()

    def fetch_records(self, databot_id: int) -> list[dict[str, Any]]:
        return self.records

    def save_success_result(self, databot_id: int, photo_id: int, result: Any) -> None:
        self.success.append(result)

    def save_error_result(self, databot_id: int, photo_id: int, message: str) -> None:
        self.errors.append(message)

    def sanitize(self, obj: Any) -> Any:
        return self._sanitizer.sanitize(obj)


class _S3:
    def __init__(self, cleanup_error: BaseException | None = None) -> None:
        self.cleanup_error = cleanup_error
        self.downloads = 0
        self.cleanups = 0

    def download_file(self, key: str) -> str:
        self.downloads += 1
        return "/tmp/sheet.jpg"

    def cleanup_file(self, path: str) -> None:
        self.cleanups += 1
        if self.cleanup_error is not None:
            raise self.cleanup_error


def _bot(db: _DB, s3: _S3, compute: Any) -> AbstractDatabot:
    class Bot(AbstractDatabot):
        def compute(self, image_local_path: str) -> dict[str, Any]:
            return compute(image_local_path)

    bot = Bot.__new__(Bot)
    bot.DB_ID = 1
    bot.DATABASE = db  # type: ignore[assignment]
    bot.s3storage = s3  # type: ignore[assignment]
    return bot


def test_flag_off_keeps_only_permanent_timing(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def detector(_path: Path) -> tuple[Detection, ...]:
        seen["bucket"] = active_bucket()
        return (_label(),)

    result = process_sheet(_png(tmp_path), deps=_deps(detector), output_mode=OutputMode.bbox)
    assert seen["bucket"] is None
    assert set(result.timing) == set(PERMANENT_KEYS)
    assert result.timing["llm_s"] is None
    assert timing._writer is None


def test_flag_on_adds_breakdown_and_does_not_emit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MYVOUVIS_TIMING", "1")
    events: list[dict[str, Any]] = []
    monkeypatch.setattr(timing, "emit", lambda event: events.append(event))

    def detector(_path: Path) -> tuple[Detection, ...]:
        assert active_bucket() is not None
        return (_label(),)

    result = process_sheet(_png(tmp_path), deps=_deps(detector), output_mode=OutputMode.full)
    assert events == []
    assert result.timing["llm_s"] is not None
    for key in ("select_label_s", "image_size_s", "typus_s", "crop_s", "dwc_s", "unaccounted_s"):
        assert key in result.timing
    assert "materialize_s" not in result.timing
    assert "llm_b64_s" not in result.timing


def test_bbox_flag_on_skips_llm_stages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MYVOUVIS_TIMING", "on")
    calls = {"n": 0}

    def detector(_path: Path) -> tuple[Detection, ...]:
        return (_label(),)

    def llm(_data: bytes, _mime: str) -> dict[str, str]:
        calls["n"] += 1
        return {"scientificName": "X"}

    result = process_sheet(
        _png(tmp_path),
        deps=_deps(detector, llm),
        output_mode=OutputMode.bbox,
    )
    assert calls["n"] == 0
    assert result.timing["llm_s"] is None
    assert "crop_s" not in result.timing
    assert "dwc_s" not in result.timing
    assert "select_label_s" in result.timing


def test_observe_clock_failures_call_fn_once(monkeypatch: pytest.MonkeyPatch) -> None:
    bucket = TimingBucket()
    calls = {"n": 0}

    def fn() -> str:
        calls["n"] += 1
        return "ok"

    def boom() -> float:
        raise RuntimeError("clock")

    monkeypatch.setattr(timing.time, "perf_counter", boom)
    assert observe(bucket, "crop_s", fn) == "ok"
    assert calls["n"] == 1
    assert "crop_s" not in bucket.values

    def exit_boom() -> float:
        calls["clock"] = calls.get("clock", 0) + 1
        if calls["clock"] == 1:
            return 1.0
        raise RuntimeError("exit")

    calls["n"] = 0
    monkeypatch.setattr(timing.time, "perf_counter", exit_boom)
    assert observe(bucket, "typus_s", fn) == "ok"
    assert calls["n"] == 1
    assert "typus_s" not in bucket.values


def test_observe_preserves_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom() -> float:
        raise RuntimeError("clock")

    monkeypatch.setattr(timing.time, "perf_counter", boom)

    def fn() -> None:
        raise ValueError("sheet")

    with pytest.raises(ValueError, match="sheet"):
        observe(TimingBucket(), "crop_s", fn)


def test_observe_propagates_base_exceptions() -> None:
    def cancel() -> None:
        raise asyncio.CancelledError()

    def interrupt() -> None:
        raise KeyboardInterrupt()

    with pytest.raises(asyncio.CancelledError):
        observe(TimingBucket(), "crop_s", cancel)
    with pytest.raises(KeyboardInterrupt):
        observe(TimingBucket(), "crop_s", interrupt)


def test_reset_failure_does_not_leak_bucket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MYVOUVIS_TIMING", "1")

    def boom(_token: Any) -> None:
        raise RuntimeError("reset failed")

    monkeypatch.setattr(timing, "_reset_bucket", boom)
    img = _png(tmp_path)

    def failing(_path: Path) -> tuple[Detection, ...]:
        raise ValueError("first")

    with pytest.raises(ValueError, match="first"):
        process_sheet(img, deps=_deps(failing), output_mode=OutputMode.bbox)

    seen: dict[str, Any] = {}

    def detector(_path: Path) -> tuple[Detection, ...]:
        bucket = active_bucket()
        seen["bucket"] = bucket
        seen["values"] = dict(bucket.values) if bucket is not None else None
        return (_label(),)

    process_sheet(img, deps=_deps(detector), output_mode=OutputMode.bbox)
    assert seen["values"] == {}
    assert active_bucket() is None


def test_validation_drops_breakdown_keeps_permanent() -> None:
    permanent = _permanent()
    cases: list[dict[str, Any]] = [
        {"crop_s": float("inf")},
        {"crop_s": True},
        {"nope": 1.0},
        {"crop_s": 10**5000},
    ]
    for extra in cases:
        bucket = TimingBucket()
        bucket.values.update(extra)
        bucket.entered.add("crop_s")
        assert assemble_timing(permanent, bucket) == permanent


def test_preflight_uses_real_serializer_and_keeps_permanent() -> None:
    payload = {
        "dwc": {"scientificName": "Bellis perennis"},
        "timing": {**_permanent(), "crop_s": {1, 2}},
    }
    saved = preflight_payload(payload, _Sanitizer().sanitize)
    assert saved["dwc"] == payload["dwc"]
    assert saved["timing"] == _permanent()
    json.dumps(_Sanitizer().sanitize(saved))
    with pytest.raises(TypeError):
        json.dumps(_Sanitizer().sanitize(payload))


def test_logger_and_sink_failures_do_not_escape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_configure = timing._configure_logger

    def boom() -> Any:
        raise RuntimeError("logger")

    monkeypatch.setattr(timing, "_configure_logger", boom)
    timing.emit({"event": "sheet_timing", "photo_id": 1})
    monkeypatch.setattr(timing, "_configure_logger", original_configure)
    reset_timing_state()

    class _Bad:
        def write(self, _text: str) -> int:
            raise OSError("broken pipe")

        def flush(self) -> None:
            raise OSError("broken pipe")

    timing._stream = _Bad()
    timing._write_item({"event": "sheet_timing", "photo_id": 1})

    def detector(_path: Path) -> tuple[Detection, ...]:
        return (_label(),)

    result = process_sheet(_png(tmp_path), deps=_deps(detector), output_mode=OutputMode.bbox)
    assert result.timing["detection_s"] is not None


def test_full_queue_drops_and_run_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MYVOUVIS_TIMING", "1")
    monkeypatch.setattr(timing, "QUEUE_MAX", 1)
    started = threading.Event()
    release = threading.Event()

    class _Block:
        def write(self, text: str) -> int:
            started.set()
            assert release.wait(3)
            return len(text)

        def flush(self) -> None:
            return None

    timing._stream = _Block()
    try:
        timing.emit({"event": "sheet_timing", "photo_id": 1})
        assert started.wait(2)
        timing.emit({"event": "sheet_timing", "photo_id": 2})
        before = timing._queue.qsize() if timing._queue is not None else -1
        timing.emit({"event": "sheet_timing", "photo_id": 3})
        after = timing._queue.qsize() if timing._queue is not None else -1
        assert before == 1
        assert after == 1

        db = _DB()
        s3 = _S3()
        bot = _bot(db, s3, lambda _path: {"dwc": {"ok": True}, "timing": _permanent()})
        started_run = time.perf_counter()
        bot.run()
        assert time.perf_counter() - started_run < 1.0
        assert len(db.success) == 1
        assert db.errors == []
    finally:
        release.set()


def test_batch_write_sequence_matches_plain_path(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[dict[str, Any]] = []

    def _record(event: dict[str, Any]) -> None:
        events.append(event)

    monkeypatch.setattr("bots.base.abstract.emit", _record)
    monkeypatch.setattr(
        "bots.base.abstract.emit_batch",
        lambda summary: _record(summary.as_event()),
    )

    def _run(flag: str | None, cleanup_error: BaseException | None = None) -> tuple[_DB, _S3]:
        events.clear()
        if flag is None:
            monkeypatch.delenv("MYVOUVIS_TIMING", raising=False)
        else:
            monkeypatch.setenv("MYVOUVIS_TIMING", flag)
        db = _DB()
        s3 = _S3(cleanup_error)
        bot = _bot(db, s3, lambda _path: {"dwc": {"ok": True}, "timing": _permanent()})
        bot.run()
        return db, s3

    plain, plain_s3 = _run(None)
    detailed, detailed_s3 = _run("1")
    assert len(plain.success) == len(detailed.success) == 1
    assert plain.success[0]["dwc"] == detailed.success[0]["dwc"]
    assert plain.errors == detailed.errors == []
    assert plain_s3.cleanups == detailed_s3.cleanups == 1
    assert [event["event"] for event in events] == ["sheet_timing", "batch_timing"]

    for flag in (None, "1"):
        events.clear()
        db = _DB()
        s3 = _S3(RuntimeError("cleanup failed"))
        bot = _bot(db, s3, lambda _path: {"ok": True, "timing": _permanent()})
        if flag is None:
            monkeypatch.delenv("MYVOUVIS_TIMING", raising=False)
        else:
            monkeypatch.setenv("MYVOUVIS_TIMING", flag)
        with pytest.raises(RuntimeError, match="cleanup failed"):
            bot.run()
        assert len(db.success) == 1
        assert db.errors == []


def test_compute_error_is_one_error_row(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MYVOUVIS_TIMING", "true")
    events: list[dict[str, Any]] = []
    monkeypatch.setattr("bots.base.abstract.emit", lambda event: events.append(event))
    monkeypatch.setattr(
        "bots.base.abstract.emit_batch",
        lambda summary: events.append(summary.as_event()),
    )

    def compute(_path: str) -> dict[str, Any]:
        raise ValueError("nope")

    db = _DB()
    bot = _bot(db, _S3(), compute)
    bot.run()
    assert db.success == []
    assert db.errors == ["nope"]
    sheet = next(event for event in events if event["event"] == "sheet_timing")
    assert sheet["exception_type"] == "ValueError"
    assert sheet["failed_stage"] == "compute"
    assert "nope" not in json.dumps(sheet)


def test_save_success_failure_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MYVOUVIS_TIMING", "yes")

    class _FailDB(_DB):
        def save_success_result(self, databot_id: int, photo_id: int, result: Any) -> None:
            super().save_success_result(databot_id, photo_id, result)
            raise RuntimeError("commit ambiguous")

    db = _FailDB()
    bot = _bot(db, _S3(), lambda _path: {"timing": _permanent()})
    bot.run()
    assert len(db.success) == 1
    assert db.errors == ["commit ambiguous"]


def test_serializer_failure_saves_permanent_timing_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MYVOUVIS_TIMING", "1")

    def compute(_path: str) -> dict[str, Any]:
        return {"dwc": {"scientificName": "Bellis"}, "timing": {**_permanent(), "crop_s": {9}}}

    db = _DB()
    bot = _bot(db, _S3(), compute)
    bot.run()
    assert len(db.success) == 1
    assert db.errors == []
    assert db.success[0]["timing"] == _permanent()


def test_select_failure_names_the_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MYVOUVIS_TIMING", "1")
    events: list[dict[str, Any]] = []
    monkeypatch.setattr("bots.base.abstract.emit", lambda event: events.append(event))
    monkeypatch.setattr(
        "bots.base.abstract.emit_batch",
        lambda summary: events.append(summary.as_event()),
    )
    img = _png(tmp_path)

    def compute(path: str) -> dict[str, Any]:
        process_sheet(Path(path), deps=_deps(lambda _p: ()), output_mode=OutputMode.bbox)
        return {}

    db = _DB()
    s3 = _S3()
    s3.download_file = lambda _key: str(img)  # type: ignore[method-assign]
    bot = _bot(db, s3, compute)
    bot.run()
    assert db.success == []
    assert len(db.errors) == 1
    sheet = next(event for event in events if event["event"] == "sheet_timing")
    assert sheet["failed_stage"] == "select_label_s"
    assert sheet["exception_type"] == "NoLabelDetected"
    assert db.errors[0] not in json.dumps(sheet)


def test_cli_stdout_stays_one_json_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import cli

    img = _png(tmp_path)
    deps = _deps(lambda _path: (_label(),))

    def _fake(
        path: Path,
        output_mode: OutputMode = OutputMode.full,
        image_name: str | None = None,
    ) -> Any:
        return process_sheet(path, deps=deps, output_mode=output_mode, image_name=image_name)

    monkeypatch.setattr(cli, "process_sheet", _fake)
    monkeypatch.setattr(sys, "argv", ["cli", str(img), "--output", "full"])
    cli.main()
    off = json.loads(capsys.readouterr().out)
    assert set(off["timing"]) == set(PERMANENT_KEYS)

    monkeypatch.setenv("MYVOUVIS_TIMING", "1")
    monkeypatch.setattr(sys, "argv", ["cli", str(img), "--output", "full"])
    cli.main()
    raw = capsys.readouterr().out
    on = json.loads(raw)
    assert "select_label_s" in on["timing"]
    assert raw.strip().startswith("{")
    assert raw.strip().endswith("}")
