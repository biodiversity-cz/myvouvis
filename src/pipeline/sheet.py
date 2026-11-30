from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

from pipeline.deps import PipelineDeps, default_deps
from pipeline.dwc import map_to_dwc
from pipeline.images import is_multipage_tiff, is_tiff_path, materialize_sheet_path
from pipeline.labels import crop_label, select_primary_label
from pipeline.timing import (
    TimingBucket,
    assemble_timing,
    observe,
    pop_bucket,
    push_bucket,
    timing_enabled,
)
from pipeline.types import DarwinCoreResult, OutputMode, SheetResult
from pipeline.typus import any_red_label


def _image_size(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as im:
        return im.size  # (width, height)


def _timing_payload(
    *,
    detection_s: float,
    llm_s: float | None,
    total_s: float,
    bucket: TimingBucket | None,
) -> dict[str, float | None]:
    permanent: dict[str, float | None] = {
        "detection_s": round(detection_s, 3),
        "llm_s": None if llm_s is None else round(llm_s, 3),
        "total_s": round(total_s, 3),
    }
    if bucket is None:
        return permanent
    try:
        return assemble_timing(permanent, bucket)
    except Exception:
        return permanent


def process_sheet(
    path: Path,
    *,
    deps: PipelineDeps | None = None,
    output_mode: OutputMode = OutputMode.full,
    image_name: str | None = None,
) -> SheetResult:
    d = deps or default_deps()
    display_name = image_name or path.name
    multipage = is_tiff_path(path) and is_multipage_tiff(path)
    bucket: TimingBucket | None = None
    try:
        if timing_enabled():
            bucket = push_bucket()
    except Exception:
        bucket = None
    try:
        return _process_sheet(
            path,
            deps=d,
            output_mode=output_mode,
            display_name=display_name,
            multipage=multipage,
            bucket=bucket,
        )
    finally:
        pop_bucket(bucket)


def _process_sheet(
    path: Path,
    *,
    deps: PipelineDeps,
    output_mode: OutputMode,
    display_name: str,
    multipage: bool,
    bucket: TimingBucket | None,
) -> SheetResult:
    t_start = time.perf_counter()
    with materialize_sheet_path(path) as work_path:
        t0 = time.perf_counter()
        detections = deps.detector(work_path)
        detection_s = time.perf_counter() - t0

        primary = observe(
            bucket,
            "select_label_s",
            lambda: select_primary_label(detections, label_category=deps.label_category),
        )
        image_size = observe(bucket, "image_size_s", lambda: _image_size(work_path))
        typus = observe(
            bucket,
            "typus_s",
            lambda: any_red_label(work_path, detections, label_category=deps.label_category),
        )

        if output_mode == OutputMode.bbox:
            return SheetResult(
                darwin_core=DarwinCoreResult(dwc={}, validation={"ok": True, "missing": []}),
                detections=detections,
                primary_label=primary,
                image_name=display_name,
                image_size=image_size,
                multipage=multipage,
                typus=typus,
                timing=_timing_payload(
                    detection_s=detection_s,
                    llm_s=None,
                    total_s=time.perf_counter() - t_start,
                    bucket=bucket,
                ),
            )

        crop_bytes, mime = observe(
            bucket,
            "crop_s",
            lambda: crop_label(work_path, primary),
        )

        t0 = time.perf_counter()
        raw = deps.llm(crop_bytes, mime)
        llm_s = time.perf_counter() - t0

        darwin_core = observe(
            bucket,
            "dwc_s",
            lambda: map_to_dwc(raw, deps.settings.dwc_map_path),
        )
        return SheetResult(
            darwin_core=darwin_core,
            detections=detections,
            primary_label=primary,
            image_name=display_name,
            image_size=image_size,
            multipage=multipage,
            typus=typus,
            llm_version=deps.settings.resolved_llm_model(),
            timing=_timing_payload(
                detection_s=detection_s,
                llm_s=llm_s,
                total_s=time.perf_counter() - t_start,
                bucket=bucket,
            ),
        )
