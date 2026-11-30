from abc import ABC, abstractmethod
from core.infrastructure.database.database import Database
from core.infrastructure.storage.s3_storage import S3Storage
import sys
from typing import Any
from utils.types import Score
from core.domain.DatabotRole import DatabotRole
from pipeline.timing import (
    BatchSummary,
    begin,
    clear_failure_stage,
    emit,
    emit_batch,
    preflight_payload,
    sheet_event,
    stamp,
    take_failure_stage,
    timing_enabled,
)

class AbstractDatabot(ABC):
    NAME: str = None
    DESCRIPTION: str = None
    VERSION: int = None
    ROLE: DatabotRole = None
    DB_ID: int = None
    DATABASE: Database = None

    def __init__(self):
        if self.NAME is None:
            raise ValueError(f"{self.__class__.__name__} must define a NAME class attribute")
        if self.DESCRIPTION is None:
            raise ValueError(f"{self.__class__.__name__} must define a DESCRIPTION class attribute")
        if self.VERSION is None:
            raise ValueError(f"{self.__class__.__name__} must define a VERSION class attribute")
        if self.ROLE is None:
            raise ValueError(f"{self.__class__.__name__} must define a ROLE class attribute")
        self.DATABASE = Database()

        try:
            db_id = self.DATABASE.register_databot(self.NAME, self.DESCRIPTION, self.VERSION, self.ROLE.value)
            if db_id is None:
                print(f"❌ Registration of databot '{self.NAME}' failed – probably higher version already registered?", file=sys.stderr)
                sys.exit(1)
        except Exception as e:
            print(f"❌ Registration error for bot '{self.NAME}': {e}", file=sys.stderr)
            sys.exit(1)

        self.DB_ID = db_id
        self.s3storage = S3Storage()
        print(f"Databot ID:{self.DB_ID} name:{self.NAME} is running...")

    @abstractmethod
    def compute(self, image_local_path: str) -> Score:
        pass

    def run(self) -> None:
        if timing_enabled():
            self._run_instrumented()
            return
        self._run_plain()

    def _run_plain(self) -> None:
        records = self.DATABASE.fetch_records(self.DB_ID)
        # print(records)
        # exit()
        for record in records:
            rec_id = record["id"]
            thumb_key = record["databot_thumb_filename"]
            local_path = None
            try:
                local_path = self.s3storage.download_file(thumb_key)

                result = self.compute(local_path)

                self.DATABASE.save_success_result(self.DB_ID, rec_id, result)
                # print(f"✅ {rec_id} -> {result}")
            except Exception as e:
                self.DATABASE.save_error_result(self.DB_ID, rec_id, str(e))
                print(f"❌ {rec_id} -> {e}")
            finally:
                if local_path:
                    self.s3storage.cleanup_file(local_path)

    def _run_instrumented(self) -> None:
        records = self.DATABASE.fetch_records(self.DB_ID)
        summary = BatchSummary()
        try:
            for record in records:
                self._process_timed(record, summary)
        finally:
            emit_batch(summary)

    def _process_timed(self, record: dict[str, Any], summary: BatchSummary) -> None:
        rec_id = record["id"]
        thumb_key = record["databot_thumb_filename"]
        local_path = None
        failed_stage: str | None = "s3_download"
        exc_type: str | None = None
        stages: dict[str, float] = {}
        sheet_timing: dict[str, Any] | None = None
        cleanup_exc: BaseException | None = None
        try:
            try:
                start = begin()
                try:
                    local_path = self.s3storage.download_file(thumb_key)
                finally:
                    stamp(stages, "s3_download_s", start)
                failed_stage = "compute"
                start = begin()
                try:
                    result = self.compute(local_path)
                finally:
                    stamp(stages, "compute_s", start)
                if isinstance(result, dict):
                    raw_timing = result.get("timing")
                    if isinstance(raw_timing, dict):
                        sheet_timing = raw_timing
                    result = preflight_payload(result, self.DATABASE.sanitize)
                failed_stage = "db_save"
                start = begin()
                try:
                    self.DATABASE.save_success_result(self.DB_ID, rec_id, result)
                finally:
                    stamp(stages, "db_save_s", start)
                failed_stage = None
            except Exception as e:
                exc_type = type(e).__name__
                if failed_stage == "compute":
                    refined = take_failure_stage()
                    if refined is not None:
                        failed_stage = refined
                else:
                    clear_failure_stage()
                self.DATABASE.save_error_result(self.DB_ID, rec_id, str(e))
                print(f"❌ {rec_id} -> {e}")
        finally:
            if local_path:
                start = begin()
                try:
                    try:
                        self.s3storage.cleanup_file(local_path)
                    finally:
                        stamp(stages, "s3_cleanup_s", start)
                except BaseException as ce:
                    cleanup_exc = ce
            if cleanup_exc is not None:
                failed_stage = "s3_cleanup"
                exc_type = type(cleanup_exc).__name__
            else:
                in_flight = sys.exc_info()[1]
                if in_flight is not None and exc_type is None:
                    exc_type = type(in_flight).__name__
                    if failed_stage == "compute":
                        refined = take_failure_stage()
                        if refined is not None:
                            failed_stage = refined
            try:
                event = sheet_event(int(rec_id), sheet_timing, stages, failed_stage, exc_type)
                try:
                    summary.add(int(rec_id), event)
                except Exception:
                    pass
                emit(event)
            except Exception:
                pass
            if cleanup_exc is not None:
                raise cleanup_exc