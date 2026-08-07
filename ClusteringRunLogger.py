from __future__ import annotations

import json
import os
import tempfile
import threading
import traceback
from pathlib import Path
from typing import Any

from ClusteringUtils import dependency_versions, read_json, to_jsonable, utc_now_iso, write_json_atomic


class ClusteringRunLogger:
    """Append-only functional logger with a compact run summary."""

    def __init__(self, logs_dir: Path, run_id: str, module_version: str = "1.0.0") -> None:
        self.logs_dir = logs_dir.resolve()
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.module_version = module_version
        self.jsonl_path = self.logs_dir / "clustering_run.jsonl"
        self.summary_path = self.logs_dir / "clustering_run_summary.json"
        self.warnings_path = self.logs_dir / "warnings.json"
        self._lock = threading.Lock()

        if self.summary_path.is_file():
            try:
                self.summary = read_json(self.summary_path)
            except Exception:  # noqa: BLE001
                self.summary = self._new_summary()
        else:
            self.summary = self._new_summary()
        self._save_summary()

    def _new_summary(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "module": "ClusteringModule",
            "module_version": self.module_version,
            "run_id": self.run_id,
            "status": "initialized",
            "started_at": utc_now_iso(),
            "completed_at": None,
            "dependency_versions": dependency_versions(),
            "selected_model": None,
            "candidate_counts": {
                "planned": None,
                "completed": 0,
                "converged": 0,
                "failed": 0,
                "nonconverged": 0,
                "degenerate": 0,
            },
            "warnings_count": 0,
            "warnings": [],
            "outputs": {},
        }

    def _save_summary(self) -> None:
        write_json_atomic(self.summary_path, self.summary)
        warnings_payload = {
            "schema_version": "1.0",
            "run_id": self.run_id,
            "warnings": self.summary.get("warnings", []),
        }
        write_json_atomic(self.warnings_path, warnings_payload)

    def event(
        self,
        stage: str,
        event: str,
        level: str = "INFO",
        message: str | None = None,
        **details: Any,
    ) -> None:
        payload = {
            "timestamp": utc_now_iso(),
            "run_id": self.run_id,
            "level": level.upper(),
            "stage": stage,
            "event": event,
            "message": message,
            **details,
        }
        line = json.dumps(to_jsonable(payload), ensure_ascii=False, allow_nan=False)
        with self._lock:
            with self.jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def warning(self, stage: str, message: str, **details: Any) -> None:
        warning_record = {
            "timestamp": utc_now_iso(),
            "stage": stage,
            "message": message,
            "details": to_jsonable(details),
        }
        with self._lock:
            warnings = self.summary.setdefault("warnings", [])
            warnings.append(warning_record)
            self.summary["warnings_count"] = len(warnings)
            self._save_summary()
        self.event(stage, "warning", level="WARNING", message=message, **details)

    def exception(self, stage: str, exc: BaseException, **details: Any) -> None:
        self.event(
            stage,
            "exception",
            level="ERROR",
            message=str(exc),
            exception_type=type(exc).__name__,
            traceback="".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
            **details,
        )
        self.update_summary(status="failed", completed_at=utc_now_iso())

    def update_summary(self, **updates: Any) -> None:
        with self._lock:
            for key, value in updates.items():
                if isinstance(value, dict) and isinstance(self.summary.get(key), dict):
                    self.summary[key].update(to_jsonable(value))
                else:
                    self.summary[key] = to_jsonable(value)
            self._save_summary()

    def increment_candidate(self, status: str) -> None:
        with self._lock:
            counts = self.summary.setdefault("candidate_counts", {})
            counts["completed"] = int(counts.get("completed", 0)) + 1
            if status == "converged":
                counts["converged"] = int(counts.get("converged", 0)) + 1
            elif status == "degenerate":
                counts["degenerate"] = int(counts.get("degenerate", 0)) + 1
            elif status == "nonconverged":
                counts["nonconverged"] = int(counts.get("nonconverged", 0)) + 1
            elif status == "failed":
                counts["failed"] = int(counts.get("failed", 0)) + 1
            self._save_summary()

    def add_output(self, key: str, path: Path | str) -> None:
        with self._lock:
            outputs = self.summary.setdefault("outputs", {})
            outputs[key] = str(path)
            self._save_summary()

    def mark_complete(self, selected_model: dict[str, Any] | None = None) -> None:
        updates: dict[str, Any] = {
            "status": "complete",
            "completed_at": utc_now_iso(),
        }
        if selected_model is not None:
            updates["selected_model"] = selected_model
        self.update_summary(**updates)
        self.event("run", "run_complete", message="Clustering run completed successfully.")


# Backward-compatible alias used by some modules.
RunLogger = ClusteringRunLogger