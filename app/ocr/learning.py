"""Persistent OCR training runs and operator decisions."""

from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time

from app.api.config import resolve_path

MIN_TRAIN = 24
MIN_BENCHMARK = 20
MIN_NEW_AFTER_RUN = 5
MIN_CORRECTED = 5
WORKER_TIMEOUT = 900


def enabled() -> bool:
    return os.getenv("OCR_AUTO_TRAIN", "true").strip().lower() in {"1", "true", "yes", "on"}


def workspace() -> Path:
    return resolve_path(os.getenv("OCR_LEARNING_DIR") or "data/processed/ocr_learning")


def inventory_path() -> Path:
    configured = os.getenv("OCR_BASELINE_INVENTORY")
    return resolve_path(configured) if configured else workspace() / "baseline-inventory.json"


def identity_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def protected_identities(settings) -> set[str]:
    inventory = json.loads(inventory_path().read_text(encoding="utf-8"))
    identities = inventory["identity_sha256"]
    if (inventory["checkpoint_sha256"] != file_digest(settings.ocr_path) or not identities
            or not isinstance(identities, list) or not all(isinstance(item, str) and len(item) == 64 for item in identities)):
        raise ValueError("Invalid OCR identity inventory")
    return set(identities)


@lru_cache(maxsize=32)
def _digest(path: Path, _mtime: int, _size: int) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_digest(path: Path) -> str:
    stat = path.stat()
    return _digest(path, stat.st_mtime_ns, stat.st_size)


def configuration(settings) -> str:
    fields = (file_digest(settings.ocr_path), settings.ocr_layout_mode, settings.recovery_ocr_layout_mode)
    return hashlib.sha256(repr(fields).encode()).hexdigest()


@contextmanager
def database(create=True):
    path = workspace() / "runs.sqlite3"
    if not create and not path.is_file():
        yield None
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        if create:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, scope TEXT, baseline TEXT, started REAL,
                    status TEXT, report TEXT, samples TEXT, checkpoint_digest TEXT
                );
                CREATE TABLE IF NOT EXISTS active (scope TEXT PRIMARY KEY, run_id TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS progress (scope TEXT PRIMARY KEY, details TEXT NOT NULL);
            """)
        with connection:
            yield connection
    finally:
        connection.close()


def checkpoint(run_id: str) -> Path:
    return workspace() / "checkpoints" / run_id / "best.pt"


def active_model(settings) -> tuple[str | None, Path]:
    if not settings.ocr_path.is_file():
        return None, settings.ocr_path
    with database(create=False) as db:
        if db is not None:
            active = db.execute("SELECT run_id FROM active WHERE scope = ?", (configuration(settings),)).fetchone()
            if active:
                return active[0], checkpoint(active[0])
    return None, settings.ocr_path


def gate_report(baseline: dict, candidate: dict, corrected: int, regressed: int) -> dict:
    eligible = (corrected >= MIN_CORRECTED and regressed == 0 and
                candidate["edits"] < baseline["edits"] and candidate["exact"] > baseline["exact"])
    return {"baseline": baseline, "candidate": candidate, "corrected": corrected,
            "regressed": regressed, "eligible": eligible}


def previous_run(db, scope):
    return db.execute("SELECT * FROM runs WHERE scope=? ORDER BY started DESC LIMIT 1", (scope,)).fetchone()


def status(settings) -> dict:
    result = {"enabled": enabled(), "active": None, "candidate": None, "progress": {},
              "minimum_train": MIN_TRAIN, "minimum_benchmark": MIN_BENCHMARK,
              "min_improvement": MIN_CORRECTED}
    if not settings.ocr_path.is_file():
        result["progress"] = {"message": "The configured OCR checkpoint is unavailable."}
        return result
    active_id, _ = active_model(settings)
    result["active"] = active_id or "Configured OCR"
    with database(create=False) as db:
        if db is None:
            return result
        scope = configuration(settings)
        row = db.execute("SELECT details FROM progress WHERE scope=?", (scope,)).fetchone()
        result["progress"] = json.loads(row[0]) if row else {}
        latest = previous_run(db, scope)
        if latest:
            started = datetime.fromtimestamp(latest["started"], timezone.utc).isoformat()
            result["candidate"] = {"id": latest["id"], "status": latest["status"], "started": started,
                                   "baseline_id": latest["baseline"] or "Configured OCR",
                                   "report": json.loads(latest["report"] or "{}")}
            if latest["status"] == "training" and time.time() - latest["started"] > WORKER_TIMEOUT:
                result["candidate"]["status"] = "interrupted"
    return result
