"""Operator endpoints for comparing and approving background OCR training."""

import asyncio
import json
import logging
import os
import subprocess
import sys

from fastapi import APIRouter, Depends, HTTPException, Response

from app.api.config import ROOT, get_settings
from app.camera.settings import _require_admin
from app.ocr import learning

router = APIRouter(prefix="/ops/ocr-learning", tags=["operator"], dependencies=[Depends(_require_admin)])
logger = logging.getLogger(__name__)


@router.get("")
def read_status(response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    return learning.status(get_settings())


@router.post("/{run_id}/{decision}")
def decide(run_id: str, decision: str, response: Response) -> dict:
    if decision not in {"approve", "reject"}:
        raise HTTPException(404, "Unknown OCR learning decision")
    settings = get_settings()
    if not settings.ocr_path.is_file():
        raise HTTPException(409, "Configured OCR checkpoint is unavailable")
    scope = learning.configuration(settings)
    with learning.database() as db:
        db.execute("BEGIN IMMEDIATE")
        candidate = learning.previous_run(db, scope)
        if not candidate or candidate["id"] != run_id or candidate["status"] != "eligible":
            raise HTTPException(409, "This candidate is no longer eligible for a decision")
        if decision == "approve":
            active = db.execute("SELECT run_id FROM active WHERE scope=?", (scope,)).fetchone()
            active_id = active[0] if active else None
            baseline = learning.checkpoint(active_id) if active_id else settings.ocr_path
            report = json.loads(candidate["report"])
            path = learning.checkpoint(run_id)
            if candidate["baseline"] != active_id:
                raise HTTPException(409, "The active model changed after this comparison")
            gate = learning.gate_report(report["baseline"], report["candidate"], report["corrected"], report["regressed"])
            if not gate["eligible"] or report["fresh_corrected"] < 1:
                raise HTTPException(409, "This candidate did not pass the quality checks")
            try:
                if learning.file_digest(baseline) != report.get("baseline_digest"):
                    raise HTTPException(409, "The active checkpoint changed after this comparison")
                if learning.file_digest(path) != candidate["checkpoint_digest"]:
                    raise HTTPException(409, "The candidate checkpoint is different from the evaluated file")
                from app.ocr.ocr_engine import load_crnn_checkpoint

                load_crnn_checkpoint(path, settings.device, weights_only=True)
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(409, "The candidate could not load on the inference device") from exc
            db.execute("INSERT OR REPLACE INTO active VALUES (?,?)", (scope, run_id))
        db.execute("UPDATE runs SET status=? WHERE id=?", ("approved" if decision == "approve" else "rejected", run_id))
    response.headers["Cache-Control"] = "no-store"
    return learning.status(settings)


async def schedule_training():
    """Probe for a new batch periodically while the web service is running."""
    await asyncio.sleep(8)
    while True:
        process = None
        try:
            available = get_settings().ocr_path.is_file()
            if learning.enabled() and available:
                log = learning.workspace() / "training.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open("ab") as stream:
                    process = subprocess.Popen([sys.executable, "-B", "-m", "app.ocr.learning_worker"],
                                               cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                               env={**os.environ, "DEVICE": "cpu"},
                                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                    for _ in range(learning.WORKER_TIMEOUT):
                        if process.poll() is not None:
                            break
                        await asyncio.sleep(1)
        except OSError:
            logger.exception("Could not launch the OCR learning worker")
        finally:
            if process and process.poll() is None:
                process.kill()
                await asyncio.to_thread(process.wait)
        await asyncio.sleep(120)
