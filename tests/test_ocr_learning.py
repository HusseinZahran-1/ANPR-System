import json
import time

from fastapi.testclient import TestClient

from app.api import routes
from app.api.config import Settings
from app.main import app
from app.ocr import learning, learning_routes, ocr_engine


def test_quality_gate_requires_real_improvement_without_lost_reads():
    baseline = {"exact": 10, "edits": 14}
    improved = {"exact": 15, "edits": 8}
    assert learning.gate_report(baseline, improved, 5, 0)["eligible"]
    assert not learning.gate_report(baseline, improved, 6, 1)["eligible"]
    assert not learning.gate_report(baseline, baseline, 5, 0)["eligible"]
    assert not learning.gate_report(baseline, improved, 4, 0)["eligible"]


def test_approval_is_checked_and_changes_live_ocr(monkeypatch, tmp_path):
    monkeypatch.setenv("OCR_LEARNING_DIR", str(tmp_path / "learning"))
    base = tmp_path / "base.pt"
    base.write_bytes(b"configured model")
    settings = Settings(ocr_model_path=str(base), site_admin_key="admin-fixture", device="cpu")
    monkeypatch.setattr(learning_routes, "get_settings", lambda: settings)
    monkeypatch.setattr(routes, "get_settings", lambda: settings)
    loaded = []
    monkeypatch.setattr(ocr_engine, "load_crnn_checkpoint", lambda path, *_args, **kwargs: loaded.append((path, kwargs)))
    candidate = "f" * 32
    trained = learning.checkpoint(candidate)
    trained.parent.mkdir(parents=True)
    trained.write_bytes(b"evaluated model")
    scope = learning.configuration(settings)
    report = learning.gate_report({"exact": 10, "edits": 12}, {"exact": 15, "edits": 7}, 5, 0)
    report.update(fresh_corrected=1, baseline_digest=learning.file_digest(base))
    with learning.database() as db:
        db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)", (candidate, scope, None, time.time(),
                   "failed_gate", json.dumps(report), "{}", learning.file_digest(trained)))

    client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000))
    endpoint = f"/ops/ocr-learning/{candidate}/approve"
    local = {"X-ANPR-Local-Settings": "1"}
    assert client.get("/models").status_code == 200
    assert client.post(endpoint).status_code in {401, 503}
    assert client.post(endpoint, headers=local).status_code == 409
    assert learning.active_model(settings) == (None, base)
    with learning.database() as db:
        db.execute("UPDATE runs SET status='eligible' WHERE id=?", (candidate,))
    approved = client.post(endpoint, headers=local)
    assert approved.status_code == 200
    assert approved.json()["candidate"]["status"] == "approved"
    assert learning.active_model(settings) == (candidate, trained)
    assert loaded == [(trained, {"weights_only": True})]

    class PipelineFixture:
        ocr_path = str(base)

        def use_ocr_checkpoint(self, path, *, weights_only):
            assert weights_only
            self.ocr_path = str(path)

        def run(self, _path):
            return {"meta": {"ocr": self.ocr_path}}

    instance = PipelineFixture()
    monkeypatch.setattr(routes, "_get_pipeline", lambda: instance)
    assert routes._run_image(tmp_path / "scene.jpg", "scene.jpg")["meta"]["ocr"] == str(trained)
    assert client.post(endpoint, headers=local).status_code == 409

    rejected_id = "a" * 32
    with learning.database() as db:
        db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)", (rejected_id, scope, candidate, time.time(),
                   "eligible", json.dumps(report), "{}", None))
    rejected = client.post(f"/ops/ocr-learning/{rejected_id}/reject", headers=local)
    assert rejected.status_code == 200
    assert rejected.json()["candidate"]["status"] == "rejected"
    assert learning.active_model(settings) == (candidate, trained)
