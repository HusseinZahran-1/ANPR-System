import io
import json

from fastapi.testclient import TestClient
from PIL import Image

from app.api.config import Settings
from app.camera import archive, routes
from app.camera.events import CameraEvents
from app import main


def test_live_feed_and_restart_skip_damaged_and_duplicate_index_entries(monkeypatch, tmp_path):
    monkeypatch.setattr(archive, "ARCHIVE_DIR", tmp_path)
    settings = Settings(camera_api_key="test-secret")
    monkeypatch.setattr(routes, "get_settings", lambda: settings)
    history = CameraEvents()
    monkeypatch.setattr(routes, "events", history)
    monkeypatch.setattr(main, "events", history)
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), "white").save(buffer, format="PNG")
    image = buffer.getvalue()
    headers = {"X-Camera-Key": "test-secret"}
    with TestClient(main.app) as client:
        captures = []
        for _ in range(2):
            record = archive.save_capture(image=image, content_type="image/png",
                                          camera_id="test-camera", original_filename="capture.png")
            archive.complete_capture(record, result={"detections": [], "ocr_results": []})
            captures.append(record)
        log = tmp_path / "events.jsonl"
        newest = log.read_bytes().splitlines()[-1]
        bad_record = {**json.loads(newest), "event_id": "a" * 32}
        day = bad_record["captured_at"][:10]
        (tmp_path / "records" / day / f"{'a' * 32}.json").write_text("[]")
        with log.open("ab") as stream:
            stream.write((newest + b"\n") * 3 + b"[]\nnull\n\xff\n")
            stream.write(json.dumps(bad_record).encode() + b"\n")
        expected = [r["event_id"] for r in reversed(captures)]
        listing = client.get("/camera/events?limit=2", headers=headers)
        assert listing.status_code == 200
        assert [item["id"] for item in listing.json()["events"]] == expected
    with TestClient(main.app) as restarted:
        response = restarted.get("/camera/events?limit=2", headers=headers)
        assert response.status_code == 200
        assert [item["id"] for item in response.json()["events"]] == expected
        assert restarted.get(f"/camera/events/{expected[0]}/image", headers=headers).content == image
