from xml.etree import ElementTree as ET
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.api.config import Settings
from app.camera import archive, isapi2, reviews, routes, settings
from app.camera.events import CameraEvents
from app.capture_exports import save_export
from app.main import app
from app.validator.plate_parts import split_plate_text, suggest_visual_parts


def test_portable_receiver_opens_camera_ingest_on_lan_and_reports_current_port(monkeypatch, tmp_path):
    monkeypatch.setenv("ANPR_PORTABLE_CAMERA_RECEIVER", "1")
    monkeypatch.setenv("CAMERA_SETTINGS_DB", str(tmp_path / "settings.sqlite3"))
    config = Settings(host="0.0.0.0", port=8000, camera_isapi_token="camera-fixture")
    monkeypatch.setattr(settings, "get_settings", lambda: config)
    monkeypatch.setattr(isapi2, "get_settings", lambda: config)
    local = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))
    remote = TestClient(app, base_url="http://10.0.20.98:8000", client=("10.0.20.84", 50000))
    headers = {"X-ANPR-Local-Settings": "1"}

    response = local.put("/ops/camera-settings", headers=headers, json={
        "public_host": "10.0.20.98", "public_port": 8001, "transport": "HTTP",
    })
    values = response.json()
    assert values["listener"]["restart_required"]
    assert values["overrides"]["public_port"] == 8001
    assert values["isapi2"]["host_port"] == 8000
    assert values["isapi2"]["host_ip"] == "10.0.20.98"
    assert remote.get("/health").status_code == 200
    assert remote.get("/").status_code == 404
    assert remote.get("/ops/camera-settings", headers=headers).status_code == 404
    assert remote.get("/camera/isapi2/status/last").status_code == 404
    assert remote.post("/camera/isapi2/wrong", content=b"heartbeat").status_code == 401
    assert remote.post(values["isapi2"]["host_url"], content=b"heartbeat").json()["message"] == "heartbeat received"


def test_export_settings_route_writes_to_selected_folder_without_changing_camera(monkeypatch, tmp_path):
    monkeypatch.setenv("CAMERA_SETTINGS_DB", str(tmp_path / "settings.sqlite3"))
    monkeypatch.setenv("ANPR_EXPORT_DIR", str(tmp_path / "default"))
    monkeypatch.setattr(settings, "get_settings", lambda: Settings(camera_isapi_token="camera-fixture"))
    client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000))
    headers = {"X-ANPR-Local-Settings": "1"}
    endpoint = "/ops/export-settings"
    camera = "/ops/camera-settings"
    assert "Export settings" in client.get("/settings").text
    assert "Camera settings" in client.get("/camera-settings").text
    assert client.put(camera, headers=headers, json={"isapi_alias": "gate"}).status_code == 200
    original = client.get(camera, headers=headers).json()["isapi2"]
    assert client.put(endpoint, headers=headers, json={"export_folder": "relative"}).status_code == 422
    destination = tmp_path / "consumer source"
    saved = client.put(endpoint, headers=headers, json={
        "export_folder": str(destination), "export_name_template": "demo_{plate}", "export_xml_format": "camera",
    })
    assert saved.status_code == 200
    assert saved.json()["effective_folder"] == str(destination)
    assert client.get(camera, headers=headers).json()["isapi2"] == original
    result = save_export(b"demo image", ".jpg", {"ocr_results": [{"text": "1234567"}]}, source="camera")
    day = destination / result["folder"]
    assert (day / "demo_1234567.jpg").read_bytes() == b"demo image"
    assert ET.parse(day / "demo_1234567.xml").getroot().tag == "FTP"
    reset = client.put(endpoint, headers=headers, json={"export_folder": ""})
    assert reset.json()["effective_folder"] == str(tmp_path / "default")


def test_settings_open_and_save_without_a_key_on_direct_loopback(monkeypatch, tmp_path):
    config = Settings(site_admin_key="admin-fixture")
    monkeypatch.setattr(settings, "get_settings", lambda: config)
    monkeypatch.setenv("CAMERA_SETTINGS_DB", str(tmp_path / "settings.sqlite3"))
    route = "/ops/camera-settings"
    headers = {"X-ANPR-Local-Settings": "1"}
    local = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000))

    assert local.get(route).status_code == 401
    assert local.get(route, headers=headers).status_code == 200
    assert local.put(route, headers=headers, json={"export_name_template": "GATE_{plate}"}).status_code == 200
    assert local.get(route, headers=headers).json()["overrides"]["export_name_template"] == "GATE_{plate}"
    assert local.get(route, headers={**headers, "Forwarded": "for=192.0.2.10"}).status_code == 401
    assert local.get(route, headers={**headers, "Host": "example.test"}).status_code == 401

    remote = TestClient(app, base_url="http://localhost", client=("192.0.2.10", 50000))
    assert remote.get(route, headers=headers).status_code == 401
    assert remote.put(route, headers=headers, json={"isapi_enabled": False}).status_code == 401
    assert remote.get(route, headers={"X-Site-Admin-Key": "admin-fixture"}).status_code == 200


def test_isapi_settings_and_export_template_follow_operator_changes(monkeypatch, tmp_path):
    config = Settings(site_admin_key="admin-fixture", camera_isapi_token="camera-fixture")
    monkeypatch.setattr(settings, "get_settings", lambda: config)
    monkeypatch.setattr(isapi2, "get_settings", lambda: config)
    monkeypatch.setenv("CAMERA_SETTINGS_DB", str(tmp_path / "settings.sqlite3"))
    monkeypatch.setenv("ANPR_EXPORT_DIR", str(tmp_path / "exports"))
    client = TestClient(app)
    route = "/ops/camera-settings"
    admin = {"X-Site-Admin-Key": "admin-fixture"}
    assert client.get(route).status_code == 401
    response = client.put(route, headers=admin, json={
        "public_host": "receiver.example", "public_port": 8443, "transport": "HTTPS",
        "isapi_alias": "test", "isapi_heartbeat_s": 30, "isapi_picture_type": "Not Upload Picture",
        "export_prefix": "JO_GATE", "export_name_template": "{prefix}-{plate}-{timestamp}",
        "export_xml_format": "camera",
    })
    assert response.status_code == 200
    destination = response.json()["isapi2"]
    assert destination["host_url"] == "/camera/isapi2/test/camera-fixture"
    assert (destination["host_ip"], destination["host_port"], destination["version"]) == ("receiver.example", 8443, "HTTPS")
    assert destination["heartbeat_interval_s"] == 30
    metadata = {"Content-Type": "application/xml"}
    url = destination["host_url"]
    reply = client.post(url, content=b"<event />", headers=metadata)
    assert reply.json()["message"] == "metadata received"
    assert client.post(url.replace("/test/", "/wrong/"), content=b"<event />", headers=metadata).status_code == 404
    assert client.put(route, headers=admin, json={"isapi_enabled": False}).status_code == 200
    assert client.post(url, content=b"<event />", headers=metadata).status_code == 503

    saved = client.get(route, headers=admin).json()["overrides"]
    preview = client.post(route + "/preview-export", headers=admin, json=saved).json()
    assert preview["image_filename"] == "JO_GATE-1330304-20260927144306964.jpg"
    assert client.put(route, headers=admin, json={"export_name_template": "../{plate}"}).status_code == 422
    result = save_export(b"test", ".jpg", {"ocr_results": [{"text": "1330304"}]},
                         source="camera", captured_at="2026-09-27T14:43:06.964+03:00")
    assert result["image_filename"] == preview["image_filename"]
    assert result["xml_filename"] == preview["xml_filename"]
    doc = ET.parse(tmp_path / "exports" / result["folder"] / result["xml_filename"])
    assert doc.findtext("pictureInfoList/pictureInfo/fileName") == result["image_filename"]


def test_visual_numeric_split_remains_provisional():
    parts = split_plate_text("393936")
    tokens = [{"character": c, "source_x_center": x}
              for c, x in zip("393936", [4, 13, 38, 46, 55, 64], strict=True)]
    result = suggest_visual_parts(parts, tokens)
    assert (result["plate_code"], result["plate_number"]) == ("39", "3936")
    assert result["split_basis"] == "visual_ctc_gap"
    assert result["requires_human_review"]
    assert parts["plate_code"] is None


def test_reviewed_split_is_restored_after_refetch_without_overwriting_ocr(monkeypatch, tmp_path):
    config = Settings(camera_api_key="camera-fixture")
    monkeypatch.setattr(routes, "get_settings", lambda: config)
    monkeypatch.setattr(routes, "events", CameraEvents())
    monkeypatch.setattr(archive, "ARCHIVE_DIR", tmp_path / "inbox")
    monkeypatch.setattr(reviews, "REVIEW_DIR", tmp_path / "reviews")
    monkeypatch.setenv("CAMERA_SETTINGS_DB", str(tmp_path / "settings.sqlite3"))
    buffer = BytesIO()
    Image.new("RGB", (32, 16)).save(buffer, format="PNG")
    record = archive.save_capture(image=buffer.getvalue(), content_type="image/png",
                                  camera_id="gate", original_filename="capture.png")
    archive.complete_capture(record, result={"ocr_results": [{"text": "393936"}]})
    client = TestClient(app)
    headers = {"X-Camera-Key": "camera-fixture"}
    response = client.post(f"/camera/events/{record['event_id']}/review", headers=headers, json={
        "reviewer": "operator", "plate_present": True, "plate_readable": True,
        "corrected_text": "3-93936", "country": "UNKNOWN", "confirmed_from_pixels": True,
    })
    assert response.status_code == 201
    reading = client.get("/camera/events", headers=headers).json()["events"][0]["result"]["ocr_results"][0]
    assert reading["text"] == "393936"
    assert reading["plate_parts"] == response.json()["plate_parts"] == {
        "full_text": "393936", "plate_code": "3", "plate_number": "93936",
        "split_basis": "reviewed_explicit_separator", "requires_human_review": False,
    }
