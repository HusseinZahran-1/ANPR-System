from pathlib import Path
from xml.etree import ElementTree as ET
import pytest
from app.camera import settings, reviews
from app.capture_exports import save_export


@pytest.mark.parametrize("mode", ["image", "xml", "both"])
def test_camera_ftp_exports_selected_files_with_shared_timestamp(monkeypatch, tmp_path, mode):
    prefs = settings.CameraPreferences(export_mode=mode, export_xml_format="camera",
                                        export_prefix="JO_GATE")
    monkeypatch.setattr(settings, "camera_preferences", lambda: (prefs, ""))
    monkeypatch.setenv("ANPR_EXPORT_DIR", str(tmp_path))
    result = save_export(b"source", ".jpg", {"ocr_results": [{"text": "1290001"}]},
                         source="camera", captured_at="2026-09-27T14:43:06.964+03:00")
    base = "JO_GATE_20260927144306964_1290001"
    folder = tmp_path / "2026-09-27"
    files = {p.name for p in folder.iterdir()}
    assert (base + ".jpg" in files) == (mode != "xml")
    assert (base + ".xml" in files) == (mode != "image")
    if mode != "image":
        root = ET.parse(folder / result["xml_filename"]).getroot()
        assert root.tag == "FTP"
        assert root.findtext("licensePlate") == "1290001"
        assert root.findtext("dateTime") == "2026-09-27T14:43:06.964+03:00"
        assert root.findtext("country") == ""
        assert root.findtext("pictureInfoList/pictureInfo/fileName") == result["image_filename"]


@pytest.mark.parametrize("country", ["FOREIGN", "UNKNOWN", "JORDAN"])
def test_strict_export_only_after_jordan_review(monkeypatch, tmp_path, country):
    prefs = settings.CameraPreferences(export_verified_jordan_only=True, export_xml_format="camera")
    for module in (settings, reviews):
        monkeypatch.setattr(module, "camera_preferences", lambda: (prefs, ""))
    monkeypatch.setattr(reviews, "REVIEW_DIR", tmp_path / "reviews")
    monkeypatch.setenv("ANPR_EXPORT_DIR", str(tmp_path / "exports"))
    assert save_export(b"original", ".jpg", {}, source="api", export_mode="both") is None
    event = dict(id="a" * 32, camera_id="test", captured_at="2026-09-27T14:43:06.964+03:00",
                 filename="input.jpg", image=b"original", content_type="image/jpeg", result={})
    response = reviews.save_review(event, reviews.ReviewPayload(
        reviewer="tester", plate_present=True, plate_readable=True,
        corrected_text="12-90001", country=country, confirmed_from_pixels=True))
    assert ("export" in response) == (country == "JORDAN")
    assert (tmp_path / "reviews" / (event["id"] + ".jpg")).read_bytes() == b"original"
    if country == "JORDAN":
        saved = response["export"]
        root = ET.parse(tmp_path / "exports" / saved["folder"] / saved["xml_filename"]).getroot()
        assert root.findtext("country") == "Jordan"
        assert root.findtext("licensePlate") == "1290001"
