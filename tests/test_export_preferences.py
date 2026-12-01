from xml.etree import ElementTree as ET
import pytest
from app.camera import settings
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
