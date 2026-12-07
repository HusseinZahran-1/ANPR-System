from io import BytesIO
from xml.etree import ElementTree as ET
import pytest
from PIL import Image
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


def test_camera_ftp_links_the_saved_plate_crop_and_scene(monkeypatch, tmp_path):
    prefs = settings.CameraPreferences(export_xml_format="camera", export_name_template="gate_{plate}.xml")
    monkeypatch.setattr(settings, "camera_preferences", lambda: (prefs, ""))
    monkeypatch.setenv("ANPR_EXPORT_DIR", str(tmp_path))
    image = BytesIO()
    Image.new("RGB", (50, 40)).save(image, format="JPEG")
    evidence = {
        "ocr_results": [{"text": "779935"}],
        "detections": [{"box": [8, 12, 24, 20]}],
        "vehicles": [{"box": [1, 1, 48, 39], "plate_indices": [0]}],
    }
    saved = save_export(image.getvalue(), ".jpg", evidence, source="camera")
    folder = tmp_path / saved["folder"]
    root = ET.parse(folder / "gate_779935.xml").getroot()
    pictures = root.findall("pictureInfoList/pictureInfo")
    assert root.findtext("picNum") == "2"
    assert root.find("pilotmask") is not None and root.find("vicepilotMask") is not None
    assert [picture.findtext("type") for picture in pictures] == ["licensePlatePicture", "detectionPicture"]
    assert [picture.findtext("fileName") for picture in pictures] == [saved["plate_image_filename"], "gate_779935.jpg"]
    assert pictures[0].find("absTime") is not None and pictures[1].find("absTime") is None
    assert pictures[1].findtext("plateRect/width") == "16"
    assert pictures[1].findtext("vehicelRect/width") == "47"
    assert (folder / "gate_779935.jpg").read_bytes() == image.getvalue()
    with Image.open(folder / saved["plate_image_filename"]) as crop:
        assert crop.size == (16, 8)
