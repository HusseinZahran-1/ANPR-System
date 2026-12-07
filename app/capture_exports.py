"""Write one original image and its XML analysis as a single capture bundle."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from typing import Literal
import re
from uuid import uuid4
from xml.etree import ElementTree as ET
from zoneinfo import ZoneInfo

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from app.api.config import resolve_path
from app.validator.jordanian_validator import normalize_text


class CaptureExport(BaseModel):
    id: str
    folder: str
    image_filename: str | None = None
    xml_filename: str | None = None


def _add_fields(parent: ET.Element, pairs: dict) -> None:
    for name, value in pairs.items():
        field = ET.SubElement(parent, name)
        if value is not None:
            text = str(value).lower() if isinstance(value, bool) else str(value)
            field.text = re.sub(r"[^\u0009\u000a\u000d\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]", "", text)


def _add_box(parent: ET.Element, box: list | tuple | None) -> None:
    if box is not None:
        ET.SubElement(parent, "box", dict(zip(("x1", "y1", "x2", "y2"), map(str, box), strict=True)))


def _xml(export: CaptureExport, image: bytes, result: dict, source: str, captured_at: str,
         camera_id: str | None) -> bytes:
    root = ET.Element("anpr_capture", {"schema_version": "1", "id": export.id})
    _add_fields(root, {
        "source": source,
        "captured_at": captured_at,
        "camera_id": camera_id,
    })
    ET.SubElement(root, "export", {
        "folder": export.folder,
        "xml_filename": export.xml_filename or "",
    })
    image_node = ET.SubElement(root, "image", {
        "filename": export.image_filename or "",
        "sha256": hashlib.sha256(image).hexdigest(),
        "bytes": str(len(image)),
    })
    _add_fields(image_node, {"original_filename": result.get("image_path")})

    plates = ET.SubElement(root, "plates")
    detections = result.get("detections", [])
    decisions = result.get("decisions", [])
    validations = result.get("validations", [])
    meta = result.get("meta", {})

    summary = ET.SubElement(root, "analysis")
    _add_fields(summary, {
        "plate_count": len(detections),
        "vehicle_count": len(result.get("vehicles", [])),
        "requires_human_review": meta.get("requires_human_review", True),
        "country_verified": meta.get("country_verified", False),
        "device": meta.get("device"),
        "ocr_layout_mode": meta.get("ocr_layout_mode"),
        "detector_candidate_count": meta.get("detector_candidate_count"),
        "fragment_input_candidate_count": meta.get("fragment_input_candidate_count"),
        "fragment_merge_applied": meta.get("fragment_merge_applied"),
    })
    if decisions and not detections:
        _add_fields(summary, {
            "decision": decisions[0].get("decision"),
            "reason": decisions[0].get("reason"),
        })

    for index, reading in enumerate(result.get("ocr_results", [])):
        plate = ET.SubElement(plates, "plate", {"index": str(index)})
        parts = reading.get("plate_parts") or {}
        _add_fields(plate, {
            "original_ocr": reading.get("text"),
            "full_text": parts.get("full_text", reading.get("text")),
            "registration_code": parts.get("plate_code"),
            "plate_number": parts.get("plate_number"),
            "split_basis": parts.get("split_basis"),
            "ocr_confidence": reading.get("ocr_conf"),
            "ocr_layout_mode": reading.get("ocr_layout_mode", meta.get("ocr_layout_mode")),
            "possible_authority_text": reading.get("possible_authority_text"),
            "primary_ocr_text": reading.get("primary_ocr_text"),
            "requires_human_review": parts.get("requires_human_review", True),
        })
        if index < len(detections):
            detection = detections[index]
            _add_box(plate, detection.get("box"))
            _add_fields(plate, {
                "detector_confidence": detection.get("det_conf"),
                "detector_source": detection.get("detector_source", "primary"),
            })
        if index < len(decisions):
            decision = decisions[index]
            _add_fields(plate, {
                "decision": decision.get("decision"),
                "decision_reason": decision.get("reason"),
                "country_verified": decision.get("country_verified", False),
            })
        if index < len(validations):
            validation = validations[index]
            _add_fields(ET.SubElement(plate, "validation"), {
                "classification": validation.get("classification"),
                "matched_rule": validation.get("matched_rule"),
                "reason": validation.get("reason"),
            })

    vehicles = ET.SubElement(root, "vehicles", {
        "status": result.get("vehicle_status", "disabled"),
    })
    for value in result.get("vehicles", []):
        vehicle = ET.SubElement(vehicles, "vehicle")
        vehicle_type = _export_vehicle_type(value)
        _add_fields(vehicle, {
            "type": vehicle_type,
            "vehicle_type": vehicle_type,
            "detection_class": value.get("detection_class"),
            "detector_confidence": value.get("det_conf"),
            "requires_human_review": value.get("requires_human_review", True),
        })
        _add_box(vehicle, value.get("box"))
        for index in value.get("plate_indices", []):
            ET.SubElement(vehicle, "plate_ref", {"index": str(index)})

    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)

def _export_vehicle_type(vehicle: dict) -> str | None:
    if vehicle.get("type_ambiguous"):
        return "Unknown"
    return (vehicle.get("detection_class") or "").title() or None


def export_basename(result: dict, capture_id: str) -> str:
    from app.export_names import filename_attribute

    readings = result.get("ocr_results", [])
    reading = readings[0] if readings else {}
    parts = reading.get("plate_parts") or {}
    plate = normalize_text(parts.get("full_text") or reading.get("text", ""))
    vehicles = result.get("vehicles", [])
    primary = vehicles[0] if vehicles else {}
    vehicle_type = _export_vehicle_type(primary)
    attributes = [filename_attribute(vehicle_type)]

    return "_".join(["ANPR", plate if 1 <= len(plate) <= 16 else capture_id, *attributes])


def capture_basename(preferences, result: dict, capture_id: str, stamp: str,
                     camera_id: str | None = None) -> str:
    from app.export_names import filename_attribute, render_template

    prefix = preferences.export_prefix or ("JO_MVTC_BAYADER" if preferences.export_xml_format == "camera" else "ANPR")
    readings = result.get("ocr_results") or []
    reading = readings[0] if readings else {}
    plate = normalize_text((reading.get("plate_parts") or {}).get("full_text") or reading.get("text", ""))
    if not 1 <= len(plate) <= 16:
        plate = capture_id
    if preferences.export_name_template:
        vehicles = result.get("vehicles") or []
        vehicle_type = _export_vehicle_type(vehicles[0]) if vehicles else None
        return render_template(preferences.export_name_template, {
            "prefix": prefix, "timestamp": stamp, "plate": plate, "capture_id": capture_id,
            "vehicle_type": filename_attribute(vehicle_type), "camera_id": filename_attribute(camera_id),
        })
    if preferences.export_prefix or preferences.export_xml_format == "camera":
        return f"{prefix}_{stamp}_{plate}"
    return export_basename(result, capture_id)


def export_root(preferences=None) -> Path:
    if preferences is None:
        from app.camera.settings import camera_preferences

        preferences, _ = camera_preferences()
    return resolve_path(preferences.export_folder or os.getenv("ANPR_EXPORT_DIR") or "data/processed/anpr_exports")


def export_location(previous: dict) -> dict:
    """Resolve an older live event through the local migration index, when available."""
    if "folder" in previous:
        return previous
    fallback = resolve_path(os.getenv("ANPR_EXPORT_DIR") or "data/processed/anpr_exports")
    for folder in dict.fromkeys((export_root(), fallback)):
        index = folder / ".legacy-index.json"
        try:
            location = json.loads(index.read_text(encoding="utf-8")).get(previous.get("id"))
        except (OSError, json.JSONDecodeError):
            continue
        if location is not None:
            return location
    return previous


def _reserve_name(folder: Path, basename: str) -> Path | None:
    reservation = folder / f".{basename}.lock"
    try:
        reservation.touch(exist_ok=False)
    except FileExistsError:
        return None
    if any((folder / (basename + ext)).exists() for ext in (".jpg", ".png", ".xml")):
        reservation.unlink()
        return None
    return reservation


def _plate_jpeg(image: bytes, result: dict) -> bytes | None:
    detection = next(iter(result.get("detections") or []), {})
    box = detection.get("box")
    if not box or len(box) != 4:
        return None
    try:
        with Image.open(BytesIO(image)) as scene:
            x1, y1, x2, y2 = (int(value) for value in box)
            rect = (max(0, x1), max(0, y1), min(scene.width, x2), min(scene.height, y2))
            if rect[0] >= rect[2] or rect[1] >= rect[3]:
                return None
            output = BytesIO()
            scene.crop(rect).convert("RGB").save(output, format="JPEG", quality=95)
            return output.getvalue()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return None


def save_export(image: bytes, suffix: str, result: dict, *, source: str,
                capture_id: str | None = None, captured_at: str | None = None,
                camera_id: str | None = None,
                export_mode: Literal["both", "image", "xml"] | None = None) -> dict:
    """Save to the local day folder, publishing the XML after its original image."""
    capture_id = capture_id or uuid4().hex
    if suffix not in {".jpg", ".png"} or not re.fullmatch(r"[0-9a-f]{32}", capture_id):
        raise ValueError("invalid export ID or image extension")
    from app.camera.settings import camera_preferences
    from app.camera.ftp_xml import camera_export_xml

    preferences, _ = camera_preferences()
    mode = export_mode or preferences.export_mode
    now = datetime.now(timezone.utc)
    captured = datetime.fromisoformat(captured_at) if captured_at else now
    if captured.tzinfo is None:
        raise ValueError("capture time must include a timezone")
    local = captured.astimezone(ZoneInfo("Asia/Amman"))
    stamp = local.strftime("%Y%m%d%H%M%S%f")[:-3]
    day = local.date().isoformat()
    basename = capture_basename(preferences, result, capture_id, stamp, camera_id)
    folder = export_root(preferences) / day
    folder.mkdir(parents=True, exist_ok=True)

    reservation = _reserve_name(folder, basename)
    if reservation is None:
        basename += f"_{capture_id}"
        reservation = _reserve_name(folder, basename)
    if reservation is None:
        raise FileExistsError("capture name is already in use")

    export = CaptureExport(id=capture_id, folder=day, image_filename=basename + suffix if mode != "xml" else None,
                           xml_filename=basename + ".xml" if mode != "image" else None)
    plate_filename = None
    plate_reservation = None
    try:
        files = []
        if export.image_filename:
            files.append((export.image_filename, image))
        if export.xml_filename:
            if preferences.export_xml_format == "camera":
                crop = _plate_jpeg(image, result) if export.image_filename else None
                if crop is not None:
                    plate_name = f"{basename}_plate"
                    plate_reservation = _reserve_name(folder, plate_name)
                    if plate_reservation is None:
                        plate_name += f"_{capture_id}"
                        plate_reservation = _reserve_name(folder, plate_name)
                    if plate_reservation is None:
                        raise FileExistsError("plate crop name is already in use")
                    plate_filename = plate_name + ".jpg"
                    files.append((plate_filename, crop))
                xml = camera_export_xml(export.id, export.image_filename, result, local, stamp,
                                        plate_filename=plate_filename)
            else:
                xml = _xml(export, image, result, source, captured.isoformat(), camera_id)
            files.append((export.xml_filename, xml))
        # Stage directly in the final directory so Windows files inherit the
        # export folder's ACL, even when publication uses an atomic rename.
        staged = []
        published = []
        try:
            for name, content in files:
                pending = folder / f".pending-{uuid4().hex}.tmp"
                with pending.open("xb") as stream:
                    staged.append((pending, folder / name))
                    stream.write(content)
                    stream.flush()
                    os.fsync(stream.fileno())
            for pending, destination in staged:
                pending.replace(destination)
                published.append(destination)
        except OSError:
            for destination in published:
                destination.unlink(missing_ok=True)
            raise
        finally:
            for pending, _ in staged:
                pending.unlink(missing_ok=True)
    finally:
        if plate_reservation is not None:
            plate_reservation.unlink(missing_ok=True)
        reservation.unlink(missing_ok=True)
    saved = export.model_dump()
    if plate_filename:
        saved["plate_image_filename"] = plate_filename
    return saved
