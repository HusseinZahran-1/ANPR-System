"""Persistent camera endpoint and credential settings for the local operator."""

from __future__ import annotations

from contextlib import closing
import hashlib
import hmac
from ipaddress import ip_address
import os
from pathlib import Path
import re
import socket
import sqlite3
from tempfile import TemporaryFile
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, field_validator

from app.api.config import DEFAULT_PORT, Settings, get_settings, resolve_path
from app.api.local_access import is_direct_loopback
from app.export_names import validate_template

router = APIRouter(prefix="/ops/camera-settings", tags=["operator"])
export_router = APIRouter(prefix="/ops/export-settings", tags=["operator"])
_admin_header = APIKeyHeader(name="X-Site-Admin-Key", auto_error=False)
DEFAULT_BRIDGE = "/camera/events"


class ExportPreferences(BaseModel):
    export_mode: Literal["both", "image", "xml"] = "both"
    export_prefix: str = Field(default="", pattern=r"^[A-Za-z0-9_-]{0,48}$")
    export_name_template: str = Field(default="", max_length=200)
    export_xml_format: Literal["native", "camera"] = "native"
    export_folder: str = Field(default="", max_length=2048)

    @field_validator("export_name_template")
    @classmethod
    def check_export_template(cls, value: str) -> str:
        return validate_template(value)


class CameraPreferences(ExportPreferences):
    public_host: str = ""
    public_port: int | None = Field(default=None, ge=1, le=65535)
    transport: Literal["HTTP", "HTTPS"] | None = None
    bridge_alias: str = Field(default="", pattern=r"^(?:[a-z0-9][a-z0-9-]{0,39})?$")
    isapi_enabled: bool = True
    isapi_alias: str = Field(default="", pattern=r"^(?:[a-z0-9][a-z0-9-]{0,39})?$")
    isapi_heartbeat_s: int = Field(default=0, ge=0, le=86400)
    isapi_picture_type: Literal["All", "License Plate Picture", "Detection Picture", "Not Upload Picture"] = "Detection Picture"

    @field_validator("public_host")
    @classmethod
    def validate_host(cls, value: str) -> str:
        value = value.strip()
        if not value:
            return value
        try:
            return str(ip_address(value))
        except ValueError:
            labels = value.split(".")
            if len(value) <= 253 and all(
                re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label) for label in labels
            ):
                return value.lower()
        raise ValueError("enter an IP address or DNS name without a scheme or port")


class CameraUpdate(CameraPreferences):
    camera_key: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{16,128}$")


def _path():
    return resolve_path(os.getenv("CAMERA_SETTINGS_DB") or "data/processed/camera_settings.sqlite3")


def _saved(database: sqlite3.Connection) -> tuple[CameraPreferences, str]:
    row = database.execute("SELECT preferences, key_digest FROM camera_settings WHERE id = 1").fetchone()
    return (CameraPreferences.model_validate_json(row[0]), row[1]) if row else (CameraPreferences(), "")


def _ensure_table(database: sqlite3.Connection) -> None:
    database.execute(
        "CREATE TABLE IF NOT EXISTS camera_settings ("
        "id INTEGER PRIMARY KEY CHECK(id = 1), preferences TEXT NOT NULL, key_digest TEXT NOT NULL)"
    )


def camera_preferences() -> tuple[CameraPreferences, str]:
    path = _path()
    if not path.is_file():
        return CameraPreferences(), ""
    with closing(sqlite3.connect(path)) as database:
        _ensure_table(database)
        return _saved(database)


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def authorize_camera_key(key: str | None, settings: Settings) -> None:
    _, digest = camera_preferences()
    if not digest and not settings.camera_api_key:
        raise HTTPException(status_code=503, detail="CAMERA_API_KEY is not configured")
    if key and hmac.compare_digest(_digest(key), digest or _digest(settings.camera_api_key)):
        return
    raise HTTPException(status_code=401, detail="invalid camera API key")


def camera_destination(settings: Settings, preferences: CameraPreferences | None = None) -> dict:
    if preferences is None:
        preferences, _ = camera_preferences()
    host = preferences.public_host or settings.camera_public_host or settings.host
    if host in {"0.0.0.0", "::"}:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as connection:
                connection.connect(("192.0.2.1", 1))
                host = connection.getsockname()[0]
        except OSError:
            host = ""
    portable = os.getenv("ANPR_PORTABLE_CAMERA_RECEIVER") == "1"
    port = settings.port if portable else preferences.public_port or settings.camera_public_port or settings.port
    transport = "HTTP" if portable else preferences.transport or settings.camera_public_transport
    bridge = f"/camera/bridge/{preferences.bridge_alias}" if preferences.bridge_alias else DEFAULT_BRIDGE
    authority = f"[{host}]" if ":" in host else host
    origin = f"{transport.lower()}://{authority}:{port}" if host else None
    return {"host": host, "port": port, "transport": transport, "bridge_path": bridge,
            "bridge_url": origin + bridge if origin else None,
            "canonical_url": origin + DEFAULT_BRIDGE if origin else None}


def _is_local_settings_request(request: Request) -> bool:
    return request.headers.get("X-ANPR-Local-Settings") == "1" and is_direct_loopback(request)


def _require_admin(request: Request, key: str | None = Security(_admin_header)) -> None:
    if not key and _is_local_settings_request(request):
        return
    expected = get_settings().site_admin_key
    if not expected:
        raise HTTPException(status_code=503, detail="site settings administration is disabled")
    if not key or not hmac.compare_digest(_digest(key), _digest(expected)):
        raise HTTPException(status_code=401, detail="invalid site administrator key")


def isapi_destination(settings: Settings, preferences: CameraPreferences) -> dict:
    endpoint = camera_destination(settings, preferences)
    prefix = f"/camera/isapi2/{preferences.isapi_alias}" if preferences.isapi_alias else "/camera/isapi2"
    return {
        "enabled": preferences.isapi_enabled,
        "version": endpoint["transport"],
        "host_ip": endpoint["host"],
        "host_port": endpoint["port"],
        "host_url": f"{prefix}/{settings.camera_isapi_token}" if settings.camera_isapi_token else None,
        "heartbeat_interval_s": preferences.isapi_heartbeat_s,
        "uploaded_picture_type": preferences.isapi_picture_type,
        "authentication_mode": "None",
        "platform_response_verification": False,
    }


def _describe(settings: Settings, preferences: CameraPreferences, digest: str) -> dict:
    result = {"overrides": preferences.model_dump(), "effective": camera_destination(settings, preferences),
              "isapi2": isapi_destination(settings, preferences),
              "camera_key_configured": bool(digest or settings.camera_api_key), "canonical_path": DEFAULT_BRIDGE}
    if os.getenv("ANPR_PORTABLE_CAMERA_RECEIVER") == "1":
        result["listener"] = {"address": settings.host, "port": settings.port, "transport": "HTTP",
                              "restart_required": (preferences.public_port or DEFAULT_PORT) != settings.port}
    return result


@router.get("", dependencies=[Depends(_require_admin)])
def get_camera_settings(response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    return _describe(get_settings(), *camera_preferences())


@router.post("/preview-export", dependencies=[Depends(_require_admin)])
@export_router.post("/preview", dependencies=[Depends(_require_admin)])
def preview_export(preferences: ExportPreferences, response: Response) -> dict:
    from app.capture_exports import capture_basename

    response.headers["Cache-Control"] = "no-store"
    result = {"ocr_results": [{"text": "1330304"}], "vehicles": [{"detection_class": "car"}]}
    name = capture_basename(preferences, result, "0" * 32, "20260927144306964", "front-gate")
    return {"image_filename": name + ".jpg" if preferences.export_mode != "xml" else None,
            "xml_filename": name + ".xml" if preferences.export_mode != "image" else None}


def _persist_preferences(changes: dict, camera_key: str | None = None) -> tuple[CameraPreferences, str]:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as database, database:
        _ensure_table(database)
        database.execute("BEGIN IMMEDIATE")
        previous, previous_digest = _saved(database)
        preferences = CameraPreferences.model_validate({**previous.model_dump(), **changes})
        digest = _digest(camera_key) if camera_key else previous_digest
        database.execute(
            "INSERT INTO camera_settings (id, preferences, key_digest) VALUES (1, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET preferences=excluded.preferences, key_digest=excluded.key_digest",
            (preferences.model_dump_json(), digest),
        )
    return preferences, digest


@router.put("", dependencies=[Depends(_require_admin)])
def update_camera_settings(update: CameraUpdate, response: Response) -> dict:
    changes = update.model_dump(exclude={"camera_key", "export_folder"}, exclude_unset=True)
    response.headers["Cache-Control"] = "no-store"
    return _describe(get_settings(), *_persist_preferences(changes, update.camera_key))


def _export_description(preferences: CameraPreferences, response: Response) -> dict:
    from app.capture_exports import export_root

    response.headers["Cache-Control"] = "no-store"
    return {"settings": preferences.model_dump(include=set(ExportPreferences.model_fields)),
            "effective_folder": str(export_root(preferences))}


@export_router.get("", dependencies=[Depends(_require_admin)])
def get_export_settings(response: Response) -> dict:
    return _export_description(camera_preferences()[0], response)


@export_router.put("", dependencies=[Depends(_require_admin)])
def update_export_settings(update: ExportPreferences, response: Response) -> dict:
    changes = update.model_dump(exclude_unset=True)
    if "export_folder" in changes:
        folder = update.export_folder.strip()
        if folder:
            try:
                target = Path(folder)
                if not target.is_absolute():
                    raise HTTPException(status_code=422, detail="Enter an absolute folder path on the ANPR computer or a network share.")
                target = target.resolve()
                if target.is_relative_to(resolve_path("data/raw").resolve()):
                    raise HTTPException(status_code=422, detail="Choose a folder outside the original image dataset.")
                target.mkdir(parents=True, exist_ok=True)
                with TemporaryFile(dir=target):
                    pass
                folder = str(target)
            except (OSError, ValueError, RuntimeError) as exc:
                raise HTTPException(status_code=422, detail="The ANPR service could not write to that folder.") from exc
        changes["export_folder"] = folder
    preferences, _ = _persist_preferences(changes)
    return _export_description(preferences, response)
