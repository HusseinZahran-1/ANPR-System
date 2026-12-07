"""FastAPI application entry point."""

from pathlib import Path
import asyncio
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.keys import router as keys_router
from app.api.routes import router
from app.camera.routes import router as camera_router
from app.camera.settings import export_router, router as camera_settings_router
from app.camera.isapi2 import router as isapi2_router
from app.camera.archive import recent_captures
from app.camera.events import events
from app.ocr.learning_routes import router as learning_router, schedule_training


@asynccontextmanager
async def lifespan(_app: FastAPI):
    for record, image in recent_captures():
        events.add(camera_id=record["camera_id"], filename=record["original_filename"],
                   content_type=record["content_type"], image=image,
                   result=record["result"], event_id=record["event_id"],
                   captured_at=record["captured_at"])
    task = asyncio.create_task(schedule_training())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

app = FastAPI(
    title="Jordan ANPR",
    description="Jordan-focused license plate detection, OCR, and validation.",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(router)
app.include_router(keys_router)
app.include_router(camera_router)
app.include_router(camera_settings_router)
app.include_router(export_router)
app.include_router(isapi2_router)
app.include_router(learning_router)
app.mount("/assets", StaticFiles(directory=Path(__file__).parent / "demo" / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(Path(__file__).parent / "demo" / "workspace.html",
                        media_type="text/html; charset=utf-8")


@app.get("/settings", include_in_schema=False)
def settings_page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "demo" / "export_settings.html",
                        media_type="text/html; charset=utf-8",
                        headers={"Cache-Control": "no-store"})


@app.get("/camera-settings", include_in_schema=False)
def camera_settings_page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "demo" / "settings.html",
                        media_type="text/html; charset=utf-8",
                        headers={"Cache-Control": "no-store"})


@app.get("/demo", include_in_schema=False)
def demo() -> FileResponse:
    """Serve the company demo on the same origin as the API."""
    return FileResponse(Path(__file__).parent / "demo" / "index.html",
                        media_type="text/html; charset=utf-8")


@app.get("/live", include_in_schema=False)
def live() -> FileResponse:
    """Serve the local camera monitor."""
    return FileResponse(Path(__file__).parent / "demo" / "live.html",
                        media_type="text/html; charset=utf-8")



@app.get("/api", include_in_schema=False)
def api_console() -> FileResponse:
    """Serve the English key management and inference console."""
    return FileResponse(Path(__file__).parent / "demo" / "api.html",
                        media_type="text/html; charset=utf-8",
                        headers={"Cache-Control": "no-store"})


@app.get("/models", include_in_schema=False)
def learning_page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "demo" / "models.html",
                        media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})
