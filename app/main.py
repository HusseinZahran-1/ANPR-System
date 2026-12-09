"""FastAPI application entry point."""

from pathlib import Path
import asyncio
from contextlib import asynccontextmanager, suppress
import os
import re

from fastapi import FastAPI, Request
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.keys import router as keys_router
from app.api.local_access import is_direct_loopback
from app.api.routes import router
from app.camera.routes import router as camera_router
from app.camera.settings import export_router, router as camera_settings_router
from app.camera.isapi2 import router as isapi2_router
from app.camera.archive import recent_captures
from app.camera.events import events
from app.ocr.learning_routes import router as learning_router, schedule_training
from app.demo_pages import PAGES, operator_page, render_page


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
    docs_url=None,
    redoc_url=None,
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


@app.middleware("http")
async def portable_lan_access(request: Request, call_next):
    """The portable LAN listener serves camera ingestion and readiness only."""
    if os.getenv("ANPR_PORTABLE_CAMERA_RECEIVER") == "1" and not is_direct_loopback(request):
        path = request.url.path
        ingest = request.method == "POST" and re.fullmatch(
            r"/camera/(?:events|bridge/[^/]+|isapi2/[^/]+(?:/[^/]+)?)", path,
        )
        readiness = request.method in {"GET", "HEAD"} and path == "/health"
        if not ingest and not readiness:
            return JSONResponse({"detail": "Open the ANPR dashboard on the receiver computer."}, status_code=404)
    return await call_next(request)


for page_path, _, filename in PAGES:
    if filename is not None:
        app.add_api_route(page_path, operator_page, methods=["GET"], include_in_schema=False,
                          response_class=HTMLResponse)


@app.get("/docs", include_in_schema=False)
def api_docs(request: Request) -> HTMLResponse:
    docs = get_swagger_ui_html(openapi_url=request.url_for("openapi").path, title="Jordan ANPR | API docs")
    return render_page(request, docs.body.decode())


@app.get("/redoc", include_in_schema=False)
def api_reference(request: Request) -> HTMLResponse:
    docs = get_redoc_html(openapi_url=request.url_for("openapi").path, title="Jordan ANPR | API reference")
    return render_page(request, docs.body.decode())
