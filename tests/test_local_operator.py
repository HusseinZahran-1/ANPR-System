from fastapi.testclient import TestClient

from app.api import routes
from app.api.config import Settings
from app.camera import routes as camera_routes
from app.main import app


def test_all_operator_pages_share_the_complete_navigation():
    client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 55000))
    routes = ("/", "/demo", "/live", "/api", "/settings", "/camera-settings", "/models", "/docs")
    for path in (*routes, "/redoc"):
        response = client.get(path)
        assert response.status_code == 200
        assert '<body data-access="local">' in response.text
        nav = response.text.split('<nav aria-label="Main navigation">', 1)[1].split("</nav>", 1)[0]
        assert all(f'href="{link}"' in nav for link in routes)
        active = "/docs" if path == "/redoc" else path
        assert f'href="{active}" aria-current="page"' in nav
        assert nav.count('aria-current="page"') == 1


def test_local_api_and_live_view_work_without_entering_keys(monkeypatch):
    settings = Settings(inference_api_key="inference-fixture", camera_api_key="camera-fixture")
    monkeypatch.setattr(routes, "get_settings", lambda: settings)
    monkeypatch.setattr(camera_routes, "get_settings", lambda: settings)
    monkeypatch.setattr(routes, "load_inference_profile", lambda: ("fixture", {}))

    async def store(file, camera_id):
        await file.close()
        return {"camera_id": camera_id}

    monkeypatch.setattr(camera_routes, "_store_camera_image", store)
    local = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 55000))
    headers = {"X-Camera-Viewer": "1"}
    assert local.get("/v1/ready").status_code == 200
    assert local.get("/camera/viewer/session", headers=headers).json()["connected"]
    assert local.post("/camera/events", files={"file": ("image.jpg", b"fixture", "image/jpeg")}).status_code == 201
    assert local.get("/v1/ready", headers={"Origin": "https://example.test"}).status_code == 401
    assert local.get("/v1/ready", headers={"X-Forwarded-For": "192.0.2.50"}).status_code == 401

    remote = TestClient(app, base_url="http://192.0.2.10", client=("192.0.2.50", 55000))
    assert remote.get("/v1/ready").status_code == 401
    assert not remote.get("/camera/viewer/session", headers=headers).json()["connected"]
    assert remote.get("/v1/ready", headers={"X-Inference-Key": settings.inference_api_key}).status_code == 200
