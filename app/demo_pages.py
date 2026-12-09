"""Server-rendered navigation shared by the operator pages."""

from pathlib import Path

from fastapi import Request
from fastapi.responses import HTMLResponse

from app.api.local_access import is_direct_loopback

DEMO = Path(__file__).parent / "demo"
PAGES = (
    ("/", "Overview", "workspace.html"),
    ("/demo", "Image analysis", "index.html"),
    ("/live", "Live camera", "live.html"),
    ("/api", "API console", "api.html"),
    ("/settings", "Export settings", "export_settings.html"),
    ("/camera-settings", "Camera settings", "settings.html"),
    ("/models", "OCR learning", "models.html"),
    ("/docs", "API docs", None),
)


def render_page(request: Request, html: str) -> HTMLResponse:
    active = "/docs" if request.url.path == "/redoc" else request.url.path
    links = []
    for route, label, _ in PAGES:
        current = ' aria-current="page"' if route == active else ""
        links.append(f'<a href="{route}"{current}>{label}</a>')
    access = "local" if is_direct_loopback(request) else "remote"
    navigation = (
        '<header class="site-bar"><a class="site-brand" href="/">Jordan ANPR</a>'
        '<nav aria-label="Main navigation">' + "".join(links) + "</nav></header>"
    )
    html = html.replace("</head>", '<link rel="stylesheet" href="/assets/navigation.css">\n</head>', 1)
    html = html.replace("<body>", f'<body data-access="{access}">\n{navigation}', 1)
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


def operator_page(request: Request) -> HTMLResponse:
    filename = next(filename for route, _, filename in PAGES if route == request.url.path)
    return render_page(request, (DEMO / filename).read_text(encoding="utf-8"))
