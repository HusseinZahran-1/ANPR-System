"""Start the Windows camera receiver and open the local ANPR dashboard."""

import argparse
import os
from pathlib import Path
import secrets
import socket
from threading import Event, Thread
import webbrowser


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, help="Override the saved camera port (default 8000)")
    parser.add_argument("--local-only", action="store_true", help="Disable the LAN camera listener")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--device", help="auto, cpu, cuda[:index], or xpu[:index]")
    args = parser.parse_args()
    if args.port is not None and not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    root = Path(__file__).resolve().parent
    os.chdir(root)
    # torchvision's native extension needs the CPU Torch DLLs on Windows.
    # Keep the directory handle alive until the server exits.
    dll_path = root / "runtime" / "Lib" / "site-packages" / "torch" / "lib"
    torch_dlls = os.add_dll_directory(str(dll_path))
    os.environ.update({
        "YOLO_CONFIG_DIR": str(root / "data" / "ultralytics"),
        "YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false",
        "YOLO_VERBOSE": "false",
    })
    state = root / "data"
    state.mkdir(exist_ok=True)
    private = state / "portable.env"
    try:
        with private.open("x", encoding="ascii") as stream:
            for name in ("CAMERA_API_KEY", "CAMERA_ISAPI_TOKEN", "SITE_ADMIN_KEY", "INFERENCE_ADMIN_KEY"):
                stream.write(f"{name}={secrets.token_urlsafe(32)}\n")
    except FileExistsError:
        pass
    from dotenv import load_dotenv
    load_dotenv(private, override=True)
    if args.device is not None:
        os.environ["DEVICE"] = args.device

    import uvicorn
    from app.api.config import DEFAULT_PORT, get_settings
    from app.camera.settings import camera_preferences, isapi_destination

    preferences, _ = camera_preferences()
    port = args.port if args.port is not None else preferences.public_port or DEFAULT_PORT
    host = "127.0.0.1" if args.local_only else "0.0.0.0"
    os.environ.update({"HOST": host, "PORT": str(port), "ANPR_PORTABLE_CAMERA_RECEIVER": "1"})

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            listener.bind((host, port))
        except OSError as exc:
            raise SystemExit(f"Can't listen on {host}:{port}. Close the previous ANPR instance or free that port. ({exc})") from None
        port = listener.getsockname()[1]
        os.environ["PORT"] = str(port)
        from app.api.routes import load_inference_profile
        from app.device import device_label
        settings = get_settings()
        print(f"ANPR inference device: {device_label(settings.device)}", flush=True)
        print("Loading local models...", flush=True)
        try:
            load_inference_profile()
        except Exception as exc:
            raise RuntimeError("Could not load the packaged gate models.") from exc

        server = uvicorn.Server(uvicorn.Config(
            "app.main:app", host=host, port=port, access_log=False, proxy_headers=False,
        ))
        finished = Event()

        def announce() -> None:
            while not server.started:
                if finished.wait(0.1):
                    return
            url = f"http://127.0.0.1:{port}/"
            print(f"Open {url} in your browser. Press Ctrl+C here to stop.", flush=True)
            if not args.local_only:
                destination = isapi_destination(settings, preferences)
                advertised = destination["host_ip"] or "this PC's LAN IP"
                print(f"Camera receiver listening on HTTP port {port}. Camera host: {advertised}. "
                      "Copy the Host URL from Camera settings.", flush=True)
            if not args.no_browser:
                webbrowser.open(url)

        Thread(target=announce, daemon=True).start()
        try:
            server.run(sockets=[listener])
        finally:
            finished.set()
            torch_dlls.close()
        if not server.started:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
