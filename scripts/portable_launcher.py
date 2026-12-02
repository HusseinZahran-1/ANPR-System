"""Start the portable Windows ANPR service on loopback and open its dashboard."""

import argparse
import os
from pathlib import Path
import secrets
import socket
from threading import Event, Thread
import webbrowser


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--device", help="auto, cpu, cuda[:index], or xpu[:index]")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    os.chdir(root)
    # torchvision's native extension needs the CPU Torch DLLs on Windows.
    # Keep the directory handle alive until the server exits.
    dll_path = root / "runtime" / "Lib" / "site-packages" / "torch" / "lib"
    torch_dlls = os.add_dll_directory(str(dll_path))
    os.environ.update({
        "HOST": "127.0.0.1",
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

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        listener.bind(("127.0.0.1", args.port))
        port = listener.getsockname()[1]
        os.environ["PORT"] = str(port)
        from app.api.config import get_settings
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
            "app.main:app", host="127.0.0.1", port=port, access_log=False,
        ))
        finished = Event()

        def announce() -> None:
            while not server.started:
                if finished.wait(0.1):
                    return
            url = f"http://127.0.0.1:{port}/"
            print(f"Open {url} in your browser. Press Ctrl+C here to stop.", flush=True)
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
