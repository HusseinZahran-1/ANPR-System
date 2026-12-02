# Jordan ANPR portable web demo for Windows x64

Extract the entire archive to a writable folder. Double-click **Start-ANPR.cmd**.
Wait for the browser to open, then select **Analyze an image** and upload a JPG
or PNG. Keep the console open while using the site. Press Ctrl+C in the console
to stop the service.

The bundle runs on the CPU with its own Python, dependencies and local weights.
It opens a free loopback port, printed in the console along with the local URL.
The dashboard and `/docs` are served on that address. For integration on the same
computer, open `/api` and use `INFERENCE_ADMIN_KEY` from `data/portable.env`
to issue a client key. Send that key as `X-Inference-Key` and multipart
`file` to `POST /v1/predict`. Optional `export_mode` is `image`, `xml`, or `both`.
`/settings` uses `SITE_ADMIN_KEY` from the same private file.

The launcher is for local testing. A physical camera or backend on a different
computer needs a separate network deployment using the deployment guide.
The demo's captures and exports go under `data/` in the extracted folder.
Use `VERSION.json` to check the package version, Git revision and model
checksums. Version 0.1.1 includes the live archive recovery fix and the improved
vehicle linkage. For an isolated comparison, the bundle also supports
`OCR_LAYOUT_MODE=rectify_unfold_compact_v6` in its `.env`.

The source repository contains the packaging scripts. The developer bundle
includes model weights and is intended for private handoff to authorized
recipients. Verify the project and dependency redistribution terms before
publishing any binary release. The bundle ships with an empty capture history.

## Rebuild

From the Windows x64 project environment, install the CPU builds of PyTorch
and torchvision into a separate empty staging directory:

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --target <cpu-packages> --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu torchvision==0.26.0+cpu
.\.venv\Scripts\python.exe scripts/build_portable_windows.py --source <reviewed-checkout> --weights-root . --cpu-packages <cpu-packages> --output <new-stage-folder> --version v0.1.1
```

Zip the staged folder after a successful local test from an extracted copy.
Use the documented trusted checkpoints. Keep the package's original archive
separate from the copy that runs and collects data.
