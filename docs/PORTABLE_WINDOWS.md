# Jordan ANPR portable web demo for Windows x64

Extract the entire archive to a writable folder. Double-click **Start-ANPR.cmd**.
Wait for the browser to open, then select **Analyze an image** and upload a JPG
or PNG. Keep the console open while using the site. Press Ctrl+C in the console
to stop the service.

The bundle includes Python, dependencies and local weights. The NVIDIA edition
ships a CUDA-enabled PyTorch runtime. With a compatible driver it selects a GPU
automatically and prints its name in the console. If that runtime cannot execute
a GPU probe, the default `DEVICE=auto` selects the CPU. The lightweight CPU
edition uses the CPU. Both open the local dashboard at `http://127.0.0.1:8000/`
on a fresh installation. The camera receiver also listens on the computer's
IPv4 network interfaces. Only camera ingestion and `/health` are served over
the LAN. On the receiver PC, use `/api` to test without a key. Send a multipart
`file` to `POST /v1/predict`. Optional `export_mode` is `image`, `xml`, or `both`.

To connect a camera, open **Camera settings** on the receiver PC. Set the host
field to that PC's IP address as seen from the camera network. Use HTTP, port
8000, the generated Host URL and Detection Picture in the camera's ISAPI2
settings. Confirm from a device on the camera network that the receiver's
`/health` responds, and send a capture. A saved Host Port is applied on the
next startup. `--port` overrides it for that run, and `--local-only` limits
the service to the receiver PC. On an existing installation, carry forward
`data/portable.env` with the rest of `data` to keep the camera's current URL token.
The demo's captures and exports go under `data/` in the extracted folder.
Use `VERSION.json` to check the package version, Git revision, Torch runtime
and model checksums. To select a particular visible GPU use
`Start-ANPR.cmd --device cuda:1` or set `DEVICE=cuda:1` in `.env`.
Use `--device cpu` to force the CPU for comparison. An explicitly requested
unavailable device stops startup with an error. Check `/health` and the
inference response's `meta.device` to confirm the selected device.
For an isolated OCR comparison the bundle also supports
`OCR_LAYOUT_MODE=rectify_unfold_compact_v6` in its `.env`.

The source repository contains the packaging scripts. The bundle includes model
weights and ships with an empty capture history.

## Rebuild

From the Windows x64 project environment, stage the matching GPU wheels in
a separate empty directory. For the NVIDIA edition:

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --target <cuda-packages> --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128 torchvision==0.26.0+cu128
.\.venv\Scripts\python.exe scripts/build_portable_windows.py --source <reviewed-checkout> --weights-root . --torch-packages <cuda-packages> --output <new-stage-folder> --version v0.1.2
```

The CUDA build and driver must support the graphics card.
[NVIDIA CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)

To build a lightweight CPU edition:

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --target <cpu-packages> --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu torchvision==0.26.0+cpu
.\.venv\Scripts\python.exe scripts/build_portable_windows.py --source <reviewed-checkout> --weights-root . --cpu-packages <cpu-packages> --output <new-stage-folder> --version v0.1.2
```

Zip the staged folder after a successful local test from an extracted copy.
Use the documented trusted checkpoints. Keep the package's original archive
separate from the copy that runs and collects data.

For a different GPU vendor, build from a compatible runtime with matching
TorchVision and its dependencies. PyTorch reports supported AMD ROCm cards
through the `cuda` API, and Intel cards through `xpu`. Availability depends on
the vendor's supported operating systems, cards and drivers. Verify the full
inference pipeline on the target machine. The optional EasyOCR authority
reader uses CPU for XPU or multi-GPU configurations.
[AMD Windows matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html)
[Intel XPU setup](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html)
