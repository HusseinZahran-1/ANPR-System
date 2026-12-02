"""Stage a private Windows x64 bundle from reviewed source and local weights."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys


MODELS = {
    "MODEL_DETECTOR_PATH": "models/phase6_detector/yolov8n_plate_baseline/weights/best.pt",
    "CAMERA_DETECTOR_PATH": "models/phase38_detector/jordan_yolov8n_v6_manual_recovery/weights/best.pt",
    "MODEL_OCR_PATH": "models/phase13_ocr/jordan_crnn_v4_layout/weights/best.pt",
    "FALLBACK_DETECTOR_PATH": "models/phase80_detector/jordan_yolov8n_v10_public_balanced/weights/best.pt",
    "CAMERA_RECOVERY_DETECTOR_PATH": "models/phase80_detector/jordan_yolov8n_v10_public_balanced/weights/last.pt",
    "AUTHORITY_REGION_MODEL_PATH": "models/pretrained/easyocr/english_g2.pth",
    "VEHICLE_DETECTOR_PATH": "models/pretrained/vehicle_detector/yolo11s.pt",
}
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Reviewed Git checkout")
    parser.add_argument("--weights-root", type=Path, required=True)
    runtime_wheels = parser.add_mutually_exclusive_group(required=True)
    runtime_wheels.add_argument("--cpu-packages", type=Path)
    runtime_wheels.add_argument("--torch-packages", type=Path,
                                help="isolated Windows x64 staging directory with a matching torch and torchvision runtime")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or struct.calcsize("P") != 8:
        parser.error("run using the project's 64-bit Python 3.12 on Windows")
    torch_packages = args.torch_packages or args.cpu_packages
    runtime_distributions = {}
    for package in ("torch", "torchvision"):
        pattern = f"{package}-*+cpu.dist-info" if args.cpu_packages else f"{package}-*.dist-info"
        distributions = list(torch_packages.glob(pattern))
        if not (torch_packages / package).is_dir() or len(distributions) != 1:
            parser.error(f"expected one installed {package} wheel in the runtime staging directory")
        runtime_distributions[package] = distributions[0].name.removesuffix(".dist-info")
    for name in MODELS.values():
        if not (args.weights_root / name).is_file():
            parser.error(f"missing checkpoint: {name}")

    git = ["git", "-C", str(args.source)]
    changed = subprocess.check_output(
        [*git, "status", "--porcelain", "--untracked-files=no", "--",
         "app", "docs/PORTABLE_WINDOWS.md", "scripts/portable_launcher.py"],
        text=True,
    )
    if changed.strip():
        parser.error("commit the reviewed application and portable documentation before packaging")
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    out = args.output.resolve()
    out.mkdir(parents=True)
    tracked = subprocess.check_output(
        [*git, "ls-files", "-z", "--", "app"],
        text=True,
    ).split("\0")
    for filename in filter(None, tracked):
        subprocess.run(
            [*git, "ls-files", "--error-unmatch", filename],
            check=True, stdout=subprocess.DEVNULL,
        )
        target = out / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.source / filename, target)

    runtime = out / "runtime"
    runtime.mkdir()
    base = Path(sys.base_prefix)
    for name in ("python.exe", "python312.dll", "python3.dll", "vcruntime140.dll",
                 "vcruntime140_1.dll", "LICENSE.txt"):
        shutil.copy2(base / name, runtime / name)
    shutil.copytree(base / "DLLs", runtime / "DLLs", ignore=IGNORE)
    shutil.copytree(base / "Lib", runtime / "Lib",
                    ignore=shutil.ignore_patterns("site-packages", "__pycache__", "*.pyc", "test", "ensurepip"))
    packages = runtime / "Lib/site-packages"
    packages.mkdir()
    original = Path(sys.prefix) / "Lib/site-packages"
    excluded = {"torch", "torchvision", "torchgen", "functorch", "onnxruntime",
                "clip", "pip", "pytest", "_pytest", "ninja", "bin", "Scripts", "__pycache__"}
    for item in original.iterdir():
        if item.name in excluded or item.name.startswith(
            ("torch-", "torchvision-", "onnxruntime-", "clip-", "pip-", "pytest-", "ninja-")
        ) or item.suffix in {".pth", ".pyc"}:
            continue
        target = packages / item.name
        if item.is_dir():
            shutil.copytree(item, target, ignore=IGNORE)
        else:
            shutil.copy2(item, target)
    shutil.copytree(torch_packages, packages, dirs_exist_ok=True, ignore=IGNORE)
    (runtime / "python312._pth").write_text(".\nDLLs\nLib\nLib/site-packages\n..\n", encoding="ascii")

    hashes = {}
    for name in MODELS.values():
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.weights_root / name, target)
        with target.open("rb") as file:
            hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    (out / ".env").write_text(
        "".join(f"{key}={value}\n" for key, value in MODELS.items())
        + "HOST=127.0.0.1\nDEVICE=auto\nOCR_LAYOUT_MODE=rectify_unfold_rows_v4\n"
        + "CAMERA_MERGE_FALLBACK_FRAGMENTS=true\nCAMERA_AUTO_CONNECT_LOCAL=true\n",
        encoding="ascii",
    )
    (out / "VERSION.json").write_text(
        json.dumps({"version": args.version, "source": revision,
                    "runtime_distributions": runtime_distributions, "checkpoint_sha256": hashes}, indent=2),
        encoding="utf-8",
    )
    launcher = args.source / "scripts/portable_launcher.py"
    shutil.copyfile(launcher, out / launcher.name)
    (out / "Start-ANPR.cmd").write_text(
        '@echo off\nsetlocal\ncd /d "%~dp0"\n"%~dp0runtime\\python.exe" -B "%~dp0portable_launcher.py" %*\n'
        'if errorlevel 1 pause\n', encoding="ascii",
    )
    shutil.copyfile(args.source / "docs/PORTABLE_WINDOWS.md", out / "README.md")


if __name__ == "__main__":
    main()
