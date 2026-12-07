"""Run one bounded CPU fine-tune in a separate process."""

from dataclasses import dataclass
from datetime import datetime
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import random
import re
import time
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps
import torch

from app.api.config import get_settings
from app.camera import reviews
from app.ocr import learning
from app.ocr.checkpoints import atomic_torch_save
from app.ocr.layout import prepare_layout
from app.ocr.ocr_engine import ALPHABET, conv_out_width, encode, greedy_decode, load_crnn_checkpoint
from app.pipeline.io import preprocess_for_ocr

SEED = 42
EPOCHS = 3
LEARNING_RATE = .0003
MAX_TRAIN_SAMPLES = 256
MAX_BENCHMARK_SAMPLES = 256


@dataclass
class Sample:
    text: str
    image_path: Path
    box: tuple[int, int, int, int]
    fingerprint: int
    camera: str
    timestamp: float
    recovery: bool
    digest: str


def _read_sample(record_path) -> Sample | None:
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if not all(record.get(field) is True for field in
               ("confirmed_from_pixels", "confirmed_ocr_crop", "plate_present", "plate_readable")):
        return None
    text = record.get("normalized_text", "")
    if record.get("country") != "JORDAN" or not re.fullmatch(r"[A-Z0-9]{3,10}", text):
        return None
    filename = record.get("saved_image_filename", "")
    if not re.fullmatch(re.escape(record_path.stem) + r"\.(?:jpg|png)", filename):
        return None
    result = record["model_result"]
    readings, boxes = result.get("ocr_results", []), result.get("detections", [])
    if len(readings) != 1 or len(boxes) != 1 or readings[0].get("crop_error"):
        return None
    box = readings[0]["crop_box"]
    if box != boxes[0].get("box") or len(box) != 4 or any(type(value) is not int for value in box):
        return None
    image_path = record_path.parent / filename
    content = image_path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != record.get("image_sha256"):
        return None
    with Image.open(BytesIO(content)) as source:
        if source.width * source.height > 50_000_000:
            return None
        scene = ImageOps.exif_transpose(source)
        x1, y1, x2, y2 = box
        if not (0 <= x1 <= x2 - 24 < x2 <= scene.width and 0 <= y1 <= y2 - 12 < y2 <= scene.height):
            return None
        crop = scene.crop(box).convert("RGB")
    sample_pixels = np.asarray(crop.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    fingerprint = int.from_bytes(np.packbits(sample_pixels[:, 1:] > sample_pixels[:, :-1]).tobytes(), "big")
    timestamp = datetime.fromisoformat(record["captured_at"]).timestamp()
    return Sample(text, image_path, tuple(box), fingerprint, record["camera_id"], timestamp,
                  boxes[0].get("detector_source") == "recovery", digest)


def _is_benchmark(text: str) -> bool:
    return hashlib.sha256(text.encode()).digest()[0] < 77


def _provenance(sample: Sample) -> dict:
    return {"digest": sample.digest, "fingerprint": sample.fingerprint,
            "camera": sample.camera, "timestamp": sample.timestamp}


def _related(sample: Sample, previous: dict) -> bool:
    return (sample.digest == previous["digest"] or (sample.fingerprint ^ previous["fingerprint"]).bit_count() <= 4
            or (sample.camera == previous["camera"] and abs(sample.timestamp - previous["timestamp"]) < 5))


def survey(protected: set[str], history: dict[str, list[dict]]) -> tuple[list[Sample], list[Sample]]:
    samples = []
    for path in sorted(reviews.REVIEW_DIR.glob("*.json")):
        if not re.fullmatch(r"[0-9a-f]{32}", path.stem):
            continue
        try:
            sample = _read_sample(path)
        except (ValueError, TypeError, KeyError, AttributeError, OSError, Image.DecompressionBombError):
            continue
        if sample is not None and learning.identity_digest(sample.text) not in protected:
            samples.append(sample)
    unique = {}
    for sample in sorted(samples, key=lambda sample: (sample.timestamp, sample.digest)):
        unique.setdefault(sample.text, sample)
    train, benchmark = [], []
    admitted = []
    for sample in unique.values():
        test_sample = _is_benchmark(sample.text)
        opposite = history["train" if test_sample else "benchmark"]
        if any(_related(sample, item) for item in admitted) or any(_related(sample, item) for item in opposite):
            continue
        admitted.append(_provenance(sample))
        (benchmark if test_sample else train).append(sample)
    return train[-MAX_TRAIN_SAMPLES:], benchmark[-MAX_BENCHMARK_SAMPLES:]


def _prepare(sample, loaded, settings):
    layout = settings.recovery_ocr_layout_mode if sample.recovery else (
        settings.ocr_layout_mode or loaded["layout_mode"])
    content = sample.image_path.read_bytes()
    if hashlib.sha256(content).hexdigest() != sample.digest:
        raise ValueError("Reviewed image changed after the OCR dataset was selected")
    with Image.open(BytesIO(content)) as source:
        crop = ImageOps.exif_transpose(source).crop(sample.box).convert("RGB")
    rgb = np.array(prepare_layout(crop, layout))
    h, w = rgb.shape[:2]
    width = max(loaded["min_resized_w"], min(round(loaded["height"] * w / h), loaded["wmax"]))
    tensor = preprocess_for_ocr(rgb, loaded["height"], loaded["wmax"],
                                loaded["min_resized_w"], loaded["pad_to_max_width"])
    return tensor, conv_out_width(width), sample.text


def _distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for index, a in enumerate(left, 1):
        row = [index]
        for column, b in enumerate(right, 1):
            row.append(min(row[-1] + 1, previous[column] + 1, previous[column - 1] + (a != b)))
        previous = row
    return previous[-1]


def _metrics(tests, predictions):
    texts = [truth for _, _, truth in tests]
    edits = sum(_distance(truth, predicted) for truth, predicted in zip(texts, predictions, strict=True))
    characters = sum(map(len, texts))
    return {"total": len(texts), "exact": sum(truth == predicted for truth, predicted in zip(texts, predictions, strict=True)),
            "edits": edits, "characters": characters, "cer": edits / characters}


@torch.no_grad()
def _read(model, tests):
    return [greedy_decode(model(tensor)[0, :steps])[0] for tensor, steps, _ in tests]


def fine_tune(settings, baseline, train, benchmark, fresh_labels, output):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    loaded = load_crnn_checkpoint(baseline, device="cpu")
    if loaded["alphabet"] != ALPHABET or loaded["num_class"] != len(ALPHABET) + 1:
        raise ValueError("Unsupported OCR alphabet")
    model = loaded["model"]
    inputs = [_prepare(sample, loaded, settings) for sample in train]
    tests = [_prepare(sample, loaded, settings) for sample in benchmark]
    inputs = [(tensor, steps, text) for tensor, steps, text in inputs
              if steps >= len(text) + sum(a == b for a, b in zip(text, text[1:]))]
    if len(inputs) < learning.MIN_TRAIN:
        raise ValueError("Insufficient train crops after CTC width checks")
    before = _read(model, tests)
    model.requires_grad_(False)
    model.Prediction.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.Prediction.parameters(), lr=LEARNING_RATE)
    ctc = torch.nn.CTCLoss(blank=0)
    shuffle = random.Random(SEED)
    losses = []
    for _ in range(EPOCHS):
        shuffle.shuffle(inputs)
        total = 0.0
        for tensor, steps, text in inputs:
            logits = model(tensor)[0, :steps].log_softmax(dim=-1).unsqueeze(1)
            labels = torch.tensor(encode(text), dtype=torch.long)
            loss = ctc(logits, labels, (steps,), (len(labels),))
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError("Non-finite OCR training loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.Prediction.parameters(), 5.0)
            optimizer.step()
            total += value
        losses.append(total / len(inputs))
    after = _read(model, tests)
    corrected = sum(new == truth and old != truth for (_, _, truth), old, new in zip(tests, before, after, strict=True))
    regressed = sum(new != truth and old == truth for (_, _, truth), old, new in zip(tests, before, after, strict=True))
    fresh_corrected = sum(truth in fresh_labels and new == truth and old != truth
                          for (_, _, truth), old, new in zip(tests, before, after, strict=True))
    report = learning.gate_report(_metrics(tests, before), _metrics(tests, after), corrected, regressed)
    report.update(training_count=len(inputs), fresh_corrected=fresh_corrected, fresh_total=len(fresh_labels),
                  config={"epochs": EPOCHS, "seed": SEED, "learning_rate": LEARNING_RATE, "device": "cpu"},
                  losses=losses, eligible=report["eligible"] and fresh_corrected > 0)
    payload = {key: loaded["ckpt"][key] for key in
               ("alphabet", "height", "wmax", "num_class", "input_channel", "layout_mode",
                "min_resized_w", "pad_to_max_width") if key in loaded["ckpt"]}
    payload["model_state_dict"] = model.state_dict()
    atomic_torch_save(payload, output)
    return report


def run_once():
    settings = get_settings()
    if not learning.enabled() or not settings.ocr_path.is_file():
        return
    scope = learning.configuration(settings)
    try:
        protected = learning.protected_identities(settings)
    except (OSError, ValueError, KeyError, TypeError):
        with learning.database() as db:
            db.execute("INSERT OR REPLACE INTO progress VALUES (?,?)", (scope, json.dumps({
                "message": "Waiting for the private baseline identity inventory for this checkpoint.",
            })))
        return
    history = {"train": {}, "benchmark": {}}
    with learning.database() as db:
        prior_runs = db.execute("SELECT samples FROM runs WHERE scope=?", (scope,))
        for prior_run in prior_runs:
            for split, items in json.loads(prior_run[0]).items():
                for item in items.values():
                    if isinstance(item, dict):
                        history[split][item["digest"]] = item
    train, benchmark = survey(protected, {split: list(items.values()) for split, items in history.items()})
    manifest = {"train": {item.text: _provenance(item) for item in train},
                "benchmark": {item.text: _provenance(item) for item in benchmark}}
    run_id = uuid4().hex
    with learning.database() as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE runs SET status='interrupted' WHERE status='training' AND started<?",
                   (time.time() - learning.WORKER_TIMEOUT,))
        previous = learning.previous_run(db, scope)
        previous_samples = json.loads(previous["samples"]) if previous else {"train": {}, "benchmark": {}}
        fresh_train = set(manifest["train"]) - set(previous_samples["train"])
        fresh_bench = set(manifest["benchmark"]) - set(previous_samples["benchmark"])
        enough = len(train) >= learning.MIN_TRAIN and len(benchmark) >= learning.MIN_BENCHMARK
        fresh = (not previous or previous["status"] == "interrupted"
                 or min(len(fresh_train), len(fresh_bench)) >= learning.MIN_NEW_AFTER_RUN)
        if previous and previous["status"] == "interrupted":
            earlier = db.execute("SELECT samples FROM runs WHERE scope=? AND status NOT IN ('training','interrupted') "
                                 "ORDER BY started DESC LIMIT 1", (scope,)).fetchone()
            older_bench = json.loads(earlier[0])["benchmark"] if earlier else {}
            fresh_bench = set(manifest["benchmark"]) - set(older_bench)
        message = "Waiting for additional verified training plates and held-out plates."
        if enough and not fresh:
            message = "Waiting for five new training identities and five new held-out identities since the last run."
        db.execute("INSERT OR REPLACE INTO progress VALUES (?,?)", (scope, json.dumps({
            "training": len(train), "benchmark": len(benchmark), "message": message,
        })))
        if db.execute("SELECT 1 FROM runs WHERE status='training' LIMIT 1").fetchone():
            return
        if not enough or not fresh or (previous and previous["status"] == "eligible"):
            return
        active = db.execute("SELECT run_id FROM active WHERE scope=?", (scope,)).fetchone()
        active_id = active[0] if active else None
        baseline = learning.checkpoint(active_id) if active_id else settings.ocr_path
        baseline_digest = learning.file_digest(baseline)
        db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)",
                   (run_id, scope, active_id, time.time(), "training", "{}", json.dumps(manifest), None))
    output = learning.checkpoint(run_id)
    try:
        report = fine_tune(settings, baseline, train, benchmark, fresh_bench, output)
        if learning.file_digest(baseline) != baseline_digest:
            raise RuntimeError("Baseline checkpoint changed during evaluation")
        report["baseline_digest"] = baseline_digest
        digest = learning.file_digest(output)
        decision = "eligible" if report["eligible"] else "failed_gate"
    except Exception:
        with learning.database() as db:
            db.execute("UPDATE runs SET status='error' WHERE id=? AND status='training'", (run_id,))
        raise
    with learning.database() as db:
        db.execute("UPDATE runs SET status=?,report=?,checkpoint_digest=? WHERE id=? AND status='training'",
                   (decision, json.dumps(report), digest, run_id))


if __name__ == "__main__":
    run_once()
