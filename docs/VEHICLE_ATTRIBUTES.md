# Vehicle evidence

The gate profile selects at most one vehicle and returns its broad type.
With a plate detection it requires a unique vehicle covering at least 85%
of the first plate box. Almost coincident same-body predictions are grouped
first at IoU 0.90, even when car, truck and bus labels disagree. Motorcycles
are grouped only with other motorcycles. If the labels disagree, the result
has `type_ambiguous: true` and `vehicle_type: "Unknown"`. The strongest
original class remains available as detector evidence.

If the first pass finds no vehicle covering the plate, the detector tries a
single pass at image size 1280 and threshold 0.15. This pass uses the same
association rule. It is reported as `detection_pass: "recovery"`. Distinct
vehicles that already compete for the plate keep the association unresolved.
Without a plate detection, the largest visible detection is still selected.
The operator views explain type uncertainty and recovery. Color and make
are excluded from the serialized vehicle response.

## December 2 replay

Of 98 recorded unassociated results, 12 were sampled for diagnostic replay.
The new association linked all 12, compared with zero using the original
matching rule. Eleven returned an uncertain class. In the separate 24-view
development control sample, 19 of 22 plate-positive scenes linked before the
change and 22 of 22 linked after it, with three uncertain classes. These
counts describe association coverage. They do not establish vehicle type
accuracy or performance on other cameras.

For OCR, a fixed 42% unfold cut recovered the missed digit on one selected
small two-row motorcycle plate. Three older short-crop controls retained
their correct text. Wider cuts produced incorrect text at higher confidence
in that same example. The row-cut experiment needs a larger independent
motorcycle cohort and is not enabled in inference.

## Models

The vehicle detector accepts a compatible trusted COCO checkpoint, such as
YOLO11s. The optional OpenAI CLIP branch compares multiple views of the crop
against color and make labels. The optional supervised PaddleClas branch
adds paint evidence. It uses RGB 256×192 inputs and documented PULC
normalization from the [PaddleClas vehicle attribute guide](https://paddleclas-doc.readthedocs.io/zh/latest/PULC/PULC_vehicle_attribute_en.html).

Install the base requirements first. For color and make estimates install
the optional runtime and supply local model weights.

```powershell
python -m pip install "setuptools==78.1.0" wheel
python -m pip install --no-build-isolation -r requirements-vehicle.txt
```

```dotenv
VEHICLE_DETECTOR_PATH=models/local/yolo11s.pt
VEHICLE_ATTRIBUTE_PATH=models/local/ViT-B-32.pt
VEHICLE_STRUCTURED_ATTRIBUTE_PATH=models/local/vehicle_attribute.onnx
```

Checkpoint SHA-256 values for the tested stack:

| Checkpoint | SHA-256 |
| --- | --- |
| YOLO11s COCO | `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5` |
| OpenAI CLIP ViT-B/32 | `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af` |
| PaddleClas ONNX, opset 14 | `47770502245fe0971e9e0d77fddd5fb952c288ff26133fd5f199f11a001d25b8` |

Paths resolve relative to the project root. Restart after changing model paths.

## API and exports

`vehicle_status` is `ready`, `detection_only`, `unavailable`, `disabled`,
or `unassociated` for a plate with no unique vehicle match. Each entry
includes the box, detector class and score, `vehicle_type` (Car, Motorcycle,
Bus, Truck or Unknown), `type_ambiguous`, `detection_pass`, and zero-based
`plate_indices`. New exports do not assert a vehicle type when it is uncertain.

The prior matched development replay improved vehicle-to-plate links from
3/6 to 6/6, correct color from 2/4 to 4/4 and correct make from 2/5 to 4/5.
These reused views, with several appearances of one make, do not measure
independent field accuracy or performance on night scenes.
