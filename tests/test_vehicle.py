"""Vehicle evidence and gate integration without downloading model weights."""

from pathlib import Path

import torch

from app.api import routes
from app.api.config import Settings, resolve_path
from app.vehicle import Vehicle, VehicleAttributes, _assign_plates


def test_vehicle_association_requires_unique_containment():
    vehicles = [
        Vehicle(box=(0, 0, 120, 120), detection_class="car", det_conf=0.8, vehicle_type="SUV"),
        Vehicle(box=(90, 0, 210, 120), detection_class="car", det_conf=0.9, vehicle_type="Sedan"),
    ]
    _assign_plates(vehicles, [
        {"box": (20, 42, 40, 48)},
        {"box": (98, 42, 110, 48)},
        {"box": (150, 42, 175, 48)},
        {"box": (251, 42, 280, 48)},
    ])
    assert [vehicle.plate_indices for vehicle in vehicles] == [[0], [2]]


def test_close_attribute_scores_return_unknown():
    reader = VehicleAttributes.__new__(VehicleAttributes)
    reader.banks = {
        "make": (("BMW", "Toyota"), torch.tensor([[0.301, 0.0], [0.300, 0.0]])),
        "color": (("Black", "White"), torch.tensor([[0.31, 0.0], [0.26, 0.0]])),
    }
    feature = torch.tensor([1.0, 0.0])
    assert reader._label(feature, "make", minimum=0.24, margin=0.014) is None
    assert reader._label(feature, "color", minimum=0.22, margin=0.010) == "Black"


def test_gate_adds_vehicle_evidence_without_changing_legacy_prediction(monkeypatch):
    class StubPipeline:
        def run(self, path):
            return {"detections": [{"box": [20, 42, 40, 48]}], "ocr_results": []}

    class UnavailableDetector:
        def run(self, path, plates):
            raise RuntimeError("detector failed")

    def detect(path, plates, detector, attributes, device, **kwargs):
        from app.vehicle import vehicle_evidence
        assert detector == resolve_path("local/coco.pt")
        assert plates[0]["box"] == [20, 42, 40, 48]
        return vehicle_evidence(path, plates, detector, attributes, device)

    settings = Settings(vehicle_detector_model_path="local/coco.pt")
    monkeypatch.setattr(routes, "get_settings", lambda: settings)
    monkeypatch.setattr(routes, "_get_pipeline", StubPipeline)
    monkeypatch.setattr(routes, "_get_camera_pipeline", StubPipeline)
    monkeypatch.setattr("app.vehicle._load_analyzer", lambda *args: UnavailableDetector())
    monkeypatch.setattr(routes, "vehicle_evidence", detect)
    scene = Path("scene.jpg")

    gate = routes._run_image(scene, "scene.jpg", camera=True)
    assert gate["vehicle_status"] == "unavailable"
    assert gate["vehicles"] == []
    assert gate["detections"][0]["box"] == [20, 42, 40, 48]
    assert "vehicles" not in routes._run_image(scene, "scene.jpg")


def test_primary_vehicle_prefers_plate_then_largest_visible_vehicle():
    from app.vehicle import select_primary_vehicle

    vehicle = Vehicle(box=(0, 0, 100, 100), detection_class="car", det_conf=0.5, vehicle_type="SUV")
    background = Vehicle(box=(110, 0, 160, 40), detection_class="car",
                         det_conf=0.95, vehicle_type="Sedan")
    assert select_primary_vehicle([background, vehicle]) is vehicle
    background.plate_indices = [0]
    assert select_primary_vehicle([background, vehicle]) is background
    assert select_primary_vehicle([]) is None


def test_plate_without_a_vehicle_match_does_not_use_the_background():
    from types import SimpleNamespace
    from app.vehicle import VehicleAnalyzer

    boxes = SimpleNamespace(xyxy=torch.tensor([[0, 0, 90, 90]]),
                            cls=torch.tensor([2]), conf=torch.tensor([0.95]))
    detection = SimpleNamespace(boxes=boxes, orig_shape=(400, 400))
    analyzer = VehicleAnalyzer.__new__(VehicleAnalyzer)
    analyzer.detector = SimpleNamespace(predict=lambda *args, **kwargs: [detection])
    analyzer.attributes = None
    analyzer.device = "cpu"
    vehicles, status = analyzer.run(Path("unused.jpg"), [{"box": (190, 200, 220, 210)}])
    assert vehicles == []
    assert status == "unassociated"


def test_same_body_class_duplicates_link_but_keep_type_uncertain():
    from app.vehicle import collapse_vehicle_duplicates

    car = Vehicle(box=(100, 100, 300, 300), detection_class="car",
                  det_conf=.75, vehicle_type="Car")
    truck = Vehicle(box=(101, 102, 303, 301), detection_class="truck",
                    det_conf=.80, vehicle_type="Truck")
    others = collapse_vehicle_duplicates([car, truck])
    _assign_plates(others, [{"box": (220, 250, 255, 265)}])
    assert len(others) == 1
    assert others[0].plate_indices == [0]
    assert others[0].type_ambiguous is True
    assert others[0].vehicle_type == "Unknown"
    assert Vehicle.model_validate(others[0].model_dump()).vehicle_type == "Unknown"


def test_vehicle_retry_requires_no_covering_vehicle_and_recovers_unique_match():
    from app.vehicle import VehicleAnalyzer

    analyzer = VehicleAnalyzer.__new__(VehicleAnalyzer)
    analyzer.attributes = None
    calls = []
    first = Vehicle(box=(0, 0, 90, 90), detection_class="car",
                    det_conf=.8, vehicle_type="Car")
    plate = {"box": (190, 200, 220, 210)}
    match = Vehicle(box=(140, 120, 300, 280), detection_class="car",
                    det_conf=.2, vehicle_type="Car", detection_pass="recovery")

    def predict(path, *, recovery=False):
        calls.append(recovery)
        return [match] if recovery else [first]

    analyzer._predict = predict
    vehicles, status = analyzer.run(Path("unused.jpg"), [plate])
    assert calls == [False, True]
    assert status == "detection_only"
    assert vehicles[0].detection_pass == "recovery"
    assert vehicles[0].plate_indices == [0]
    # Different covering bodies keep the association unresolved.
    def ambiguous(path, *, recovery=False):
        assert not recovery
        return [match.model_copy(update={"plate_indices": []}), Vehicle(
            box=(175, 190, 400, 400), detection_class="truck",
            det_conf=.8, vehicle_type="Truck",
        )]

    analyzer._predict = ambiguous
    assert analyzer.run(Path("unused.jpg"), [plate]) == ([], "unassociated")


def test_supervised_color_requires_two_consistent_views():
    import numpy as np
    from app.vehicle_attributes import COLORS, _supported_color

    scores = np.zeros((2, len(COLORS)), dtype=np.float32)
    scores[:, COLORS.index("Black")] = [0.98, 0.96]
    assert _supported_color(scores) == "Black"
    scores[1, COLORS.index("White")] = 0.99
    assert _supported_color(scores) is None
