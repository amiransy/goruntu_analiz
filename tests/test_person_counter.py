"""US-5 için white box birim testleri (PersonCounter).

Gerçek YOLO modeli yerine sahte (fake) model kullanılır: testler hızlı ve internetsiz çalışır.
"""
import numpy as np
from PIL import Image

from src.analyzers.person_counter import PersonCounter
from src.core.image_loader import ImageLoader
from src.core.model_registry import ModelRegistry


class _FakeBoxes:
    def __init__(self, cls, conf, xyxy):
        self.cls, self.conf, self.xyxy = np.array(cls), np.array(conf), np.array(xyxy)


class _FakeResult:
    def __init__(self, cls, conf, xyxy):
        self.boxes = _FakeBoxes(cls, conf, xyxy)


class _FakeModel:
    def __init__(self, cls, conf, xyxy):
        self._result = _FakeResult(cls, conf, xyxy)
        self.calls = 0

    def __call__(self, frame, verbose=False):
        self.calls += 1
        return [self._result]


def _image(tmp_path):
    p = tmp_path / "x.png"
    Image.new("RGB", (100, 80), "white").save(p)
    return ImageLoader().load(p)


def test_counts_only_person_class(tmp_path):
    # 2 kişi (sınıf 0) + 1 araba (sınıf 2)
    model = _FakeModel([0, 0, 2], [0.9, 0.8, 0.95], [[0, 0, 10, 20], [30, 5, 60, 70], [1, 1, 5, 5]])
    result = PersonCounter(model=model).analyze(_image(tmp_path))
    assert result.details["person_count"] == 2


def test_low_confidence_detection_ignored(tmp_path):
    model = _FakeModel([0, 0], [0.9, 0.2], [[0, 0, 10, 20], [30, 5, 60, 70]])
    result = PersonCounter(confidence=0.4, model=model).analyze(_image(tmp_path))
    assert result.details["person_count"] == 1


def test_no_detections_returns_zero(tmp_path):
    model = _FakeModel([], [], np.zeros((0, 4)))
    result = PersonCounter(model=model).analyze(_image(tmp_path))
    assert result.details["person_count"] == 0
    assert "bulunamadı" in result.summary


def test_box_coordinates_are_rounded(tmp_path):
    model = _FakeModel([0], [0.9], [[1.4, 2.6, 10.2, 20.9]])
    boxes = PersonCounter(model=model).detect_people(_image(tmp_path))
    assert boxes[0]["box"] == (1, 3, 10, 21)


def test_model_registry_is_singleton_and_caches():
    registry = ModelRegistry()
    registry.clear()
    created = []
    a = registry.get("m", lambda: created.append(1) or object())
    b = ModelRegistry().get("m", lambda: created.append(1) or object())
    assert a is b and len(created) == 1
    registry.clear()
