"""US-6 için white box birim testleri (AgeEstimator, FaceDetector yardımcıları).

Gerçek yüz dedektörü ve ViT modeli yerine sahte nesneler kullanılır: testler hızlı ve internetsiz çalışır.
"""
import numpy as np
from PIL import Image

from src.analyzers.age_estimator import AgeEstimator, crop_with_margin
from src.analyzers.face_detector import parse_detections
from src.core.image_loader import ImageLoader


class _FakeDetector:
    def __init__(self, detections):
        self._detections = detections

    def detect(self, frame_bgr):
        return self._detections


class _FakeClassifier:
    def __init__(self, labels):
        self._labels = labels
        self.received = 0

    def predict(self, faces):
        self.received = len(faces)
        return [(label, 0.9) for label in self._labels[:len(faces)]]


def _image(tmp_path):
    p = tmp_path / "x.png"
    Image.new("RGB", (200, 100), "white").save(p)
    return ImageLoader().load(p)


def _det(x, score=0.95):
    return {"box": (x, 10, 40, 50), "score": score}


def test_age_range_returned_for_each_face(tmp_path):
    estimator = AgeEstimator(_FakeDetector([_det(10), _det(120)]), _FakeClassifier(["20-29", "30-39"]))
    result = estimator.analyze(_image(tmp_path))
    assert result.details["face_count"] == 2
    assert [f["age_range"] for f in result.details["faces"]] == ["20-29", "30-39"]


def test_low_score_face_is_ignored(tmp_path):
    classifier = _FakeClassifier(["20-29"])
    estimator = AgeEstimator(_FakeDetector([_det(10, 0.95), _det(120, 0.3)]), classifier, min_face_score=0.6)
    result = estimator.analyze(_image(tmp_path))
    assert result.details["face_count"] == 1
    assert classifier.received == 1


def test_no_face_gives_clear_message(tmp_path):
    result = AgeEstimator(_FakeDetector([]), _FakeClassifier([])).analyze(_image(tmp_path))
    assert result.details["face_count"] == 0
    assert "bulunamadı" in result.summary


def test_faces_are_sorted_left_to_right(tmp_path):
    estimator = AgeEstimator(_FakeDetector([_det(120), _det(10)]), _FakeClassifier(["20-29", "40-49"]))
    faces = estimator.estimate_ages(_image(tmp_path))
    assert [f["box"][0] for f in faces] == [10, 120]


def test_crop_with_margin_stays_inside_image():
    img = Image.new("RGB", (100, 100))
    crop = crop_with_margin(img, (0, 0, 50, 50), margin=0.5)     # sol üst köşede, taşma olmamalı
    assert crop.size == (75, 75)


def test_parse_detections_handles_none_and_rows():
    assert parse_detections(None) == []
    row = np.array([[10, 20, 30, 40] + [0] * 10 + [0.88]], dtype=np.float32)
    parsed = parse_detections(row)
    assert parsed[0]["box"] == (10, 20, 30, 40)
    assert abs(parsed[0]["score"] - 0.88) < 1e-6
