"""US-3 için white box birim testleri (AIImageDetector). Gerçek modeller yerine sahte nesneler kullanılır."""
from PIL import Image

from src.analyzers.ai_detector import AIImageDetector
from src.core.image_loader import ImageLoader


class _FakeClassifier:
    def __init__(self, probability):
        self.probability, self.last_size = probability, None

    def predict_fake_probability(self, image):
        self.last_size = image.size
        return self.probability


class _FakeFaceDetector:
    def __init__(self, detections):
        self._detections = detections

    def detect(self, frame_bgr):
        return self._detections


def _image(tmp_path):
    p = tmp_path / "x.png"
    Image.new("RGB", (200, 100), "white").save(p)
    return ImageLoader().load(p)


def test_high_probability_is_flagged_as_ai(tmp_path):
    detector = AIImageDetector({"cnn": _FakeClassifier(0.9), "resnet18": _FakeClassifier(0.8)}, crop_face=False)
    result = detector.analyze(_image(tmp_path))
    assert result.details["ai_generated"] is True
    assert result.details["average_probability"] == 0.85


def test_low_probability_is_real(tmp_path):
    detector = AIImageDetector({"cnn": _FakeClassifier(0.1), "resnet18": _FakeClassifier(0.2)}, crop_face=False)
    result = detector.analyze(_image(tmp_path))
    assert result.details["ai_generated"] is False
    assert "Gerçek" in result.summary


def test_models_can_disagree(tmp_path):
    detector = AIImageDetector({"cnn": _FakeClassifier(0.9), "resnet18": _FakeClassifier(0.1)}, crop_face=False)
    models = detector.analyze(_image(tmp_path)).details["models"]
    assert models["cnn"]["verdict"] == "AI üretimi" and models["resnet18"]["verdict"] == "gerçek"


def test_largest_face_is_cropped(tmp_path):
    classifier = _FakeClassifier(0.5)
    faces = [{"box": (10, 10, 20, 20), "score": 0.9}, {"box": (100, 20, 40, 40), "score": 0.9}]
    detector = AIImageDetector({"cnn": classifier}, face_detector=_FakeFaceDetector(faces))
    result = detector.analyze(_image(tmp_path))
    assert result.details["face_cropped"] is True
    assert classifier.last_size == (80, 80)       # 40x40 yüz + her yönden %50 boşluk


def test_full_image_used_when_no_face(tmp_path):
    classifier = _FakeClassifier(0.5)
    detector = AIImageDetector({"cnn": classifier}, face_detector=_FakeFaceDetector([]))
    result = detector.analyze(_image(tmp_path))
    assert result.details["face_cropped"] is False
    assert classifier.last_size == (200, 100)
