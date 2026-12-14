"""US-2 için white box birim testleri (ForgeryAnalyzer)."""
import cv2
import numpy as np
import pytest
from PIL import Image

from src.analyzers.forgery_analyzer import ForgeryAnalyzer
from src.core.image_loader import ImageLoader


def _textured(seed: int, size: int = 400) -> np.ndarray:
    """Rastgele şekil ve gürültüden oluşan, anahtar nokta açısından zengin test görüntüsü."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.uint8)
    for _ in range(120):
        color = tuple(int(v) for v in rng.integers(0, 255, 3))
        x, y = (int(v) for v in rng.integers(0, size, 2))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), int(rng.integers(5, 30)), color, -1)
        else:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(10, 50)), y + int(rng.integers(10, 50))), color, -1)
    return cv2.add(img, rng.integers(0, 40, img.shape, dtype=np.uint8))


def _save(tmp_path, name, bgr):
    path = tmp_path / name
    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(path)
    return ImageLoader().load(path)


def _forged(seed: int) -> np.ndarray:
    img = _textured(seed)
    img[20:120, 20:120] = img[250:350, 250:350]      # bir bölgeyi kopyala-yapıştır
    return img


@pytest.mark.parametrize("method", ["sift", "orb"])
def test_copy_move_forgery_detected(tmp_path, method):
    image = _save(tmp_path, "fake.png", _forged(1))
    result = ForgeryAnalyzer(method).analyze(image)
    assert result.details["suspicious"] is True
    assert result.details["consistent_matches"] >= 8


@pytest.mark.parametrize("method", ["sift", "orb"])
def test_untouched_image_not_flagged(tmp_path, method):
    image = _save(tmp_path, "clean.png", _textured(1))
    result = ForgeryAnalyzer(method).analyze(image)
    assert result.details["suspicious"] is False


def test_blank_image_has_no_keypoints(tmp_path):
    image = _save(tmp_path, "blank.png", np.zeros((100, 100, 3), np.uint8))
    result = ForgeryAnalyzer("sift").analyze(image)
    assert result.details["suspicious"] is False
    assert result.details["keypoints"] == 0


def test_invalid_method_raises():
    with pytest.raises(ValueError, match="Desteklenmeyen"):
        ForgeryAnalyzer("surf")


def test_draw_matches_keeps_image_shape(tmp_path):
    image = _save(tmp_path, "fake.png", _forged(1))
    analyzer = ForgeryAnalyzer("sift")
    result = analyzer.analyze(image)
    canvas = analyzer.draw_matches(image, result)
    assert canvas.shape == (image.height, image.width, 3)
