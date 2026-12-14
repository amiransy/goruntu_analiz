"""Görüntü üzerine çizim için white box birim testleri."""
import numpy as np
from PIL import Image

from src.core.analyzer import AnalysisResult
from src.core.image_loader import ImageLoader
from src.services.analysis_service import AnalysisReport
from src.services.annotator import GREEN, annotate


def _report(tmp_path):
    p = tmp_path / "x.png"
    Image.new("RGB", (200, 120), "white").save(p)
    return AnalysisReport(image=ImageLoader().load(p))


def test_without_results_image_is_unchanged(tmp_path):
    report = _report(tmp_path)
    assert (annotate(report) == 255).all()


def test_person_and_face_boxes_are_drawn(tmp_path):
    report = _report(tmp_path)
    report.results["persons"] = AnalysisResult("p", "1", {"boxes": [{"box": (10, 10, 100, 100), "confidence": 0.9}]})
    report.results["ages"] = AnalysisResult("a", "1", {"faces": [{"age_range": "20-29", "box": (30, 30, 40, 40)}]})
    canvas = annotate(report)
    assert canvas.shape == (120, 200, 3) and not (canvas == 255).all()


def test_forgery_lines_drawn_only_when_suspicious(tmp_path):
    report = _report(tmp_path)
    pairs = [((10, 10), (150, 90))]
    report.results["forgery_sift"] = AnalysisResult("f", "", {"suspicious": False, "pairs": pairs})
    assert (annotate(report) == 255).all()
    report.results["forgery_sift"].details["suspicious"] = True
    assert not (annotate(report) == 255).all()


def test_original_image_is_not_modified(tmp_path):
    report = _report(tmp_path)
    report.results["persons"] = AnalysisResult("p", "1", {"boxes": [{"box": (10, 10, 100, 100), "confidence": 0.9}]})
    annotate(report)
    assert (np.array(report.image.pil_image) == 255).all()


def test_label_near_right_edge_stays_inside_image(tmp_path):
    report = _report(tmp_path)
    report.results["persons"] = AnalysisResult("p", "1", {"boxes": [{"box": (195, 40, 199, 100), "confidence": 0.5}]})
    canvas = annotate(report)
    assert canvas.shape == (120, 200, 3)
    green_columns = np.where(np.all(canvas == np.array(GREEN), axis=2).any(axis=0))[0]
    # etiket kutunun sağına taşmak yerine sola kaydırılıp görüntü içine çizilmeli (kutu çizgisi tek başına ~5 piksel)
    assert green_columns.max() <= 199 and green_columns.min() < 190
