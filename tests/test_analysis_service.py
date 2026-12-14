"""Servis katmanı (Facade) için white box birim testleri."""
import pytest
from PIL import Image

from src.core.analyzer import Analyzer, AnalysisResult
from src.core.image_loader import ImageLoader
from src.services.analysis_service import AnalysisService


class _Ok(Analyzer):
    name = "ok"

    def analyze(self, image):
        return AnalysisResult("ok", "tamam", {"x": 1})


class _Broken(Analyzer):
    name = "broken"

    def analyze(self, image):
        raise RuntimeError("model yüklenemedi")


@pytest.fixture
def image(tmp_path):
    p = tmp_path / "x.png"
    Image.new("RGB", (30, 20)).save(p)
    return ImageLoader().load(p)


def test_all_results_collected(image):
    report = AnalysisService({"a": _Ok(), "b": _Ok()}).analyze_all(image)
    assert set(report.results) == {"a", "b"} and report.errors == {}


def test_one_failure_does_not_stop_others(image):
    report = AnalysisService({"a": _Broken(), "b": _Ok()}).analyze_all(image)
    assert "b" in report.results
    assert report.errors == {"a": "model yüklenemedi"}


def test_progress_callback_reports_every_step_and_completion(image):
    calls = []
    AnalysisService({"a": _Ok(), "b": _Ok()}).analyze_all(image, on_progress=lambda *args: calls.append(args))
    assert [c[0] for c in calls] == [0, 1, 2]
    assert calls[-1][2] == "Tamamlandı"
    assert all(c[1] == 2 for c in calls)
