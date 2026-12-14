"""Arayüz için duman testleri (ekransız / offscreen çalışır; PySide6 yoksa atlanır)."""
import os

import pytest
from PIL import Image

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from src.core.analyzer import Analyzer, AnalysisResult  # noqa: E402
from src.services.analysis_service import AnalysisService  # noqa: E402
from src.ui.main_window import MainWindow, ResultCard  # noqa: E402


class _Persons(Analyzer):
    name = "persons"

    def analyze(self, image):
        return AnalysisResult("p", "1 kişi", {"person_count": 1, "boxes": [{"box": (5, 5, 50, 50), "confidence": 0.9}]})


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp):
    win = MainWindow(AnalysisService({"persons": _Persons()}))
    yield win
    win.close()


@pytest.fixture
def image_path(tmp_path):
    p = tmp_path / "x.png"
    Image.new("RGB", (120, 80), "white").save(p)
    return p


def _cards(window):
    layout = window.results_layout
    return [layout.itemAt(i).widget() for i in range(layout.count()) if isinstance(layout.itemAt(i).widget(), ResultCard)]


def test_starts_with_analyze_disabled(window):
    assert not window.analyze_button.isEnabled()


def test_loading_image_enables_analysis(window, image_path):
    assert window.load_image(image_path) is True
    assert window.analyze_button.isEnabled()


def test_invalid_file_shows_warning_and_keeps_state(window, tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: shown.append(args[2]))
    bad = tmp_path / "bozuk.jpg"
    bad.write_bytes(b"not an image")
    assert window.load_image(bad) is False
    assert shown and not window.analyze_button.isEnabled()


def test_show_report_builds_cards_and_overlay(window, image_path):
    window.load_image(image_path)
    window.show_report(window.service.analyze_all(window.image))
    assert len(_cards(window)) == 2            # "Dosya" + "Kişi Sayısı"
    assert window.overlay_check.isEnabled()
