"""Ana pencere (PySide6).

Tasarım kalıpları: arayüz iş mantığını bilmez, AnalysisService (Facade) üzerinden çalışır;
uzun işler ayrı iş parçacığında yürür ve Qt sinyalleri (Observer) ile arayüze haber verir.
"""
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow,
                               QMessageBox, QProgressBar, QPushButton, QScrollArea, QSplitter,
                               QVBoxLayout, QWidget)

from src.core.image_loader import ImageLoader, ImageLoadError, LoadedImage, SUPPORTED_EXTENSIONS
from src.services.analysis_service import AnalysisReport, AnalysisService
from src.services.annotator import annotate
from src.services.presenter import ERROR, INFO, OK, WARN, Card, build_cards

STATUS_COLORS = {OK: "#2e7d32", WARN: "#ef6c00", INFO: "#1565c0", ERROR: "#c62828"}
STATUS_TEXT = {OK: "Temiz", WARN: "Şüpheli", INFO: "Bilgi", ERROR: "Hata"}

STYLE = """
QMainWindow, QWidget#root { background: #f4f6f8; }
QStatusBar { background: #f4f6f8; color: #3e4c59; }
#root QLabel, #root QCheckBox { color: #1f2933; }
#root QScrollArea, #root QScrollArea > QWidget > QWidget { background: #f4f6f8; }
#root QLabel#preview { background: #1f2933; border-radius: 8px; color: #9aa5b1; font-size: 15px; }
#root QPushButton { background: #ffffff; color: #1f2933; border: 1px solid #c5ccd3; border-radius: 6px; padding: 8px 16px; font-size: 13px; }
#root QPushButton:hover { background: #eaf1fb; }
#root QPushButton:disabled { color: #9aa5b1; background: #eceff1; }
#root QPushButton#primary { background: #1565c0; color: white; border: none; font-weight: bold; }
#root QPushButton#primary:hover { background: #0d47a1; }
#root QPushButton#primary:disabled { background: #90a4ae; color: white; }
QFrame#card { background: white; border-radius: 8px; border: 1px solid #dde2e7; }
#root QLabel#cardTitle { font-size: 14px; font-weight: bold; color: #1f2933; }
#root QLabel#cardBody { font-size: 12px; color: #3e4c59; }
#root QProgressBar { border: none; background: #dde2e7; border-radius: 4px; height: 8px; }
#root QProgressBar::chunk { background: #1565c0; border-radius: 4px; }
"""


class AnalysisWorker(QObject):
    """Analizi arayüzü dondurmadan arka planda çalıştırır."""
    progress = Signal(int, int, str)
    finished = Signal(object)

    def __init__(self, service: AnalysisService, image: LoadedImage):
        super().__init__()
        self._service, self._image = service, image

    def run(self) -> None:
        report = self._service.analyze_all(
            self._image, on_progress=lambda done, total, label: self.progress.emit(done, total, label))
        self.finished.emit(report)


def bgr_to_pixmap(bgr: np.ndarray) -> QPixmap:
    height, width = bgr.shape[:2]
    image = QImage(bgr.data, width, height, 3 * width, QImage.Format.Format_BGR888).copy()
    return QPixmap.fromImage(image)


class ResultCard(QFrame):
    def __init__(self, card: Card):
        super().__init__()
        self.setObjectName("card")
        color = STATUS_COLORS[card.status]
        self.setStyleSheet(f"QFrame#card {{ border-left: 5px solid {color}; }}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        header = QHBoxLayout()
        title = QLabel(card.title)
        title.setObjectName("cardTitle")
        chip = QLabel(STATUS_TEXT[card.status])
        chip.setStyleSheet(f"background: {color}; color: white; border-radius: 9px; padding: 2px 10px; font-size: 11px;")
        header.addWidget(title, 1)
        header.addWidget(chip)
        layout.addLayout(header)
        body = QLabel("\n".join(card.lines))
        body.setObjectName("cardBody")
        body.setWordWrap(True)
        layout.addWidget(body)


class MainWindow(QMainWindow):
    def __init__(self, service: AnalysisService, loader: ImageLoader | None = None):
        super().__init__()
        self.service = service
        self.loader = loader or ImageLoader()
        self.image: LoadedImage | None = None
        self.report: AnalysisReport | None = None
        self._original_pixmap: QPixmap | None = None
        self._annotated_pixmap: QPixmap | None = None
        self._thread: QThread | None = None
        self._worker: AnalysisWorker | None = None

        self.setWindowTitle("Görüntü Analiz Sistemi")
        self.resize(1250, 780)
        self.setAcceptDrops(True)
        self.setStyleSheet(STYLE)
        self._build_ui()

    # --- arayüz kurulumu ---------------------------------------------------
    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(14, 14, 14, 10)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter, 1)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 8, 0)
        self.preview = QLabel("Bir görüntü seç veya buraya sürükle-bırak")
        self.preview.setObjectName("preview")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(420, 320)
        left_layout.addWidget(self.preview, 1)

        buttons = QHBoxLayout()
        self.load_button = QPushButton("Görüntü Yükle")
        self.analyze_button = QPushButton("Analiz Et")
        self.analyze_button.setObjectName("primary")
        self.analyze_button.setEnabled(False)
        self.overlay_check = QCheckBox("Sonuçları görüntü üzerinde göster")
        self.overlay_check.setChecked(True)
        self.overlay_check.setEnabled(False)
        buttons.addWidget(self.load_button)
        buttons.addWidget(self.analyze_button)
        buttons.addStretch(1)
        buttons.addWidget(self.overlay_check)
        left_layout.addLayout(buttons)
        splitter.addWidget(left)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setMinimumWidth(380)
        self.results_container = QWidget()
        self.results_layout = QVBoxLayout(self.results_container)
        self.results_layout.setContentsMargins(8, 0, 0, 0)
        self.results_layout.setSpacing(10)
        self.results_layout.addStretch(1)
        scroll.setWidget(self.results_container)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        outer.addWidget(self.progress_bar)
        self.statusBar().showMessage("Hazır")
        self._show_placeholder("Sonuçlar burada görünecek.")

        self.load_button.clicked.connect(self.open_file_dialog)
        self.analyze_button.clicked.connect(self.start_analysis)
        self.overlay_check.toggled.connect(self._refresh_preview)

    # --- görüntü yükleme ---------------------------------------------------
    def open_file_dialog(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_EXTENSIONS))
        path, _ = QFileDialog.getOpenFileName(self, "Görüntü seç", "", f"Görüntüler ({patterns});;Tüm dosyalar (*)")
        if path:
            self.load_image(path)

    def load_image(self, path: str | Path) -> bool:
        try:
            self.image = self.loader.load(path)
        except ImageLoadError as exc:
            QMessageBox.warning(self, "Görüntü yüklenemedi", str(exc))
            return False
        self.report = None
        rgb = np.array(self.image.pil_image)
        self._original_pixmap = bgr_to_pixmap(np.ascontiguousarray(rgb[:, :, ::-1]))
        self._annotated_pixmap = None
        self.overlay_check.setEnabled(False)
        self.analyze_button.setEnabled(True)
        self._show_placeholder("Görüntü yüklendi. Analiz için 'Analiz Et' düğmesine bas.")
        self._refresh_preview()
        self.statusBar().showMessage(f"Yüklendi: {self.image.path.name}")
        return True

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if urls:
            self.load_image(urls[0].toLocalFile())

    # --- analiz ------------------------------------------------------------
    def start_analysis(self) -> None:
        if self.image is None or self._thread is not None:
            return
        self._set_busy(True)
        self._thread = QThread()
        self._worker = AnalysisWorker(self.service, self.image)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.finished.connect(self._thread.quit)
        self._thread.finished.connect(self._on_thread_done)
        self._thread.start()

    def _on_progress(self, done: int, total: int, label: str) -> None:
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(done)
        self.statusBar().showMessage(label + ("..." if done < total else ""))

    def _on_finished(self, report: AnalysisReport) -> None:
        self.show_report(report)

    def _on_thread_done(self) -> None:
        self._thread = None
        self._worker = None
        self._set_busy(False)

    def show_report(self, report: AnalysisReport) -> None:
        """Rapordaki sonuçları kartlara döker ve görüntünün üzerine çizer."""
        self.report = report
        self._clear_results()
        for card in build_cards(report):
            self.results_layout.insertWidget(self.results_layout.count() - 1, ResultCard(card))
        self._annotated_pixmap = bgr_to_pixmap(annotate(report))
        self.overlay_check.setEnabled(True)
        self._refresh_preview()
        if report.errors:
            self.statusBar().showMessage(f"Tamamlandı ({len(report.errors)} modülde hata oluştu)")
        else:
            self.statusBar().showMessage("Analiz tamamlandı")

    # --- yardımcılar -------------------------------------------------------
    def _set_busy(self, busy: bool) -> None:
        self.load_button.setEnabled(not busy)
        self.analyze_button.setEnabled(not busy and self.image is not None)
        self.progress_bar.setVisible(busy)
        if busy:
            self.progress_bar.setValue(0)

    def _clear_results(self) -> None:
        while self.results_layout.count() > 1:
            item = self.results_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _show_placeholder(self, text: str) -> None:
        self._clear_results()
        label = QLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet("color: #7b8794; font-size: 13px; padding: 12px;")
        self.results_layout.insertWidget(0, label)

    def _refresh_preview(self) -> None:
        pixmap = self._annotated_pixmap if (self.overlay_check.isChecked() and self._annotated_pixmap) \
            else self._original_pixmap
        if pixmap is None:
            return
        self.preview.setPixmap(pixmap.scaled(self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                             Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_preview()

    def closeEvent(self, event) -> None:
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(15000)
        super().closeEvent(event)
