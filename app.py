"""Uygulamayı başlatır: python app.py"""
import sys

from PySide6.QtWidgets import QApplication

from src.services.analysis_service import AnalysisService
from src.ui.main_window import MainWindow


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow(AnalysisService())
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
