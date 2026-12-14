"""Servis katmanı (Facade): arayüzün tek bir çağrıyla tüm analizleri çalıştırmasını sağlar."""
from dataclasses import dataclass, field
from typing import Callable

from src.core.analyzer import Analyzer, AnalysisResult
from src.core.image_loader import LoadedImage

STEP_LABELS = {
    "metadata": "Metadata inceleniyor",
    "forgery_sift": "Sahtecilik taranıyor (SIFT)",
    "forgery_orb": "Sahtecilik taranıyor (ORB)",
    "ai": "AI üretimi tespit ediliyor",
    "persons": "Kişiler sayılıyor",
    "ages": "Yaşlar tahmin ediliyor",
}


@dataclass
class AnalysisReport:
    image: LoadedImage
    results: dict[str, AnalysisResult] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


def default_analyzers() -> dict[str, Analyzer]:
    """Projedeki tüm analizörler (modeller ilk kullanımda yüklenir, burada yalnızca nesneler oluşur)."""
    from src.analyzers.age_estimator import AgeEstimator
    from src.analyzers.ai_detector import AIImageDetector
    from src.analyzers.forgery_analyzer import ForgeryAnalyzer
    from src.analyzers.metadata_analyzer import MetadataAnalyzer
    from src.analyzers.person_counter import PersonCounter
    return {
        "metadata": MetadataAnalyzer(),
        "forgery_sift": ForgeryAnalyzer("sift"),
        "forgery_orb": ForgeryAnalyzer("orb"),
        "ai": AIImageDetector(),
        "persons": PersonCounter(),
        "ages": AgeEstimator(),
    }


class AnalysisService:
    def __init__(self, analyzers: dict[str, Analyzer] | None = None):
        self.analyzers = analyzers if analyzers is not None else default_analyzers()

    def analyze_all(self, image: LoadedImage,
                    on_progress: Callable[[int, int, str], None] | None = None) -> AnalysisReport:
        """Her analizörü sırayla çalıştırır. Birinin hatası diğerlerini durdurmaz, report.errors'a yazılır."""
        report = AnalysisReport(image=image)
        total = len(self.analyzers)
        for index, (key, analyzer) in enumerate(self.analyzers.items()):
            if on_progress:
                on_progress(index, total, STEP_LABELS.get(key, key))
            try:
                report.results[key] = analyzer.analyze(image)
            except Exception as exc:        # bir modül çökse bile arayüz diğer sonuçları göstermeli
                report.errors[key] = str(exc) or exc.__class__.__name__
        if on_progress:
            on_progress(total, total, "Tamamlandı")
        return report
