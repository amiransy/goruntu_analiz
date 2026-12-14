"""Tüm analiz modüllerinin uyduğu ortak arayüz ve sonuç tipi."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from src.core.image_loader import LoadedImage


@dataclass
class AnalysisResult:
    """Bir analizörün ürettiği sonuç. Arayüz bu yapıyı olduğu gibi gösterir."""
    analyzer_name: str
    summary: str
    details: dict[str, Any] = field(default_factory=dict)


class Analyzer(ABC):
    """Her analizör (metadata, sahtecilik, kişi sayısı...) bu sınıftan türetilir."""

    name: str = "analyzer"

    @abstractmethod
    def analyze(self, image: LoadedImage) -> AnalysisResult:
        """Yüklenmiş bir görüntüyü analiz edip sonuç döndürür."""
