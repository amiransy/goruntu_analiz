"""Ağır modelleri (YOLO, yaş modeli vb.) tek seferde yükleyip paylaşan Singleton sınıf.

Modeller yüklenirken saniyeler sürer; her analizde yeniden yüklememek için bir kez
yüklenir ve sonra önbellekten verilir. (Tasarım kalıbı: Singleton)
"""
from typing import Any, Callable


class ModelRegistry:
    _instance: "ModelRegistry | None" = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._models = {}
        return cls._instance

    def get(self, key: str, loader: Callable[[], Any]) -> Any:
        """key ile kayıtlı model varsa onu, yoksa loader() ile yükleyip kaydederek döndürür."""
        if key not in self._models:
            self._models[key] = loader()
        return self._models[key]

    def clear(self) -> None:
        self._models.clear()
