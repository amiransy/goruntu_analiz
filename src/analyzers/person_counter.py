"""US-5: Görüntüdeki kişi sayısının YOLOv8 ile tespiti."""
import numpy as np

from src.core.analyzer import Analyzer, AnalysisResult
from src.core.image_loader import LoadedImage
from src.core.model_registry import ModelRegistry

PERSON_CLASS_ID = 0   # COCO veri setinde 'person' sınıfı


def _load_yolo(weights: str):
    from ultralytics import YOLO      # ağır paket: sadece gerçekten gerektiğinde içe aktarılır
    return YOLO(weights)


class PersonCounter(Analyzer):
    name = "Kişi Sayısı (YOLOv8)"

    def __init__(self, weights: str = "yolov8n.pt", confidence: float = 0.4, model=None):
        """model: test için sahte model enjekte etmeye yarar; verilmezse YOLO yüklenir."""
        self.weights = weights
        self.confidence = confidence
        self._model = model

    def analyze(self, image: LoadedImage) -> AnalysisResult:
        boxes = self.detect_people(image)
        count = len(boxes)
        summary = "Görüntüde kişi bulunamadı." if count == 0 else f"Görüntüde {count} kişi tespit edildi."
        return AnalysisResult(
            analyzer_name=self.name,
            summary=summary,
            details={"person_count": count, "boxes": boxes},
        )

    def detect_people(self, image: LoadedImage) -> list[dict]:
        """Her kişi için {'box': (x1,y1,x2,y2), 'confidence': güven} sözlüğü döndürür."""
        model = self._model or ModelRegistry().get(
            f"yolo:{self.weights}", lambda: _load_yolo(self.weights))
        frame = np.array(image.pil_image)[:, :, ::-1]          # RGB -> BGR
        result = model(frame, verbose=False)[0]
        classes = result.boxes.cls.tolist()
        confidences = result.boxes.conf.tolist()
        coords = result.boxes.xyxy.tolist()
        people = []
        for cls, conf, box in zip(classes, confidences, coords):
            if int(cls) == PERSON_CLASS_ID and conf >= self.confidence:
                people.append({"box": tuple(round(v) for v in box), "confidence": round(conf, 3)})
        return people
