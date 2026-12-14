"""US-6: Görüntüdeki kişilerin yaş aralıklarının tahmini.

Akış: yüz bulma (YuNet) -> her yüzü kırp -> ViT yaş sınıflandırıcısı (PyTorch).
TensorFlow kullanılmaz.
"""
import numpy as np
from PIL import Image

from src.analyzers.face_detector import FaceDetector
from src.core.analyzer import Analyzer, AnalysisResult
from src.core.image_loader import LoadedImage
from src.core.model_registry import ModelRegistry

MODEL_NAME = "nateraw/vit-age-classifier"
DEFAULT_LABELS = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]


class ViTAgeClassifier:
    """Yüz kırpıntılarını yaş aralığına sınıflandırır. Model ilk kullanımda indirilir ve önbelleğe alınır."""

    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name

    def predict(self, faces: list[Image.Image]) -> list[tuple[str, float]]:
        if not faces:
            return []
        import torch
        model, processor, labels = ModelRegistry().get(f"vit:{self.model_name}", self._load)
        inputs = processor(images=faces, return_tensors="pt")
        with torch.no_grad():
            probabilities = model(**inputs).logits.softmax(dim=1)
        results = []
        for row in probabilities:
            index = int(row.argmax())
            results.append((labels[index], float(row[index])))
        return results

    def _load(self):
        from transformers import AutoImageProcessor, ViTForImageClassification
        model = ViTForImageClassification.from_pretrained(self.model_name).eval()
        processor = AutoImageProcessor.from_pretrained(self.model_name)
        configured = [model.config.id2label[i] for i in range(len(model.config.id2label))]
        labels = DEFAULT_LABELS if any(str(x).startswith("LABEL_") for x in configured) else configured
        return model, processor, labels


def crop_with_margin(image: Image.Image, box: tuple[int, int, int, int], margin: float = 0.25) -> Image.Image:
    """Yüz kutusunu her yönden %margin büyütüp görüntü sınırları içinde kırpar."""
    x, y, w, h = box
    dx, dy = int(w * margin), int(h * margin)
    left, top = max(0, x - dx), max(0, y - dy)
    right, bottom = min(image.width, x + w + dx), min(image.height, y + h + dy)
    return image.crop((left, top, right, bottom))


class AgeEstimator(Analyzer):
    name = "Yaş Tahmini (ViT)"

    def __init__(self, face_detector=None, classifier=None, min_face_score: float = 0.6):
        """face_detector / classifier: testlerde sahte nesne enjekte etmeye yarar."""
        self.face_detector = face_detector or FaceDetector(score_threshold=min_face_score)
        self.classifier = classifier or ViTAgeClassifier()
        self.min_face_score = min_face_score

    def analyze(self, image: LoadedImage) -> AnalysisResult:
        faces = self.estimate_ages(image)
        if not faces:
            summary = "Görüntüde yaşı tahmin edilebilecek net bir yüz bulunamadı."
        else:
            ranges = ", ".join(f["age_range"] for f in faces)
            summary = f"{len(faces)} yüz için yaş aralığı tahmin edildi: {ranges}"
        return AnalysisResult(
            analyzer_name=self.name,
            summary=summary,
            details={"face_count": len(faces), "faces": faces},
        )

    def estimate_ages(self, image: LoadedImage) -> list[dict]:
        """Her yüz için {'age_range','confidence','box':(x,y,w,h),'face_score'} (soldan sağa sıralı)."""
        frame_bgr = np.array(image.pil_image)[:, :, ::-1]
        detections = [d for d in self.face_detector.detect(frame_bgr) if d["score"] >= self.min_face_score]
        detections.sort(key=lambda d: d["box"][0])
        crops = [crop_with_margin(image.pil_image, d["box"]) for d in detections]
        predictions = self.classifier.predict(crops)
        return [
            {"age_range": label, "confidence": round(prob, 3), "box": d["box"], "face_score": round(d["score"], 3)}
            for d, (label, prob) in zip(detections, predictions)
        ]
