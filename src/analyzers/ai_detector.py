"""US-3: İki farklı eğitilmiş model (CNN + ResNet18) ile görüntünün AI üretimi olup olmadığını tahmin eder."""
from pathlib import Path

import numpy as np
from PIL import Image

from src.analyzers.age_estimator import crop_with_margin
from src.analyzers.face_detector import FaceDetector
from src.core.analyzer import Analyzer, AnalysisResult
from src.core.image_loader import LoadedImage
from src.core.model_registry import ModelRegistry

MODEL_LABELS = {"cnn": "CNN (sıfırdan eğitilmiş)", "resnet18": "ResNet18 (transfer learning)"}


class TorchFakeClassifier:
    """Eğitilmiş bir checkpoint'i yükleyip bir görüntünün 'sahte' olma olasılığını döndürür."""

    def __init__(self, model_name: str, checkpoint_dir: str | Path = "models"):
        self.model_name = model_name
        self.checkpoint_path = Path(checkpoint_dir) / f"{model_name}.pt"

    def predict_fake_probability(self, image: Image.Image) -> float:
        import torch
        model, transform, fake_index = ModelRegistry().get(f"fake:{self.model_name}", self._load)
        tensor = transform(image.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            probabilities = model(tensor).softmax(dim=1)[0]
        return float(probabilities[fake_index])

    def _load(self):
        import torch
        from src.training.models import build_model, eval_transform
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Eğitilmiş model bulunamadı: {self.checkpoint_path}. Önce 'python train_models.py' çalıştır.")
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        model = build_model(self.model_name, pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        return model, eval_transform(), checkpoint["classes"].index("fake")


class AIImageDetector(Analyzer):
    name = "AI Üretimi Tespiti (CNN + ResNet18)"

    def __init__(self, classifiers: dict | None = None, face_detector=None,
                 crop_face: bool = True, threshold: float = 0.5):
        """classifiers: {ad: nesne(predict_fake_probability)}. Testlerde sahte nesne enjekte edilebilir."""
        self.classifiers = classifiers or {n: TorchFakeClassifier(n) for n in MODEL_LABELS}
        self.crop_face = crop_face
        self.face_detector = (face_detector or FaceDetector()) if crop_face else None
        self.threshold = threshold

    def analyze(self, image: LoadedImage) -> AnalysisResult:
        subject, face_used = self._prepare(image)
        per_model = {}
        for key, classifier in self.classifiers.items():
            probability = classifier.predict_fake_probability(subject)
            per_model[key] = {
                "label": MODEL_LABELS.get(key, key),
                "fake_probability": round(probability, 3),
                "verdict": "AI üretimi" if probability >= self.threshold else "gerçek",
            }
        average = sum(m["fake_probability"] for m in per_model.values()) / len(per_model)
        is_fake = average >= self.threshold
        summary = (f"AI üretimi şüphesi yüksek (ortalama olasılık %{average * 100:.0f})." if is_fake
                   else f"Gerçek görüntü olarak değerlendirildi (AI olasılığı %{average * 100:.0f}).")
        return AnalysisResult(
            analyzer_name=self.name,
            summary=summary,
            details={"ai_generated": is_fake, "average_probability": round(average, 3),
                     "models": per_model, "face_cropped": face_used},
        )

    def _prepare(self, image: LoadedImage) -> tuple[Image.Image, bool]:
        """Modeller yüz kırpıntılarıyla eğitildi: görüntüde yüz varsa en büyüğü kırpılır, yoksa tamamı kullanılır."""
        if not self.crop_face:
            return image.pil_image, False
        frame_bgr = np.array(image.pil_image)[:, :, ::-1]
        faces = self.face_detector.detect(frame_bgr)
        if not faces:
            return image.pil_image, False
        largest = max(faces, key=lambda f: f["box"][2] * f["box"][3])
        return crop_with_margin(image.pil_image, largest["box"], margin=0.5), True
