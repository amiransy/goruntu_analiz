"""Yüz bulma: OpenCV'nin YuNet modeli (TensorFlow gerektirmez)."""
import urllib.request
from pathlib import Path

import cv2
import numpy as np

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
DEFAULT_MODEL_PATH = Path("models") / "face_detection_yunet_2023mar.onnx"
MIN_MODEL_BYTES = 10_000    # çok küçükse indirilen şey model değil, hata sayfasıdır


def parse_detections(faces: np.ndarray | None) -> list[dict]:
    """YuNet çıktısını (N x 15: x,y,w,h, 10 landmark, skor) sade sözlük listesine çevirir."""
    if faces is None:
        return []
    return [
        {"box": (int(row[0]), int(row[1]), int(row[2]), int(row[3])), "score": float(row[-1])}
        for row in faces
    ]


class FaceDetector:
    """Görüntüde yüz kutularını bulur. Model dosyası yoksa ilk kullanımda indirir."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, score_threshold: float = 0.6):
        self.model_path = Path(model_path)
        self.score_threshold = score_threshold

    def detect(self, frame_bgr: np.ndarray) -> list[dict]:
        self._ensure_model()
        height, width = frame_bgr.shape[:2]
        detector = cv2.FaceDetectorYN.create(
            str(self.model_path), "", (width, height), self.score_threshold, 0.3, 5000)
        detector.setInputSize((width, height))
        _, faces = detector.detect(frame_bgr)
        return parse_detections(faces)

    def _ensure_model(self) -> None:
        if self.model_path.is_file() and self.model_path.stat().st_size >= MIN_MODEL_BYTES:
            return
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(YUNET_URL, self.model_path)
        if self.model_path.stat().st_size < MIN_MODEL_BYTES:
            self.model_path.unlink(missing_ok=True)
            raise RuntimeError("Yüz bulma modeli indirilemedi. İnternet bağlantını kontrol edip tekrar dene.")
