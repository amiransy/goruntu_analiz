"""Analiz sonuçlarını görüntünün üzerine çizer (kişi kutuları, yüz kutuları, sahtecilik eşleşmeleri)."""
import cv2
import numpy as np

from src.services.analysis_service import AnalysisReport

GREEN, BLUE, YELLOW, RED = (60, 180, 60), (220, 140, 30), (0, 220, 255), (40, 40, 220)


def _label(canvas, text, origin, color):
    x, y = origin
    scale = max(0.5, canvas.shape[1] / 1600)
    thickness = max(1, round(scale * 2))
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = max(0, min(x, canvas.shape[1] - w - 8))          # etiket görüntü dışına taşmasın
    top = max(0, y - h - 8)
    cv2.rectangle(canvas, (x, top), (x + w + 8, top + h + 8), color, -1)
    cv2.putText(canvas, text, (x + 4, top + h + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness)


def annotate(report: AnalysisReport) -> np.ndarray:
    """Orijinal görüntünün üzerine sonuçları çizip BGR dizi döndürür (orijinal görüntü değişmez)."""
    canvas = np.array(report.image.pil_image)[:, :, ::-1].copy()
    thickness = max(2, canvas.shape[1] // 400)

    for key in ("forgery_sift", "forgery_orb"):
        result = report.results.get(key)
        if result and result.details["suspicious"]:
            for (x1, y1), (x2, y2) in result.details["pairs"]:
                cv2.line(canvas, (int(x1), int(y1)), (int(x2), int(y2)), YELLOW, 1)
                cv2.circle(canvas, (int(x1), int(y1)), 4, RED, 1)
                cv2.circle(canvas, (int(x2), int(y2)), 4, GREEN, 1)
            break                                           # tek yöntemin eşleşmelerini çizmek yeterli

    persons = report.results.get("persons")
    if persons:
        for number, person in enumerate(persons.details["boxes"], start=1):
            x1, y1, x2, y2 = person["box"]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), GREEN, thickness)
            _label(canvas, f"Kisi {number}", (x1, y1), GREEN)

    ages = report.results.get("ages")
    if ages:
        for face in ages.details["faces"]:
            x, y, w, h = face["box"]
            cv2.rectangle(canvas, (x, y), (x + w, y + h), BLUE, thickness)
            _label(canvas, face["age_range"], (x, y + h + 28), BLUE)
    return canvas
