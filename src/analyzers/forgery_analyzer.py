"""US-2: SIFT / ORB anahtar nokta eşleştirme ile kopyala-yapıştır (copy-move) sahteciliği tespiti.

Mantık: Görüntü kendi içindeki anahtar noktalarla eşleştirilir. Aynı bölge görüntünün
başka bir yerine kopyalandıysa, birbirine çok benzeyen ama uzak konumlu nokta çiftleri oluşur.
Bu çiftler tutarlı bir geometrik dönüşüme (RANSAC) uyuyorsa sahtecilik şüphesi raporlanır.
"""
import cv2
import numpy as np

from src.core.analyzer import Analyzer, AnalysisResult
from src.core.image_loader import LoadedImage

SUPPORTED_METHODS = ("sift", "orb")


class ForgeryAnalyzer(Analyzer):
    name = "Sahtecilik Tespiti (Anahtar Nokta)"

    def __init__(self, method: str = "sift", ratio: float = 0.6,
                 min_distance: float = 30.0, min_inliers: int = 8):
        method = method.lower()
        if method not in SUPPORTED_METHODS:
            raise ValueError(f"Desteklenmeyen yöntem: {method}. Seçenekler: {SUPPORTED_METHODS}")
        self.method = method
        self.ratio = ratio                # Lowe oran testi eşiği
        self.min_distance = min_distance  # kopya-orijinal arası en az piksel mesafesi
        self.min_inliers = min_inliers    # şüphe için gereken tutarlı eşleşme sayısı

    def analyze(self, image: LoadedImage) -> AnalysisResult:
        gray = cv2.cvtColor(np.array(image.pil_image), cv2.COLOR_RGB2GRAY)
        pairs, total_keypoints = self._find_self_matches(gray)
        inlier_pairs = self._geometric_filter(pairs)
        suspicious = len(inlier_pairs) >= self.min_inliers
        summary = (
            f"Kopyala-yapıştır şüphesi var ({len(inlier_pairs)} tutarlı eşleşme)."
            if suspicious else "Belirgin bir kopyala-yapıştır izi bulunamadı."
        )
        return AnalysisResult(
            analyzer_name=self.name,
            summary=summary,
            details={
                "method": self.method,
                "suspicious": suspicious,
                "keypoints": total_keypoints,
                "raw_matches": len(pairs),
                "consistent_matches": len(inlier_pairs),
                "pairs": inlier_pairs,   # [((x1,y1),(x2,y2)), ...] arayüzde çizim için
            },
        )

    def draw_matches(self, image: LoadedImage, result: AnalysisResult) -> np.ndarray:
        """Eşleşen bölgeleri çizgiyle birleştirilmiş BGR görüntü olarak döndürür (arayüz için)."""
        canvas = cv2.cvtColor(np.array(image.pil_image), cv2.COLOR_RGB2BGR)
        for (x1, y1), (x2, y2) in result.details["pairs"]:
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.line(canvas, p1, p2, (0, 255, 255), 1)
            cv2.circle(canvas, p1, 4, (0, 0, 255), 1)
            cv2.circle(canvas, p2, 4, (0, 255, 0), 1)
        return canvas

    # --- yardımcılar -------------------------------------------------------
    def _create_detector(self):
        if self.method == "sift":
            return cv2.SIFT_create(), cv2.NORM_L2
        return cv2.ORB_create(nfeatures=3000), cv2.NORM_HAMMING

    def _find_self_matches(self, gray: np.ndarray):
        detector, norm = self._create_detector()
        keypoints, descriptors = detector.detectAndCompute(gray, None)
        if descriptors is None or len(keypoints) < 4:
            return [], len(keypoints)
        matcher = cv2.BFMatcher(norm)
        knn = matcher.knnMatch(descriptors, descriptors, k=3)   # 1. eşleşme noktanın kendisidir
        pairs = []
        for m in knn:
            if len(m) < 3:
                continue
            _, best, second = m                                  # kendisini atla
            if best.distance < self.ratio * second.distance:
                p1 = keypoints[best.queryIdx].pt
                p2 = keypoints[best.trainIdx].pt
                if np.hypot(p1[0] - p2[0], p1[1] - p2[1]) >= self.min_distance:
                    pairs.append((p1, p2))
        return pairs, len(keypoints)

    def _geometric_filter(self, pairs):
        """RANSAC ile tek bir kopyalama dönüşümüne uyan eşleşmeleri tutar."""
        if len(pairs) < 4:
            return []
        src = np.float32([p[0] for p in pairs])
        dst = np.float32([p[1] for p in pairs])
        _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if mask is None:
            return []
        return [pair for pair, keep in zip(pairs, mask.ravel()) if keep]
