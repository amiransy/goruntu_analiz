"""Hızlı deneme için komut satırı girişi: python main.py <görüntü_yolu>"""
import sys

import cv2

from src.analyzers.ai_detector import AIImageDetector
from src.analyzers.forgery_analyzer import ForgeryAnalyzer
from src.analyzers.metadata_analyzer import MetadataAnalyzer
from src.core.image_loader import ImageLoader, ImageLoadError


def main() -> None:
    if len(sys.argv) < 2:
        print("Kullanım: python main.py <görüntü_yolu>")
        return
    try:
        image = ImageLoader().load(sys.argv[1])
    except ImageLoadError as exc:
        print(f"HATA: {exc}")
        return
    print(f"Yüklendi: {image.path.name} | {image.format} | {image.width}x{image.height} | {image.size_bytes} bayt\n")

    meta = MetadataAnalyzer().analyze(image)
    print(f"[{meta.analyzer_name}] {meta.summary}")
    for finding in meta.details["findings"]:
        print(f"  - {finding}")

    for method in ("sift", "orb"):
        analyzer = ForgeryAnalyzer(method)
        result = analyzer.analyze(image)
        print(f"\n[{analyzer.name} - {method.upper()}] {result.summary}")
        print(f"  anahtar nokta: {result.details['keypoints']}, tutarlı eşleşme: {result.details['consistent_matches']}")
        if result.details["suspicious"]:
            out = f"sonuc_{method}.png"
            cv2.imwrite(out, analyzer.draw_matches(image, result))
            print(f"  eşleşmeler '{out}' dosyasına çizildi")

    try:
        ai = AIImageDetector().analyze(image)
        print(f"\n[{ai.analyzer_name}] {ai.summary}")
        for info in ai.details["models"].values():
            print(f"  {info['label']}: AI olasılığı {info['fake_probability']} -> {info['verdict']}")
    except FileNotFoundError as exc:
        print(f"\n[AI Üretimi Tespiti] {exc}")


if __name__ == "__main__":
    main()
