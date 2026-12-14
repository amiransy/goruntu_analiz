"""Analiz sonuçlarını arayüzde gösterilecek kartlara (başlık, durum, satırlar) çevirir. Qt gerektirmez."""
from dataclasses import dataclass, field

from src.services.analysis_service import AnalysisReport

OK, WARN, INFO, ERROR = "ok", "warn", "info", "error"


@dataclass
class Card:
    title: str
    status: str
    lines: list[str] = field(default_factory=list)


def _size_text(num_bytes: int) -> str:
    return f"{num_bytes / 1024:.0f} KB" if num_bytes < 1024 * 1024 else f"{num_bytes / 1024 / 1024:.1f} MB"


def build_cards(report: AnalysisReport) -> list[Card]:
    image = report.image
    cards = [Card("Dosya", INFO, [
        image.path.name,
        f"{image.format} | {image.width}x{image.height} piksel | {_size_text(image.size_bytes)}",
    ])]
    builders = [
        ("metadata", "Metadata / AI Etiketi", _metadata_card),
        ("forgery", "Sahtecilik Tespiti (SIFT / ORB)", _forgery_card),
        ("ai", "AI Üretimi Tespiti (CNN + ResNet18)", _ai_card),
        ("persons", "Kişi Sayısı", _persons_card),
        ("ages", "Yaş Tahmini", _ages_card),
    ]
    for key, title, builder in builders:
        card = builder(report, title)
        if card:
            cards.append(card)
    return cards


def _error_card(title: str, errors: list[str]) -> Card:
    return Card(title, ERROR, [f"Analiz tamamlanamadı: {e}" for e in errors])


def _metadata_card(report, title):
    result = report.results.get("metadata")
    if "metadata" in report.errors:
        return _error_card(title, [report.errors["metadata"]])
    if not result:
        return None
    details = result.details
    lines = [result.summary] + details["findings"][:3]
    return Card(title, WARN if details["ai_tag_found"] else OK, lines)


def _forgery_card(report, title):
    errors = [report.errors[k] for k in ("forgery_sift", "forgery_orb") if k in report.errors]
    results = [(k, report.results[k]) for k in ("forgery_sift", "forgery_orb") if k in report.results]
    if errors and not results:
        return _error_card(title, errors)
    if not results:
        return None
    lines = []
    for key, result in results:
        d = result.details
        lines.append(f"{d['method'].upper()}: {result.summary} (anahtar nokta {d['keypoints']}, "
                     f"tutarlı eşleşme {d['consistent_matches']})")
    lines += [f"Hata: {e}" for e in errors]
    suspicious = any(r.details["suspicious"] for _, r in results)
    return Card(title, WARN if suspicious else OK, lines)


def _ai_card(report, title):
    if "ai" in report.errors:
        return _error_card(title, [report.errors["ai"]])
    result = report.results.get("ai")
    if not result:
        return None
    d = result.details
    lines = [result.summary]
    for info in d["models"].values():
        lines.append(f"{info['label']}: AI olasılığı %{info['fake_probability'] * 100:.0f} → {info['verdict']}")
    if not d["face_cropped"]:
        # Modeller yalnızca yüz görüntüleriyle eğitildi; yüzsüz görüntüde sonuç anlamlı değildir (DEF-1)
        lines.append("Yüz bulunamadı, tüm görüntü kullanıldı.")
        lines.append("Dikkat: modeller yüz görüntüleriyle eğitildi, bu nedenle bu sonuç güvenilir değildir.")
        return Card(title, INFO, lines)
    lines.append("Yüz kırpılarak analiz edildi.")
    return Card(title, WARN if d["ai_generated"] else OK, lines)


def _persons_card(report, title):
    if "persons" in report.errors:
        return _error_card(title, [report.errors["persons"]])
    result = report.results.get("persons")
    if not result:
        return None
    return Card(title, INFO, [result.summary])


def _ages_card(report, title):
    if "ages" in report.errors:
        return _error_card(title, [report.errors["ages"]])
    result = report.results.get("ages")
    if not result:
        return None
    lines = [result.summary]
    for number, face in enumerate(result.details["faces"], start=1):
        lines.append(f"Yüz {number}: {face['age_range']} yaş (model güveni %{face['confidence'] * 100:.0f})")
    return Card(title, INFO, lines)
