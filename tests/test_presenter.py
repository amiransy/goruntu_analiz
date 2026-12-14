"""Sonuç kartı üretimi için white box birim testleri."""
import pytest
from PIL import Image

from src.core.analyzer import AnalysisResult
from src.core.image_loader import ImageLoader
from src.services.analysis_service import AnalysisReport
from src.services.presenter import ERROR, INFO, OK, WARN, build_cards


@pytest.fixture
def report(tmp_path):
    p = tmp_path / "x.png"
    Image.new("RGB", (30, 20)).save(p)
    return AnalysisReport(image=ImageLoader().load(p))


def _by_title(cards, start):
    return next(c for c in cards if c.title.startswith(start))


def test_first_card_describes_the_file(report):
    cards = build_cards(report)
    assert cards[0].title == "Dosya" and "30x20" in cards[0].lines[1]


def test_metadata_ai_tag_is_warning(report):
    report.results["metadata"] = AnalysisResult("m", "iz bulundu", {"ai_tag_found": True, "findings": ["a", "b"]})
    card = _by_title(build_cards(report), "Metadata")
    assert card.status == WARN and card.lines == ["iz bulundu", "a", "b"]


def test_metadata_clean_is_ok(report):
    report.results["metadata"] = AnalysisResult("m", "iz yok", {"ai_tag_found": False, "findings": []})
    assert _by_title(build_cards(report), "Metadata").status == OK


def test_forgery_suspicious_if_any_method_flags(report):
    def result(method, suspicious):
        return AnalysisResult("f", "özet", {"method": method, "suspicious": suspicious, "keypoints": 10,
                                            "consistent_matches": 3, "pairs": []})
    report.results["forgery_sift"] = result("sift", False)
    report.results["forgery_orb"] = result("orb", True)
    assert _by_title(build_cards(report), "Sahtecilik").status == WARN


def test_error_is_shown_as_error_card(report):
    report.errors["ai"] = "model yok"
    card = _by_title(build_cards(report), "AI")
    assert card.status == ERROR and "model yok" in card.lines[0]


def test_ages_list_each_face(report):
    faces = [{"age_range": "20-29", "confidence": 0.58}, {"age_range": "30-39", "confidence": 0.63}]
    report.results["ages"] = AnalysisResult("a", "2 yüz", {"faces": faces})
    card = _by_title(build_cards(report), "Yaş")
    assert card.status == INFO and "20-29" in card.lines[1] and "%63" in card.lines[2]


def test_missing_analyzers_produce_no_cards(report):
    assert [c.title for c in build_cards(report)] == ["Dosya"]


def _ai_result(ai_generated, face_cropped):
    models = {"cnn": {"label": "CNN", "fake_probability": 0.46, "verdict": "gerçek"}}
    return AnalysisResult("ai", "özet", {"ai_generated": ai_generated, "models": models, "face_cropped": face_cropped})


def test_ai_card_without_face_is_info_with_reliability_warning(report):
    """DEF-1: yüzsüz görüntüde AI kartı 'şüpheli' demek yerine güvenilir olmadığını belirtmeli."""
    report.results["ai"] = _ai_result(ai_generated=True, face_cropped=False)
    card = _by_title(build_cards(report), "AI")
    assert card.status == INFO
    assert any("güvenilir değildir" in line for line in card.lines)


def test_ai_card_with_face_keeps_warning_status(report):
    report.results["ai"] = _ai_result(ai_generated=True, face_cropped=True)
    assert _by_title(build_cards(report), "AI").status == WARN
    report.results["ai"] = _ai_result(ai_generated=False, face_cropped=True)
    assert _by_title(build_cards(report), "AI").status == OK
