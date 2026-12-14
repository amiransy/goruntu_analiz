"""US-3 metrik hesapları için white box birim testleri."""
from src.training.metrics import compute_metrics


def test_perfect_predictions():
    m = compute_metrics([1, 1, 0, 0], [1, 1, 0, 0])
    assert m["accuracy"] == 1.0 and m["f1"] == 1.0
    assert m["confusion"] == {"tp": 2, "fp": 0, "tn": 2, "fn": 0}


def test_mixed_predictions():
    # gerçek: 1,1,1,0,0  tahmin: 1,1,0,1,0  -> tp=2 fn=1 fp=1 tn=1
    m = compute_metrics([1, 1, 1, 0, 0], [1, 1, 0, 1, 0])
    assert m["confusion"] == {"tp": 2, "fp": 1, "tn": 1, "fn": 1}
    assert m["accuracy"] == 0.6
    assert abs(m["precision"] - 0.6667) < 1e-4 and abs(m["recall"] - 0.6667) < 1e-4


def test_no_positive_predictions_does_not_divide_by_zero():
    m = compute_metrics([1, 0], [0, 0])
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0


def test_positive_class_can_be_zero():
    # ImageFolder'da fake=0 olabilir: pozitif sınıf parametre olarak verilir
    m = compute_metrics([0, 0, 1], [0, 1, 1], positive=0)
    assert m["confusion"]["tp"] == 1 and m["confusion"]["fn"] == 1
