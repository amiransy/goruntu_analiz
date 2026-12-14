"""Sınıflandırma metrikleri (torch gerektirmez, saf Python)."""


def compute_metrics(y_true: list[int], y_pred: list[int], positive: int = 1) -> dict:
    """positive sınıfı (burada 'fake') için doğruluk, kesinlik, duyarlılık, F1 ve karışıklık matrisi."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == positive and p == positive)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != positive and p == positive)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t != positive and p != positive)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == positive and p != positive)
    total = tp + fp + tn + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": round((tp + tn) / total, 4) if total else 0.0,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "samples": total,
    }
