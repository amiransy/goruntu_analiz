"""US-3 veri hazırlığı için white box birim testleri (internet gerektirmez)."""
from PIL import Image

from src.training.dataset_prep import save_balanced


def _samples(labels):
    return [{"image": Image.new("RGB", (16, 16), "gray"), "label": label} for label in labels]


def test_saves_balanced_classes_and_stops(tmp_path):
    samples = _samples([0, 1] * 10)                       # 10 gerçek + 10 sahte
    counts = save_balanced(samples, tmp_path, per_class=3)
    assert counts == {"real": 3, "fake": 3}
    assert len(list((tmp_path / "real").glob("*.jpg"))) == 3
    assert len(list((tmp_path / "fake").glob("*.jpg"))) == 3


def test_handles_fewer_samples_than_requested(tmp_path):
    counts = save_balanced(_samples([0, 0, 1]), tmp_path, per_class=5)
    assert counts == {"real": 2, "fake": 1}


def test_skips_extra_samples_of_full_class(tmp_path):
    counts = save_balanced(_samples([0, 0, 0, 1, 1]), tmp_path, per_class=2)
    assert counts == {"real": 2, "fake": 2}


def test_output_files_are_valid_images(tmp_path):
    save_balanced(_samples([0, 1]), tmp_path, per_class=1)
    with Image.open(tmp_path / "real" / "real_00000.jpg") as img:
        assert img.size == (16, 16)
