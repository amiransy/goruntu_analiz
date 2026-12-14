"""US-3: Hugging Face üzerindeki '140k Real and Fake Faces' veri setinden küçük, dengeli bir alt küme hazırlar.

Veri seti 4 GB'tan büyük; eğitim için hepsini indirmeye gerek yok. Akış (streaming) modunda sadece
ihtiyacımız kadar görüntü çekilir ve data/<split>/<real|fake>/ klasörlerine JPEG olarak kaydedilir.
"""
from pathlib import Path
from typing import Iterable

CLASS_NAMES = {0: "real", 1: "fake"}     # veri setindeki label alanı: 0=gerçek, 1=StyleGAN üretimi
DATASET_ID = "TheKernel01/140k-Real-and-Fake-Faces"


def save_balanced(samples: Iterable[dict], out_dir: Path, per_class: int) -> dict[str, int]:
    """Her sınıftan en fazla per_class görüntüyü out_dir/<sınıf>/ altına kaydeder, sayıları döndürür."""
    counts = {name: 0 for name in CLASS_NAMES.values()}
    for name in counts:
        (out_dir / name).mkdir(parents=True, exist_ok=True)
    for sample in samples:
        name = CLASS_NAMES[int(sample["label"])]
        if counts[name] >= per_class:
            if all(c >= per_class for c in counts.values()):
                break
            continue
        sample["image"].convert("RGB").save(out_dir / name / f"{name}_{counts[name]:05d}.jpg", quality=95)
        counts[name] += 1
    return counts


def prepare_dataset(root: Path = Path("data"), train_per_class: int = 4000,
                    val_per_class: int = 500, test_per_class: int = 500, seed: int = 42) -> dict:
    """Veri setini akışla çekip data/train, data/val, data/test klasörlerini oluşturur."""
    from datasets import load_dataset          # ağır paket: sadece gerektiğinde içe aktarılır
    plan = {"train": ("train", train_per_class),
            "val": ("validation", val_per_class),
            "test": ("test", test_per_class)}
    summary = {}
    for folder, (split, per_class) in plan.items():
        stream = load_dataset(DATASET_ID, split=split, streaming=True).shuffle(seed=seed, buffer_size=2000)
        summary[folder] = save_balanced(stream, root / folder, per_class)
        print(f"{folder}: {summary[folder]}")
    return summary
