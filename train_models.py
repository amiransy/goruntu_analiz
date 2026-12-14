"""Modelleri eğitir.
Hızlı deneme:  python train_models.py --epochs 1 --max-train-batches 5
Gerçek eğitim: python train_models.py
"""
import argparse

from src.training.models import MODEL_NAMES
from src.training.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Sahte yüz tespiti modellerini eğit")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-batches", type=int, default=None, help="hızlı deneme için batch sınırı")
    args = parser.parse_args()
    for name in args.models:
        train_model(name, epochs=args.epochs, batch_size=args.batch_size,
                    num_workers=args.num_workers, max_train_batches=args.max_train_batches)


if __name__ == "__main__":
    main()
