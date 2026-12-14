"""US-3: Modelleri data/train üzerinde eğitir, data/val ile en iyisini seçer, data/test ile ölçer."""
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets

from src.training.metrics import compute_metrics
from src.training.models import IMAGE_SIZE, build_model, eval_transform, train_transform

DEFAULT_LR = {"cnn": 1e-3, "resnet18": 3e-4}


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _loader(folder: Path, transform, batch_size: int, shuffle: bool, num_workers: int):
    dataset = datasets.ImageFolder(str(folder), transform=transform)
    return dataset, DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, positive: int, max_batches=None):
    """Tüm örnekler için metrikleri döndürür.

    max_batches verilirse ilk batch'lerle sınırlar. Klasörler sınıf sınıf okunduğu için bu sınırlama
    tek sınıflı, yanıltıcı sonuç verir; bu yüzden eğitim kodu bunu kullanmaz."""
    model.eval()
    y_true, y_pred = [], []
    for i, (images, labels) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        predictions = model(images.to(device)).argmax(dim=1).cpu().tolist()
        y_pred += predictions
        y_true += labels.tolist()
    return compute_metrics(y_true, y_pred, positive=positive)


def train_model(name: str, data_dir: Path = Path("data"), out_dir: Path = Path("models"),
                docs_dir: Path = Path("docs"), epochs: int = 5, batch_size: int = 64,
                num_workers: int = 0, max_train_batches: int | None = None) -> dict:
    device = pick_device()
    train_set, train_loader = _loader(data_dir / "train", train_transform(), batch_size, True, num_workers)
    _, val_loader = _loader(data_dir / "val", eval_transform(), batch_size, False, num_workers)
    _, test_loader = _loader(data_dir / "test", eval_transform(), batch_size, False, num_workers)
    classes = train_set.classes                       # ImageFolder alfabetik sıralar: ['fake', 'real']
    fake_index = classes.index("fake")

    model = build_model(name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=DEFAULT_LR[name])
    loss_fn = nn.CrossEntropyLoss()
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / f"{name}.pt"
    best_val, history = -1.0, []
    print(f"[{name}] cihaz: {device} | eğitim görüntüsü: {len(train_set)} | sınıflar: {classes}")

    for epoch in range(1, epochs + 1):
        model.train()
        started, running_loss, batches = time.time(), 0.0, 0
        for i, (images, labels) in enumerate(train_loader):
            if max_train_batches is not None and i >= max_train_batches:
                break
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            batches += 1
        val = evaluate(model, val_loader, device, fake_index)
        history.append({"epoch": epoch, "train_loss": round(running_loss / max(batches, 1), 4),
                        "val_accuracy": val["accuracy"]})
        print(f"[{name}] epoch {epoch}/{epochs} | kayıp {history[-1]['train_loss']} | "
              f"doğrulama doğruluğu {val['accuracy']} | {time.time() - started:.0f} sn")
        if val["accuracy"] > best_val:
            best_val = val["accuracy"]
            torch.save({"state_dict": model.state_dict(), "classes": classes,
                        "image_size": IMAGE_SIZE, "model_name": name}, checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    test = evaluate(model, test_loader, device, fake_index)
    result = {"model": name, "device": str(device), "epochs": epochs, "history": history, "test": test}
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / f"metrics_{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{name}] TEST sonucu: {test}")
    return result
