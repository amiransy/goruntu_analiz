"""US-3: Sahte (AI üretimi) yüz sınıflandırması için iki farklı model."""
from torch import nn
from torchvision import models, transforms

IMAGE_SIZE = 128
MODEL_NAMES = ("cnn", "resnet18")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SimpleCNN(nn.Module):
    """Algoritma 1: Sıfırdan eğitilen küçük evrişimli sinir ağı (4 evrişim bloğu)."""

    def __init__(self, num_classes: int = 2):
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                        nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_resnet18(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Algoritma 2: ImageNet ile önceden eğitilmiş ResNet18 (transfer learning), son katman değiştirilir."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    if name == "cnn":
        return SimpleCNN()
    if name == "resnet18":
        return build_resnet18(pretrained=pretrained)
    raise ValueError(f"Bilinmeyen model: {name}. Seçenekler: {MODEL_NAMES}")


def eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
