"""US-1: gif, jpeg vb. görüntü dosyalarının sisteme yüklenmesi."""
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tif", ".tiff"}


class ImageLoadError(Exception):
    """Dosya yüklenemediğinde fırlatılır (mesaj kullanıcıya gösterilebilir)."""


@dataclass
class LoadedImage:
    path: Path
    format: str                  # PIL'in tespit ettiği gerçek format (JPEG, PNG, GIF...)
    width: int
    height: int
    pil_image: Image.Image       # GIF'lerde ilk kare

    @property
    def size_bytes(self) -> int:
        return self.path.stat().st_size


class ImageLoader:
    """Dosya yolundan LoadedImage üretir; uzantıyı ve gerçek içeriği doğrular."""

    def load(self, path: str | Path) -> LoadedImage:
        path = Path(path)
        if not path.is_file():
            raise ImageLoadError(f"Dosya bulunamadı: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ImageLoadError(
                f"Desteklenmeyen dosya türü: '{path.suffix}'. "
                f"Desteklenenler: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        try:
            with Image.open(path) as img:
                img.load()                       # bozuk dosyayı burada yakala
                fmt = img.format or "UNKNOWN"
                width, height = img.size
                frame = img.convert("RGB")       # GIF/paletli görüntüler için ilk kare
        except (UnidentifiedImageError, OSError) as exc:
            raise ImageLoadError(f"Dosya geçerli bir görüntü değil veya bozuk: {path.name}") from exc
        return LoadedImage(path=path, format=fmt, width=width, height=height, pil_image=frame)
