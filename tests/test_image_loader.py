"""US-1 için white box birim testleri (ImageLoader)."""
import pytest
from PIL import Image

from src.core.image_loader import ImageLoader, ImageLoadError


def _make_image(path, fmt):
    Image.new("RGB", (40, 30), "red").save(path, format=fmt)
    return path


@pytest.mark.parametrize("name,fmt", [("a.jpg", "JPEG"), ("a.png", "PNG"), ("a.gif", "GIF")])
def test_load_supported_formats(tmp_path, name, fmt):
    loaded = ImageLoader().load(_make_image(tmp_path / name, fmt))
    assert loaded.format == fmt
    assert (loaded.width, loaded.height) == (40, 30)


def test_missing_file_raises(tmp_path):
    with pytest.raises(ImageLoadError, match="bulunamadı"):
        ImageLoader().load(tmp_path / "yok.jpg")


def test_unsupported_extension_raises(tmp_path):
    f = tmp_path / "not_image.txt"
    f.write_text("merhaba")
    with pytest.raises(ImageLoadError, match="Desteklenmeyen"):
        ImageLoader().load(f)


def test_corrupted_image_raises(tmp_path):
    f = tmp_path / "bozuk.jpg"
    f.write_bytes(b"bu bir jpeg degil")
    with pytest.raises(ImageLoadError, match="bozuk"):
        ImageLoader().load(f)
