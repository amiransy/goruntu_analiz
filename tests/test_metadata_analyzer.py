"""US-4 için white box birim testleri (MetadataAnalyzer)."""
from PIL import Image, PngImagePlugin

from src.analyzers.metadata_analyzer import MetadataAnalyzer
from src.core.image_loader import ImageLoader


def _analyze(path):
    return MetadataAnalyzer().analyze(ImageLoader().load(path))


def test_clean_image_has_no_ai_tag(tmp_path):
    p = tmp_path / "temiz.png"
    Image.new("RGB", (20, 20), "blue").save(p)
    result = _analyze(p)
    assert result.details["ai_tag_found"] is False


def test_png_text_chunk_from_stable_diffusion_detected(tmp_path):
    p = tmp_path / "sd.png"
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", "a cat, Steps: 20, Sampler: Euler a, Model: stable diffusion")
    Image.new("RGB", (20, 20)).save(p, pnginfo=info)
    result = _analyze(p)
    assert result.details["ai_tag_found"] is True
    assert any("parameters" in f for f in result.details["findings"])


def test_exif_software_midjourney_detected(tmp_path):
    p = tmp_path / "mj.jpg"
    img = Image.new("RGB", (20, 20))
    exif = Image.Exif()
    exif[0x0131] = "Midjourney v6"      # Software etiketi
    img.save(p, exif=exif)
    result = _analyze(p)
    assert result.details["ai_tag_found"] is True


def test_iptc_digital_source_type_marker_detected(tmp_path):
    p = tmp_path / "xmp.png"
    info = PngImagePlugin.PngInfo()
    info.add_itxt("XML:com.adobe.xmp",
                  "<x:xmpmeta>DigitalSourceType trainedAlgorithmicMedia</x:xmpmeta>")
    Image.new("RGB", (20, 20)).save(p, pnginfo=info)
    result = _analyze(p)
    assert result.details["ai_tag_found"] is True
