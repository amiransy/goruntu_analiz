# Görüntü Analiz Sistemi

Yazılım Sınama / Test dersi projesi: bir görüntünün sahteciliğini, yapay zekâ ile üretilip üretilmediğini, içindeki kişi sayısını ve yüzlerin yaş aralığını analiz eden bir masaüstü uygulaması (Python, PySide6).

## Özellikler

| Kullanıcı hikâyesi | Özellik | Teknoloji |
|---|---|---|
| US-1 | JPEG, PNG, GIF, BMP, WEBP, TIFF yükleme | Pillow |
| US-2 | Kopyala-yapıştır sahteciliği tespiti | OpenCV (SIFT, ORB, RANSAC) |
| US-3 | AI ile üretilmiş yüz tespiti (iki model) | PyTorch (CNN, ResNet18 transfer learning) |
| US-4 | Dosya yapısında AI etiketi (EXIF, PNG metin, XMP, C2PA) | Pillow |
| US-5 | Kişi sayısı | YOLOv8 |
| US-6 | Yüz başına yaş aralığı | YuNet + ViT |

## Kurulum

Python 3.11 önerilir.

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Modelleri hazırlama

Eğitilmiş modeller depoya eklenmedi (`models/` klasörü boş gelir). AI tespiti için modelleri bir kez eğitmen gerekir:

```powershell
python prepare_dataset.py      # Hugging Face'ten küçük, dengeli bir veri alt kümesi indirir (data/ klasörü)
python train_models.py         # CNN ve ResNet18 eğitir (işlemcide yaklaşık 20 dakika)
```

YOLOv8, yüz bulma ve yaş modelleri ilk kullanımda otomatik indirilir.

## Çalıştırma

```powershell
python app.py                  # arayüz
python main.py resim.jpg       # komut satırı çıktısı
```

## Testler

```powershell
python -m pytest
```

## Proje yapısı

```
src/core        görüntü yükleme, ortak Analyzer arayüzü, model önbelleği (Singleton)
src/analyzers   her kullanıcı hikâyesi için bir analizör
src/services    AnalysisService (Facade), sonuç kartları, görüntü üstüne çizim
src/ui          PySide6 arayüzü
src/training    veri hazırlama, model tanımları, eğitim, metrikler
tests           birim testleri
docs            model değerlendirme sonuçları (JSON)
```

## Sınırlamalar

- AI tespit modelleri yalnızca StyleGAN yüzleri ve FFHQ gerçek yüzleri üzerinde eğitildi; başka üreticilere (ör. Midjourney, SDXL) genellenmez.
- Yaş tahmini aralık verir, kesin yaş değildir.
- Sahtecilik tespiti yalnızca aynı görüntü içindeki kopyalanmış bölgeleri arar.
- Modeller yüz içermeyen görüntülerde güvenilir sonuç vermez.
