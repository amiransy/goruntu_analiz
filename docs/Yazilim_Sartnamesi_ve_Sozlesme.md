# Yazılım Gereksinimleri Şartnamesi ve Proje Sözleşmesi (Ekler Dâhil)

## 1. Doküman Kimliği

| Alan | Bilgi |
|---|---|
| **Proje Adı** | Görüntü İşleme Yaş Tahmini ve Görsel Doğrulama Sistemi |
| **Ders** | Yazılım Sınama |
| **Belge Türü** | Yazılım Şartnamesi, Proje Sözleşmesi ve Ekleri |
| **Sürüm** | 1.0 |
| **Tarih** | 14.12.2026 |
| **Yüklenici (Geliştirici)** | Amiran İsayev (Öğrenci No: 212802085) |
| **İşveren (Ders Sorumlusu)** | Emin Borandağ |
| **Proje Deposu** | https://github.com/amiransy/goruntu_analiz |

---

## BÖLÜM I — YAZILIM SÖZLEŞMESİ

### Madde 1: Taraflar
Bu sözleşme, bir tarafta Yazılım Sınama dersi kapsamında proje isterlerini belirleyen **İşveren** ile diğer tarafta yazılımın tasarımını, geliştirmesini, testlerini ve dokümantasyonunu üstlenen **Yüklenici (Amiran İsayev — 212802085)** arasında akdedilmiştir.

### Madde 2: Sözleşmenin Konusu ve Amacı
Sözleşmenin konusu; kullanıcının sisteme yüklediği görüntü dosyalarını biçim doğrulaması, kopyala-yapıştır sahteciliği, yapay zekâ üretimi tespiti, dosya üst verisi (metadata / AI etiketi) incelemesi, kişi sayımı ve yüz yaş aralığı tahmini açısından analiz edip sonuçları görsel olarak raporlayan **"Görüntü İşleme Yaş Tahmini ve Görsel Doğrulama Sistemi"** masaüstü uygulamasının geliştirilmesi ve doğrulanmasıdır.

### Madde 3: Kapsam ve Teslimatlar
Yüklenici aşağıdaki çıktıları eksiksiz teslim etmekle yükümlüdür:
1. **Çalışan Yazılım Kaynak Kodu:** Python 3.11 tabanlı masaüstü uygulaması (`app.py`) ve komut satırı girişi (`main.py`).
2. **Test Kodları:** Otomatik birim ve duman (smoke) testleri (`tests/` altında `pytest` uyumlu test paketi).
3. **Dokümantasyon:**
   - Yazılım Şartnamesi, Sözleşme ve Ekler (bu belge)
   - Yazılım Test Dokümanı (`docs/STD_Test_Dokumani.md`)
   - Yapay zekâ model değerlendirme metrikleri (`docs/metrics_cnn.json`, `docs/metrics_resnet18.json`)
   - Proje takip panosu (TaskBoard) ve yazılım kalite analiz çıktısı (SonarQube).

### Madde 4: Kapsam Dışı İşler ve Bilinen Sınırlamalar
- Yapay zekâ üretimi tespit modelleri (`SimpleCNN` ve `ResNet18`) StyleGAN üretimi sahte yüzler ile FFHQ gerçek yüzleri üzerinde eğitilmiştir; yüz içermeyen görüntülerde veya farklı üretici ailelerinde (ör. Midjourney, SDXL) yüksek doğruluk garanti edilmez (arayüzde kullanıcıya açık uyarı gösterilir).
- Kopyala-yapıştır sahteciliği tespiti (`SIFT` / `ORB`) aynı görüntü içindeki kopyalanmış bölgeleri arar; görüntü dışı kaynaklı birleştirme (splicing) veya yalnızca renk düzenlemeleri kapsam dışıdır.
- Yaş tahmini kesin yıl yerine yaş aralığı (`0-2`, `3-9`, `10-19`, `20-29`, `30-39`, `40-49`, `50-59`, `60-69`, `70+`) döndürür.
- Hareketli GIF dosyalarında yalnızca ilk kare analiz edilir.

### Madde 5: Kabul Kriterleri
İşbu sözleşme kapsamındaki yazılımın kabulü için:
- EK-A'da yer alan **US-1 – US-6** Kullanıcı Hikayelerinin tamamının çalışır durumda olması,
- Otomatik test paketinin (`pytest`) hatasız tamamlanması,
- STD test dokümanındaki senaryoların ekran görüntüleriyle doğrulanmış olması,
- Kod kalitesi ve mimari gereksinimlerin sağlanmış olması şarttır.

### Madde 6: Fikri Mülkiyet ve Lisanslama
Yazılım akademik ve eğitim amaçlı geliştirilmiştir. Projede kullanılan üçüncü parti kütüphaneler (`PySide6`, `OpenCV`, `Pillow`, `PyTorch`, `Ultralytics`, `Transformers`, `Pytest`) kendi açık kaynak lisans koşullarına tabidir.

### Madde 7: Değişiklik Yönetimi ve Yürürlük
İsterlerde yapılacak her türlü ekleme veya değişiklik, tarafların onayı ile ek protokol veya revize sürüm olarak kayıt altına alınır. Bu sözleşme ve ekleri **14.12.2026** tarihinde yürürlüğe girer.

| İşveren (Ders Sorumlusu) | Yüklenici (Geliştirici) |
|---|---|
| Ad Soyad: Emin Borandağ | Ad Soyad: Amiran İsayev |
| Tarih: 14.12.2026 | Öğrenci No: 212802085 |
| İmza: | Tarih: 14.12.2026 / İmza: |

---

## BÖLÜM II — YAZILIM GEREKSİNİMLERİ ŞARTNAMESİ

### 2.1. Fonksiyonel Gereksinimler

| Kod | İlgili US | Gereksinim Tanımı | Uygulama Modülü |
|---|---|---|---|
| **FG-01** | US-1 | Sistem `.jpg`, `.jpeg`, `.png`, `.gif`, `.bmp`, `.webp`, `.tif`, `.tiff` uzantılı görüntü dosyalarını dosya seçici ve sürükle-bırak ile yükleyebilmelidir. Bozuk veya desteklenmeyen dosyalarda kullanıcıya anlamlı uyarı vermeli ve çökmemelidir. | `src/core/image_loader.py` (`ImageLoader`) |
| **FG-02** | US-2 | Sistem OpenCV tabanlı **SIFT** ve **ORB** algoritmaları, Lowe oran testi, minimum mesafe filtresi ve RANSAC geometrik doğrulaması ile görüntü içi kopyala-yapıştır sahteciliğini tespit etmeli ve eşleşen noktaları görüntü üzerine çizmelidir. | `src/analyzers/forgery_analyzer.py` (`ForgeryAnalyzer`) |
| **FG-03** | US-3 | Sistem görüntünün yapay zekâ üretimi olup olmadığını en az iki farklı derin öğrenme algoritması (**CNN** ve **ResNet18** transfer learning) ile ayrı ayrı hesaplamalı, olasılık değerlerini ve ortalama kararı raporlamalıdır. | `src/analyzers/ai_detector.py` (`AIImageDetector`), `src/training/models.py` |
| **FG-04** | US-4 | Sistem dosya yapısında EXIF alanlarını, PNG metin bloklarını (`parameters`, `prompt`, `workflow`, `sd-metadata`, `dream`, `invokeai_metadata`), bilinen AI araç anahtar kelimelerini, IPTC `DigitalSourceType` ve `C2PA` işaretlerini inceleyerek AI etiketi tespiti yapmalıdır. | `src/analyzers/metadata_analyzer.py` (`MetadataAnalyzer`) |
| **FG-05** | US-5 | Sistem **YOLOv8** (`yolov8n.pt`) nesne tespit modeli ile görüntüdeki kişi (`person`) sayısını tespit etmeli, her kişiyi çerçeve içine alıp numaralandırmalıdır. | `src/analyzers/person_counter.py` (`PersonCounter`) |
| **FG-06** | US-6 | Sistem **OpenCV YuNet** ile yüzleri tespit etmeli, soldan sağa sıralayarak her yüzü kırpmalı ve **ViT** (`nateraw/vit-age-classifier`) modeliyle yaş aralığı ve güven skoru tahmin etmelidir. | `src/analyzers/face_detector.py`, `src/analyzers/age_estimator.py` |
| **FG-07** | UI/UX | Grafik arayüz; önizleme alanı, `Görüntü Yükle` ve `Analiz Et` düğmeleri, ilerleme çubuğu (`QProgressBar`), durum renkli sonuç kartları (`Temiz`, `Şüpheli`, `Bilgi`, `Hata`) ve `Sonuçları görüntü üzerinde göster` onay kutusunu sunmalıdır. | `src/ui/main_window.py`, `src/services/presenter.py`, `src/services/annotator.py` |

### 2.2. Fonksiyonel Olmayan Gereksinimler
- **Performans ve Tepkisellik:** Ağır modeller (`YOLOv8`, `ViT`, `CNN`, `ResNet18`) `ModelRegistry` (Singleton) üzerinden tek sefer yüklenip bellekte tutulur. Analiz işlemleri `QThread` üzerinde yürütülerek arayüzün donması engellenir.
- **Hata Dayanıklılığı:** `AnalysisService` her analizörü bağımsız çalıştırır; bir modülde oluşan hata diğer modüllerin sonuç üretmesini durdurmaz ve arayüzde `Hata` kartı olarak gösterilir.
- **Sürdürülebilirlik ve Mimari:** Kod tabanı katmanlı mimari (`core`, `analyzers`, `services`, `ui`, `training`) ile tasarlanmış olup tasarım kalıpları (**Singleton**, **Facade**, **Observer**, **Strategy/Abstract Base Class**) uygulanmıştır.
- **Veri Normalizasyonu:** Derin öğrenme modellerine verilen görüntüler `eval_transform()` ve `train_transform()` içinde sabit boyuta (`128x128`) ölçeklenir ve ImageNet ortalama/standart sapma değerleri (`IMAGENET_MEAN`, `IMAGENET_STD`) ile normalize edilir.

### 2.3. Çalışma Ortamı ve Donanım/Yazılım Gereksinimleri
- **İşletim Sistemi:** Windows 10/11 (veya Python 3.11 destekleyen masaüstü ortamı)
- **Çalışma Zamanı:** Python 3.11+
- **Bağımlılıklar:** `opencv-contrib-python`, `pillow`, `piexif`, `PySide6`, `pytest`, `ultralytics`, `transformers`, `datasets`, `torch`, `torchvision`
- **Ağ Erişimi:** İlk çalıştırmada yüz tespit modeli (`face_detection_yunet_2023mar.onnx`), YOLOv8 (`yolov8n.pt`) ve ViT yaş sınıflandırıcı (`nateraw/vit-age-classifier`) indirilirken internet erişimi gerekir; indirildikten sonra yerel önbellekten çalışır.

---

## BÖLÜM III — EKLER

### EK-A: Kullanıcı Hikayeleri ve Kabul Kriterleri Matrisi

| ID | Kullanıcı Hikayesi | Kullanılan Teknoloji | Doğrulama Yöntemi |
|---|---|---|---|
| **US-1** | Desteklenen formatlardaki (`jpeg`, `png`, `gif` vb.) görüntüleri sisteme yükleyebilme | Pillow, PySide6 (`QFileDialog` + Drag&Drop) | `test_image_loader.py`, `test_ui_smoke.py`, STD TC-01 & TC-02 |
| **US-2** | SIFT veya ORB algoritmaları ile görüntü sahteciliği tespiti | OpenCV (`SIFT`, `ORB`, `BFMatcher`, `RANSAC`) | `test_forgery_analyzer.py`, STD TC-03 |
| **US-3** | AI ile görüntü sahteciliği tespiti (en az 2 algoritma) | PyTorch (`SimpleCNN` + `ResNet18` transfer learning) | `test_ai_detector.py`, `test_training_metrics.py`, STD TC-04 |
| **US-4** | Dosya yapısından AI etiketi (tag) incelemesi | Pillow EXIF/PNG Info, Ham IPTC & C2PA taraması | `test_metadata_analyzer.py`, STD TC-05 |
| **US-5** | Görüntüdeki kişi sayısının tespiti | Ultralytics YOLOv8 (`yolov8n.pt`) | `test_person_counter.py`, STD TC-06 |
| **US-6** | Görüntüdeki kişilerin yaşlarının tespiti | OpenCV YuNet + Hugging Face ViT (`vit-age-classifier`) | `test_age_estimator.py`, STD TC-07 |

---

### EK-B: Yazılım Mimarisi ve Tasarım Kalıpları

```text
src/
├── core/        -> Temel soyutlamalar (Analyzer ABC, LoadedImage, ImageLoader, ModelRegistry [Singleton])
├── analyzers/   -> US-2..US-6 analizör modülleri (Forgery, AI, Metadata, PersonCounter, AgeEstimator)
├── services/    -> AnalysisService [Facade], presenter (Card dönüşümü), annotator (görüntü çizimi)
├── ui/          -> PySide6 MainWindow, AnalysisWorker [QThread + Signal/Slot Observer]
└── training/    -> Veri seti hazırlama, SimpleCNN & ResNet18 tanımları, eğitim ve metrik hesaplama
```

**Kullanılan Tasarım Kalıpları:**
1. **Singleton (`ModelRegistry`):** Ağır yapay zekâ modellerinin uygulama ömrü boyunca tek kez yüklenmesini sağlar.
2. **Facade (`AnalysisService`):** Arayüzün tüm analiz modüllerini tek bir `analyze_all()` çağrısıyla çalıştırmasını sağlar.
3. **Observer (`AnalysisWorker` Qt Sinyalleri):** Arka plan iş parçacığının ilerleme ve tamamlanma olaylarını arayüze güvenli biçimde iletir.
4. **Strategy / Soyut Arayüz (`Analyzer`):** Tüm analiz modüllerinin aynı `analyze(image) -> AnalysisResult` sözleşmesine uymasını sağlar.

---

### EK-C: Yapay Zekâ Modelleri Eğitim ve Değerlendirme Metrikleri

US-3 kapsamında `SimpleCNN` ve `ResNet18` modelleri 5 epoch boyunca CPU üzerinde eğitilmiş ve `1000` örnekli test kümesi üzerinde değerlendirilmiştir (`docs/metrics_cnn.json` ve `docs/metrics_resnet18.json`):

| Model | Eğitim Süresi / Epoch | Doğruluk (Accuracy) | Kesinlik (Precision) | Duyarlılık (Recall) | F1 Skoru | Karışıklık Matrisi (TP / FP / TN / FN) |
|---|---|---|---|---|---|---|
| **SimpleCNN** | 5 Epoch (CPU) | %74.3 (`0.743`) | `0.800` | `0.648` | `0.716` | 324 / 81 / 419 / 176 |
| **ResNet18 (Transfer Learning)** | 5 Epoch (CPU) | %88.2 (`0.882`) | `0.9569` | `0.800` | `0.8715` | 400 / 18 / 482 / 100 |

---

### EK-D: Teslim Edilecek Proje ve Kalite Dokümanları Listesi

| No | Belge / Çıktı | Konum / Bağlantı | Durum |
|---|---|---|---|
| 1 | Kaynak Kod ve Otomatik Testler (62 `pytest` testi) | `src/`, `tests/` | Tamamlandı |
| 2 | Yazılım Şartnamesi, Sözleşme ve Ekler | `docs/Yazilim_Sartnamesi_ve_Sozlesme.md` | Tamamlandı |
| 3 | STD Test Dokümanı (8 Test Case + Ekran Görüntüleri) | `docs/STD_Test_Dokumani.md`, `docs/screenshots/` | Tamamlandı |
| 4 | Proje Takip Panosu (TaskBoard) | GitHub Projects (`amiransy/goruntu_analiz`) | Hazırlanacak |
| 5 | Yazılım Kalite Analiz Çıktısı (SonarQube) | `docs/Kalite_Raporu_SonarQube.md`, `docs/screenshots/sonarqube_projects_overview.png` | Tamamlandı |
