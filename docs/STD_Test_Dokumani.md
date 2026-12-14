# Yazılım Test Dokümanı (STD - Software Test Documentation)

## 1. Doküman Bilgileri

| Alan | Bilgi |
|---|---|
| **Proje Adı** | Görüntü İşleme Yaş Tahmini ve Görsel Doğrulama Sistemi |
| **Ders** | Yazılım Sınama |
| **Belge Türü** | STD (Yazılım Test Dokümanı) |
| **Sürüm** | 1.1 |
| **Test Tarihi** | 14.12.2026 |
| **Hazırlayan / Testi Yapan** | Amiran İsayev — 212802085 |
| **Depo Adresi** | https://github.com/amiransy/goruntu_analiz |

### Test Ortamı
- **İşletim Sistemi:** Windows
- **Python Sürümü:** Python 3.11.4 (`venv`)
- **Arayüz Çatısı:** PySide6
- **Temel Kütüphaneler:** OpenCV (`opencv-contrib-python`), Pillow, PyTorch, Torchvision, Ultralytics (YOLOv8), Hugging Face Transformers (ViT), Pytest

---

## 2. Test Kapsamı

Bu doküman, projede yer alan 6 Kullanıcı Hikayesini (US-1 – US-6), negatif/hata durumlarını ve masaüstü grafik arayüzü (`app.py`) uçtan uca akışını doğrulamak amacıyla hazırlanmış **8 adet Test Case (TC-01 – TC-08)** içerir.

- **Modül / Otomatik Doğrulama:** İlgili analizör sınıfları (`ImageLoader`, `MetadataAnalyzer`, `ForgeryAnalyzer`, `AIImageDetector`, `PersonCounter`, `AgeEstimator`) ve `pytest` (62/62 test) çalıştırılarak doğrulanmıştır.
- **Arayüz (GUI) Manuel Doğrulaması:** `python app.py` çalıştırılarak tüm senaryolar canlı olarak test edilmiş ve ekran görüntüleri (`docs/screenshots/`) alınarak dokümana eklenmiştir.

---

## 3. Test Senaryoları Özet Tablosu

| Test ID | İlgili İster | Test Başlığı | Test Türü | Modül / Pytest | GUI Manuel Test | Genel Durum |
|---|---|---|---|---|---|---|
| **TC-01** | US-1 | Desteklenen formatlarda (JPEG, PNG, GIF) görüntü yükleme | Fonksiyonel (Pozitif) | Geçti | Geçti | **GEÇTİ** |
| **TC-02** | US-1 | Bozuk veya desteklenmeyen dosya yükleme | Fonksiyonel (Negatif) | Geçti | Geçti | **GEÇTİ** |
| **TC-03** | US-2 | SIFT ve ORB ile kopyala-yapıştır sahtecilik tespiti | Fonksiyonel | Geçti | Geçti | **GEÇTİ** |
| **TC-04** | US-3 | AI üretimi görüntü tespiti (CNN + ResNet18) | Fonksiyonel | Geçti | Geçti | **GEÇTİ** |
| **TC-05** | US-4 | Dosya yapısında AI etiketi / metadata incelemesi | Fonksiyonel | Geçti | Geçti | **GEÇTİ** |
| **TC-06** | US-5 | Görüntüdeki kişi sayısının tespiti (YOLOv8) | Fonksiyonel | Geçti | Geçti | **GEÇTİ** |
| **TC-07** | US-6 | Yüz tespiti ve yaş aralığı tahmini (YuNet + ViT) | Fonksiyonel | Geçti | Geçti | **GEÇTİ** |
| **TC-08** | UI/UX | Tam analiz akışı ve overlay aç/kapa kontrolü | Entegrasyon / UI | Geçti | Geçti | **GEÇTİ** |

---

## 4. Detaylı Test Senaryoları (Test Cases)

### TC-01: Desteklenen Formatlarda Görüntü Yükleme (JPEG, PNG, GIF)
- **İlgili Kullanıcı Hikayesi:** US-1
- **Öncelik:** Yüksek
- **Ön Koşullar:** Uygulama (`python app.py`) açık ve başlangıç durumunda olmalıdır (`Analiz Et` düğmesi pasif, durum çubuğu `Hazır`).
- **Test Verisi:**
  - JPEG: `kutular.jpg` (`1280x720`, `258 KB`)
  - PNG: `ai_etiketli.png` (`256x256`, `1 KB`)
  - GIF: `Merry Christmas GIF by LINE FRIENDS.gif` (`500x500`, `529 KB`)
- **Test Adımları:**
  1. `Görüntü Yükle` düğmesine tıkla (veya dosyayı önizleme alanına sürükle-bırak).
  2. Sırasıyla `kutular.jpg`, `ai_etiketli.png` ve `Merry Christmas GIF by LINE FRIENDS.gif` dosyalarını seçerek yükle ve analiz et.
- **Beklenen Sonuç:**
  - Üç farklı format da hatasız şekilde sol paneldeki önizleme alanında orantılı olarak görüntülenir.
  - `Analiz Et` düğmesi aktif hale gelir ve sağdaki `Dosya` kartında gerçek format, çözünürlük ve boyut doğru gösterilir.
- **Gerçekleşen Sonuç:**
  - `kutular.jpg` (`JPEG | 1280x720 piksel | 258 KB`), `ai_etiketli.png` (`PNG | 256x256 piksel | 1 KB`) ve `Merry Christmas GIF by LINE FRIENDS.gif` (`GIF | 500x500 piksel | 529 KB`) dosyalarının tamamı GUI üzerinden başarıyla yüklendi ve analiz edildi (`Analiz tamamlandı`).
  - `tests/test_image_loader.py` ve `tests/test_ui_smoke.py::test_loading_image_enables_analysis` testleri **PASSED**.
- **Ekran Görüntüleri:** Ek-1a (`screenshots/tc01_jpeg_kutular.png`), Ek-1b (`screenshots/tc01_png_ai_etiketli.png`), Ek-1c (`screenshots/tc01_gif_merry_christmas.png`)
- **Durum:** **GEÇTİ**

---

### TC-02: Bozuk veya Desteklenmeyen Dosya Yükleme (Negatif Test)
- **İlgili Kullanıcı Hikayesi:** US-1
- **Öncelik:** Yüksek
- **Ön Koşullar:** Uygulama açık durumda olmalıdır.
- **Test Verisi:** `bozuk.jpg` (20 baytlık bozuk JPEG dosyası)
- **Test Adımları:**
  1. `Görüntü Yükle` düğmesine tıkla.
  2. `bozuk.jpg` dosyasını seç ve yüklemeyi dene.
- **Beklenen Sonuç:**
  - `Görüntü yüklenemedi` başlıklı uyarı penceresi (`QMessageBox.warning`) açılır ve açıklayıcı hata mesajı gösterilir.
  - Uygulama çökmez ve önceki geçerli durumu/ekranı korur.
- **Gerçekleşen Sonuç:**
  - Ekranda `Görüntü yüklenemedi` başlıklı uyarı penceresinde `Dosya geçerli bir görüntü değil veya bozuk: bozuk.jpg` mesajı görüntülendi; uygulama çökmeden çalışmaya devam etti.
  - `tests/test_ui_smoke.py::test_invalid_file_shows_warning_and_keeps_state` testi **PASSED**.
- **Ekran Görüntüsü:** Ek-2 (`screenshots/tc02_bozuk_jpg_uyari.png`)
- **Durum:** **GEÇTİ**

---

### TC-03: SIFT ve ORB Algoritmaları ile Kopyala-Yapıştır Sahtecilik Tespiti
- **İlgili Kullanıcı Hikayesi:** US-2
- **Öncelik:** Yüksek
- **Ön Koşullar:** Uygulama açık ve üzerinde kopyala-yapıştır işlemi yapılmış bir görsel hazır olmalıdır.
- **Test Verisi:**
  - Sahte örnek: `sahte_ornek.jpg` (`1280x720`, `248 KB`)
  - Temiz örnek: `kutular.jpg` (`1280x720`, `258 KB`)
- **Test Adımları:**
  1. `sahte_ornek.jpg` dosyasını uygulamaya yükle ve `Analiz Et` düğmesine tıkla.
  2. Sağ paneldeki `Sahtecilik Tespiti (SIFT / ORB)` kartını ve sol paneldeki çizimleri incele.
  3. Temiz örnek `kutular.jpg` ile sonucu karşılaştır.
- **Beklenen Sonuç:**
  - `sahte_ornek.jpg` için SIFT ve ORB yöntemlerinde yüksek sayıda tutarlı eşleşme tespit edilir, kart rozeti `Şüpheli` olur ve kopyalanan bölgeler arası eşleşme çizgileri görüntü üzerine çizilir.
  - `kutular.jpg` için `Temiz` sonucu gösterilir.
- **Gerçekleşen Sonuç:**
  - `sahte_ornek.jpg` için **Sahtecilik Tespiti (SIFT / ORB)** kartı `Şüpheli` olarak işaretlendi: `SIFT: Kopyala-yapıştır şüphesi var (140 tutarlı eşleşme). (anahtar nokta 4434, tutarlı eşleşme 140)` ve `ORB: Kopyala-yapıştır şüphesi var (54 tutarlı eşleşme). (anahtar nokta 3000, tutarlı eşleşme 54)`. Kopyalanan yüz bölgesi sarı çizgilerle orijinal yüzle birleştirildi.
  - `kutular.jpg` üzerinde ise SIFT (2 tutarlı eşleşme) ve ORB (0 tutarlı eşleşme) ile `Temiz` sonucu alındı.
- **Ekran Görüntüsü:** Ek-3 (`screenshots/tc03_sahte_ornek_sift_orb.png`)
- **Durum:** **GEÇTİ**

---

### TC-04: AI ile Görüntü Sahteciliği Tespiti (CNN + ResNet18)
- **İlgili Kullanıcı Hikayesi:** US-3
- **Öncelik:** Yüksek
- **Ön Koşullar:** `models/cnn.pt` ve `models/resnet18.pt` eğitilmiş model dosyaları mevcut olmalıdır.
- **Test Verisi:**
  - AI üretimi yüz: `data/test/fake/fake_00003.jpg` (`256x256`, `24 KB`)
  - Gerçek yüz: `data/test/real/real_00002.jpg` (`256x256`, `23 KB`)
- **Test Adımları:**
  1. `fake_00003.jpg` dosyasını yükle ve `Analiz Et` düğmesine bas.
  2. Sağ paneldeki `AI Üretimi Tespiti (CNN + ResNet18)` kartında her iki modelin olasılık değerlerini ve genel durumu incele.
  3. Aynı işlemi gerçek yüz görseli `real_00002.jpg` ile tekrarla.
- **Beklenen Sonuç:**
  - İki farklı algoritma (**CNN (sıfırdan eğitilmiş)** ve **ResNet18 (transfer learning)**) ayrı ayrı olasılık üretir.
  - `fake_00003.jpg` için ortalama olasılık >= %50 ve kart rozeti `Şüpheli` olur; `real_00002.jpg` için ortalama olasılık < %50 ve kart rozeti `Temiz` olur.
- **Gerçekleşen Sonuç:**
  - `fake_00003.jpg` -> `Şüpheli`: `AI üretimi şüphesi yüksek (ortalama olasılık %68).` (`CNN: AI olasılığı %42 -> gerçek`, `ResNet18: AI olasılığı %93 -> AI üretimi`, `Yüz kırpılarak analiz edildi.`).
  - `real_00002.jpg` -> `Temiz`: `Gerçek görüntü olarak değerlendirildi (AI olasılığı %37).` (`CNN: AI olasılığı %70 -> AI üretimi`, `ResNet18: AI olasılığı %4 -> gerçek`).
- **Ekran Görüntüleri:** Ek-4 (`screenshots/tc04_ai_fake_00003.png`), Ek-6 (`screenshots/tc06_tc08_real_00002_overlay_kapali.png`)
- **Durum:** **GEÇTİ**

---

### TC-05: Dosya Yapısında AI Etiketi / Metadata İncelemesi
- **İlgili Kullanıcı Hikayesi:** US-4
- **Öncelik:** Yüksek
- **Ön Koşullar:** Uygulama açık durumda olmalıdır.
- **Test Verisi:**
  - AI etiketli görsel: `ai_etiketli.png` (`256x256`, `1 KB`)
  - AI etiketi içermeyen görsel: `kutular.jpg` (`1280x720`, `258 KB`)
- **Test Adımları:**
  1. `ai_etiketli.png` dosyasını yükle ve `Analiz Et` düğmesine tıkla.
  2. `Metadata / AI Etiketi` kartını incele.
  3. `kutular.jpg` ile sonucu karşılaştır.
- **Beklenen Sonuç:**
  - `ai_etiketli.png` için `Dosya yapısında AI izi bulundu.` özeti, tespit edilen bulgular listelenir ve kart rozeti `Şüpheli` olur.
  - `kutular.jpg` için `Temiz` rozeti gösterilir.
- **Gerçekleşen Sonuç:**
  - `ai_etiketli.png` -> `Metadata / AI Etiketi` kartı `Şüpheli` olarak görüntülendi: `Dosya yapısında AI izi bulundu. PNG metin bloğu 'parameters' mevcut (AI görüntü üreticilerinin kullandığı alan)` ve `'info:parameters' alanında 'stable diffusion' ifadesi geçiyor`.
  - `kutular.jpg` -> `Temiz`: `Dosya yapısında AI izi bulunamadı (bu, görüntünün AI üretimi olmadığını kanıtlamaz).`
- **Ekran Görüntüsü:** Ek-5 (`screenshots/tc05_metadata_ai_etiketli.png`)
- **Durum:** **GEÇTİ**

---

### TC-06: Görüntüdeki Kişi Sayısının Tespiti (YOLOv8)
- **İlgili Kullanıcı Hikayesi:** US-5
- **Öncelik:** Yüksek
- **Ön Koşullar:** `yolov8n.pt` ağırlık dosyası mevcut olmalıdır.
- **Test Verisi:**
  - Tek kişili görsel: `data/test/real/real_00002.jpg`
  - Çok kişili grup fotoğrafı: `photo_2025-11-14_23-27-07 (2).jpg` (`1280x720`, `124 KB`)
- **Test Adımları:**
  1. Tek kişili (`real_00002.jpg`) ve çok kişili (`photo_2025-11-14_23-27-07 (2).jpg`) görselleri sırayla yükleyip `Analiz Et` düğmesine bas.
  2. `Kişi Sayısı` kartını ve görüntü üzerindeki yeşil kişi çerçevelerini incele.
- **Beklenen Sonuç:**
  - `Kişi Sayısı` kartında görüntüdeki gerçek kişi sayısı doğru raporlanır ve her kişi yeşil dikdörtgen (`Kisi 1`, `Kisi 2`, ...) ile işaretlenir.
- **Gerçekleşen Sonuç:**
  - `real_00002.jpg` -> `Görüntüde 1 kişi tespit edildi.`
  - `photo_2025-11-14_23-27-07 (2).jpg` -> `Görüntüde 4 kişi tespit edildi.` ve görüntü üzerinde 4 kişi ayrı ayrı `Kisi 1`, `Kisi 2`, `Kisi 3`, `Kisi 4` yeşil çerçeveleriyle işaretlendi.
- **Ekran Görüntüleri:** Ek-6 (`screenshots/tc06_tc08_real_00002_overlay_kapali.png`), Ek-7 (`screenshots/tc06_tc07_tc08_coklu_kisi_overlay_acik.png`)
- **Durum:** **GEÇTİ**

---

### TC-07: Görüntüdeki Kişilerin Yaş Aralıklarının Tespiti (YuNet + ViT)
- **İlgili Kullanıcı Hikayesi:** US-6
- **Öncelik:** Yüksek
- **Ön Koşullar:** `models/face_detection_yunet_2023mar.onnx` ve ViT yaş modeli (`nateraw/vit-age-classifier`) hazır olmalıdır.
- **Test Verisi:**
  - Tek kişili görsel: `real_00002.jpg`
  - Çok kişili görsel: `photo_2025-11-14_23-27-07 (2).jpg`
  - Yüz içermeyen görsel: `Merry Christmas GIF by LINE FRIENDS.gif`
- **Test Adımları:**
  1. `real_00002.jpg` ve `photo_2025-11-14_23-27-07 (2).jpg` dosyalarını yükleyip `Analiz Et` düğmesine tıkla.
  2. `Yaş Tahmini` kartındaki yaş aralıklarını, güven oranlarını ve görüntü üzerindeki mavi yüz kutularını kontrol et.
  3. Yüz içermeyen GIF görselindeki mesajı kontrol et.
- **Beklenen Sonuç:**
  - Yüz bulunan görsellerde her yüz soldan sağa sıralanarak mavi kutu + yaş etiketiyle gösterilir ve kartta yaş aralığı + model güveni listelenir.
  - Yüz olmayan görselde `Görüntüde yaşı tahmin edilebilecek net bir yüz bulunamadı.` mesajı gösterilir.
- **Gerçekleşen Sonuç:**
  - `real_00002.jpg` -> `1 yüz için yaş aralığı tahmin edildi: 20-29` (`Yüz 1: 20-29 yaş (model güveni %77)`).
  - `photo_2025-11-14_23-27-07 (2).jpg` -> `4 yüz için yaş aralığı tahmin edildi: 20-29, 30-39, 20-29, 20-29` (`Yüz 1: %53`, `Yüz 2: %51`, `Yüz 3: %66`, `Yüz 4: %77`), görüntü üzerinde 4 mavi yüz çerçevesi ve yaş etiketi doğru çizildi.
  - Yüz olmayan GIF görselinde beklenen uyarı mesajı gösterildi.
- **Ekran Görüntüleri:** Ek-1c (`screenshots/tc01_gif_merry_christmas.png`), Ek-7 (`screenshots/tc06_tc07_tc08_coklu_kisi_overlay_acik.png`)
- **Durum:** **GEÇTİ**

---

### TC-08: Tam Arayüz Akışı, İlerleme Çubuğu ve Overlay Kontrolü (Entegrasyon)
- **İlgili Kullanıcı Hikayesi:** Genel Sistem / UI-UX
- **Öncelik:** Orta
- **Ön Koşullar:** Uygulama `python app.py` ile başlatılmış olmalıdır.
- **Test Verisi:** `real_00002.jpg` ve `photo_2025-11-14_23-27-07 (2).jpg`
- **Test Adımları:**
  1. Görüntüyü yükle ve `Analiz Et` düğmesine tıkla.
  2. Analiz tamamlandığında sağ panelde 6 kartın listelendiğini ve durum çubuğunda `Analiz tamamlandı` yazdığını doğrula.
  3. `Sonuçları görüntü üzerinde göster` onay kutusunu kapatarak ham görüntüyü, tekrar açarak çizimli (`annotated`) görüntüyü kontrol et.
- **Beklenen Sonuç:**
  - Tüm analiz kartları eksiksiz oluşur; onay kutusu kapalıyken orijinal görüntü, açıkken kutu/etiket/çizim eklenmiş görüntü gösterilir.
- **Gerçekleşen Sonuç:**
  - `real_00002.jpg` üzerinde onay kutusu kapatıldığında sol panelde çizimsiz orijinal görüntü, `photo_2025-11-14_23-27-07 (2).jpg` üzerinde onay kutusu açıkken kişi ve yüz etiketli görüntü sorunsuz görüntülendi; her iki durumda da sağ paneldeki 6 kart tam olarak oluşturuldu.
  - `tests/test_ui_smoke.py` ve `tests/test_analysis_service.py` testleri **PASSED**.
- **Ekran Görüntüleri:** Ek-6 (`screenshots/tc06_tc08_real_00002_overlay_kapali.png`), Ek-7 (`screenshots/tc06_tc07_tc08_coklu_kisi_overlay_acik.png`)
- **Durum:** **GEÇTİ**

---

## 5. Otomatik Birim ve Entegrasyon Test Özeti (`pytest`)

`.\venv\Scripts\python.exe -m pytest -v` komutu ile çalıştırılan tüm otomatik testlerin sonucu:
- **Toplam Test Sayısı:** 62
- **Geçen (PASSED):** 62
- **Kalan (FAILED):** 0
- **Test Dosyaları:** `test_image_loader.py`, `test_metadata_analyzer.py`, `test_forgery_analyzer.py`, `test_ai_detector.py`, `test_person_counter.py`, `test_age_estimator.py`, `test_analysis_service.py`, `test_annotator.py`, `test_presenter.py`, `test_dataset_prep.py`, `test_training_metrics.py`, `test_ui_smoke.py`.

---

## 6. Ekler — Manuel Test Ekran Görüntüleri

### Ek-1a (TC-01): JPEG Dosya Yükleme ve Analiz (`kutular.jpg`)
![TC-01 JPEG Yükleme](screenshots/tc01_jpeg_kutular.png)

### Ek-1b (TC-01): PNG Dosya Yükleme ve Analiz (`ai_etiketli.png`)
![TC-01 PNG Yükleme](screenshots/tc01_png_ai_etiketli.png)

### Ek-1c (TC-01 / TC-07): GIF Dosya Yükleme ve Yüzsüz Görsel Mesajı
![TC-01 GIF Yükleme](screenshots/tc01_gif_merry_christmas.png)

### Ek-2 (TC-02): Bozuk Dosya Yükleme Hata Uyarısı (`bozuk.jpg`)
![TC-02 Bozuk Dosya Uyarısı](screenshots/tc02_bozuk_jpg_uyari.png)

### Ek-3 (TC-03): SIFT ve ORB Kopyala-Yapıştır Sahtecilik Tespiti (`sahte_ornek.jpg`)
![TC-03 Sahtecilik Tespiti](screenshots/tc03_sahte_ornek_sift_orb.png)

### Ek-4 (TC-04): AI Üretimi Görüntü Tespiti — CNN + ResNet18 (`fake_00003.jpg`)
![TC-04 AI Üretimi Tespiti](screenshots/tc04_ai_fake_00003.png)

### Ek-5 (TC-05): Dosya Yapısı / Metadata AI Etiketi Tespiti (`ai_etiketli.png`)
![TC-05 Metadata AI Etiketi](screenshots/tc05_metadata_ai_etiketli.png)

### Ek-6 (TC-04 / TC-06 / TC-08): Gerçek Yüz Analizi ve Overlay Kapalı Görünüm (`real_00002.jpg`)
![TC-06 ve TC-08 Overlay Kapalı](screenshots/tc06_tc08_real_00002_overlay_kapali.png)

### Ek-7 (TC-06 / TC-07 / TC-08): Çoklu Kişi Sayımı, Yaş Tahmini ve Overlay Açık Görünüm
![TC-06 TC-07 TC-08 Çoklu Kişi ve Yaş Tahmini](screenshots/tc06_tc07_tc08_coklu_kisi_overlay_acik.png)
