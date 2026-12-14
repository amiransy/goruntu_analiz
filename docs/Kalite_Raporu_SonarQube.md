# Yazılım Kalitesi Analiz Raporu (SonarQube)

| Alan | Bilgi |
|---|---|
| **Proje Adı** | Görüntü İşleme Yaş Tahmini ve Görsel Doğrulama |
| **Proje Anahtarı** | `goruntu_analiz` |
| **Hazırlayan** | Amiran İsayev (212802085) |
| **Araç** | SonarQube Community Build `v26.12.0.136340` + SonarScanner CLI `8.5.0.16571` |
| **Analiz Tarihi** | 14.12.2026 |

## Özet Kalite Metrikleri

| Metrik | Sonuç | Değerlendirme |
|---|---|---|
| **Quality Gate** | **Passed (OK)** | Geçti |
| **Security (Güvenlik)** | **0** açık (`A`) | Sorun yok |
| **Reliability (Güvenilirlik / Bugs)** | **0** hata (`A`) | Sorun yok |
| **Maintainability (Code Smells)** | **0** koku (`A`) | Sorun yok |
| **Security Hotspots** | **0** | Sorun yok |
| **Test Coverage (Kapsama)** | **%68.5** | `pytest --cov=src` (`62/62` test geçti) |
| **Duplications (Kod Tekrarı)** | **%0.0** | Kod tekrarı bulunamadı |
| **Lines of Code (`ncloc`)** | **1029** | Python (40 dosya analiz edildi) |

## SonarQube Ana Sayfa Analiz Ekran Çıktısı

![SonarQube Overview](screenshots/sonarqube_projects_overview.png)
