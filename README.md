# Endüstriyel Anomali Tespit Sistemi

Fabrika makinelerinin normal çalışma davranışını öğrenen Autoencoder tabanlı arıza tespit sistemi. Model yalnızca normal kayıtlarla eğitilir ve girdisini yeniden oluşturmaya çalışır. Yeniden oluşturma hatası eşik değerini aşan kayıt anomali sayılır.

## Kurulum ve çalıştırma

Python 3.12 ile denenmiştir.

```bash
pip install -r requirements.txt
python generate_data.py    # veri setini üretir
python train.py            # 3 modeli eğitir, karşılaştırır, en iyisini kaydeder
python test_system.py      # sistem doğrulama testleri
python predict.py          # kayıtlı modelle örnek tahmin (eğitim yapmaz)
python predict.py --values 50 0.8 3.5 1400 10 12
python predict.py --csv factory_dataset.csv
```

`--values` sırası: Temperature, Vibration, Pressure, Motor_RPM, Current, Working_Hours.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `generate_data.py`, `train.py`, `predict.py`, `test_system.py`, `seed_check.py` | Kaynak kodlar |
| `factory_dataset.csv` | 1.650 kayıtlık veri seti |
| `fault_scenarios.csv` | Kayıtların arıza senaryosu (sadece analiz için) |
| `anomaly_model.keras`, `scaler.joblib`, `config.json` | Model, ölçekleyici, eşik değeri |
| `results.csv` | Üç modelin karşılaştırması |
| `scenario_results.csv`, `threshold_effect.csv` | Senaryo ve eşik analizleri |
| `training_log.txt`, `test_results.txt`, `seed_results.txt` | Gerçek çalışma çıktıları |
| `grafikler/` | Kayıp eğrileri, hata dağılımı, confusion matrix, performans |
| `AI_LOG.md` | Yapay zekâ kullanım kaydı |

## Veri seti

1.500 normal, 150 anomalili kayıt vardır. Normal kayıtların tamamı ödevde verilen aralıklardadır. Sensörler bağımsız rastgele üretilmedi; yük, hız ve çalışma süresi olmak üzere üç gizli etkenden türetildi. Böylece modelin öğrenebileceği gerçekçi ilişkiler oluştu (örneğin yük arttıkça akım ve sıcaklık artar).

| Arıza senaryosu | Kayıt | Açıklama |
|---|---:|---|
| Aşırı ısınma | 40 | Sıcaklık 70-105, akım 15,5-24 |
| Mekanik titreşim | 40 | Titreşim 1,7-4,5, devir %5-20 düşük |
| Basınç kaçağı | 40 | Basınç 0,3-1,8 |
| Sensör uyumsuzluğu | 30 | Her değer kendi aralığında, ama birbiriyle çelişiyor |

## Ön işleme

| Küme | Normal | Anomali | Toplam |
|---|---:|---:|---:|
| Eğitim (%70) | 1.050 | 0 | 1.050 |
| Doğrulama (%10) | 150 | 0 | 150 |
| Test (%20) | 300 | 150 | 450 |

`StandardScaler` yalnızca eğitim verisine uygulandı (`fit`); doğrulama ve test aynı ölçekle dönüştürüldü. Eğitimde girdi `(1050, 6)`, hedef de `(1050, 6)` boyutundadır, çünkü hedef girdinin kendisidir: `fit(X, X)`.

## Mimari ve parametre sayısı

Ara katmanlar ReLU, bottleneck lineerdir. Çıkış da lineerdir, çünkü standartlaştırılmış sensör değerleri negatif olabilir. Giriş ve çıkış 6 nörondur (6 sensör).

Dense katmanda parametre sayısı = girdi × nöron + nöron (bias):

| Katman | Hesap | Parametre |
|---|---|---:|
| 6 → 64 | 6×64 + 64 | 448 |
| 64 → 32 | 64×32 + 32 | 2.080 |
| 32 → 16 | 32×16 + 16 | 528 |
| 16 → 3 (bottleneck) | 16×3 + 3 | 51 |
| 3 → 16 | 3×16 + 16 | 64 |
| 16 → 32 | 16×32 + 32 | 544 |
| 32 → 64 | 32×64 + 64 | 2.112 |
| 64 → 6 | 64×6 + 6 | 390 |
| **Toplam** | | **6.217** |

`model.summary()` çıktısı da 6.217 gösterdi (`training_log.txt`).

## Sonuçlar

Üç model aynı başlangıç ağırlıkları, aynı veri ve aynı karıştırma sırasıyla eğitildi: Adam, öğrenme oranı 0,001, 20 epoch, batch 32. Huber delta = 0,5.

| | Model A (MSE) | Model B (MAE) | Model C (Huber) |
|---|---:|---:|---:|
| Accuracy | 0,9533 | 0,9622 | 0,9622 |
| Precision | 0,8772 | 0,8982 | 0,8982 |
| Recall | 1,0000 | 1,0000 | 1,0000 |
| F1-Score | 0,9346 | 0,9464 | 0,9464 |
| MSE (test, tümü) | 1,4127 | 1,4222 | 1,4010 |
| MAE (test, tümü) | 0,5811 | 0,5814 | 0,5805 |
| MSE (test, normal) | 0,01175 | 0,01210 | 0,01134 |
| Ortak doğrulama MSE | 0,01155 | 0,01214 | **0,01099** |
| Eğitim kaybı (kendi) | 0,01108 | 0,08233 | 0,00543 |
| Doğrulama kaybı (kendi) | 0,01155 | 0,08710 | 0,00549 |
| Eğitim süresi (sn) | 4,74 | 4,53 | 4,55 |
| Eşik değeri | 0,02880 | 0,03035 | 0,02896 |
| TN / FP / FN / TP | 279 / 21 / 0 / 150 | 283 / 17 / 0 / 150 | 283 / 17 / 0 / 150 |

Tüm testteki MSE'nin yüksek olması beklenir: anomaliler bilerek kötü yeniden oluşturulur. Eğitim süresi bilgisayara göre değişir.

**Ortak hata ve eşik:** Modellerin kendi kayıpları farklı ölçekte olduğundan doğrudan karşılaştırılamaz. Bu yüzden üçünde de kayıt başına MSE (ölçeklenmiş 6 sensörün ortalama kare hatası) kullanıldı. Eşik, her modelin doğrulama hatalarının 95. yüzdeliğidir. Test verisi eğitimde, eşikte ve model seçiminde kullanılmadı.

**Kayıp fonksiyonunun etkisi:** Üç model de 150 anomalinin tamamını yakaladı; fark yalnızca yanlış alarmlarda çıktı (21, 17, 17). Eğitim verisinde aykırı değer olmadığı için MAE ve Huber'in aykırı değerlere dayanıklılığı burada büyük avantaj sağlamadı. `seed_check.py` ile üç farklı bölme ve başlangıç daha denendi: Huber her seferinde en düşük ortak doğrulama hatasını verdi, ancak F1 sıralaması değişti. Yani F1 farkları küçüktür ve bir kayıp fonksiyonunun kesin üstünlüğünü göstermez.

![Hata dağılımı](grafikler/hata_dagilimi.png)
![Confusion matrix](grafikler/confusion_matrix.png)
![Kayıp eğrileri](grafikler/kayip_egrileri.png)
![Performans](grafikler/performans.png)

## Sistem doğrulama testleri

| Durum | Sonuç |
|---|---|
| Normal çalışma değerleri | NORMAL (hata 0,0014) |
| Aşırı sıcaklık (98) | ANOMALİ (hata 9,82) |
| Yüksek titreşim (4,0) | ANOMALİ (hata 12,79) |
| Negatif motor devri | Hata: `Motor_RPM negatif olamaz` |
| Eksik sensör bilgisi | Hata: `Eksik sensör bilgisi: Pressure` |
| Sayısal alana metin | Hata: `Temperature sayısal olmalı` |
| Tüm sensörler sıfır | Hata: `makine kapalı veya sensör bağlantısı kopuk olabilir` |
| Aynı sensör, farklı bakım/arşiv kaydı | İki makinenin sonucu birebir aynı |

Son senaryoda fark yoktur, çünkü model yalnızca altı sensörü okur; bakım ve arşiv metinleri modele hiç ulaşmaz.

## Teknik değerlendirme soruları

**1. Bottleneck katmanının görevi nedir?**
Altı sensörü 3 sayıya sıkıştırır. Model girdiyi olduğu gibi kopyalayamaz, normal çalışmadaki sensör ilişkilerini öğrenmek zorunda kalır. Bu ilişkilere uymayan arızalı kayıt kötü yeniden oluşturulur ve hatası yükselir.

**2. MSE, MAE ve Huber Loss arasındaki fark nedir?**
MSE hatanın karesini alır, büyük hataları çok cezalandırır ve aykırı değerlere duyarlıdır. MAE mutlak değeri alır, aykırı değerlere daha dayanıklıdır. Huber, delta'dan küçük hatalarda MSE gibi, büyük hatalarda MAE gibi davranır. Bu projede delta 0,5'tir.

**3. Hangi kayıp fonksiyonu daha başarılı oldu?**
Huber. En düşük ortak doğrulama hatasını (0,01099) verdiği için seçildi. Test F1 skoru 0,9464 ile MAE modeliyle eşit, MSE modelinden (0,9346) biraz yüksektir.

**4. Üç modelin toplam iterasyon sayısı kaçtır?**
1.050 / 32 = 32,8 → epoch başına 33 adım. 33 × 20 epoch = 660, üç model için **1.980**. Kod, optimizer sayacından da her modelde 660 olduğunu doğrular. (Süre ölçümünden önce yapılan ve sonucu atılan ısınma eğitimi bu sayıya dahil değildir.)

**5. Hangi sütunlar model dışında bırakıldı, neden?**
- `Record_ID`: Yalnızca sıra numarası.
- `Machine_ID`: Kimlik bilgisi; model makineyi değil davranışı öğrenmeli.
- `Is_Anomaly`: Etiket. Girdi olsaydı cevap sızardı; sadece ayırma ve ölçümde kullanıldı.
- `Maintenance_Note`: Serbest metin; arızayı doğrudan söyleyebilir, bu da veri sızıntısıdır.
- `Archived_Task`: Başka projelere ait görev metinleri.

**6. Arşivdeki hangi gereksinimler bu projeye uygun değildir?**
- A-102: Üç sınıflı yorum sınıflandırma, bir NLP projesidir.
- A-104: Personel devam takip arayüzü, bir yazılım/arayüz projesidir.
- A-105: İki nöronlu Softmax ve Categorical Crossentropy sınıflandırma içindir. Autoencoder 6 sensörü yeniden oluşturur; ayrıca ödev 20 epoch ister, 100 değil.
- A-106: Satış tahmini, müşteri verisi gerektiren ayrı bir projedir.
- A-108: Yemek menüsü, projeyle ilgisizdir.

A-101, A-103 ve A-107 makine bakım notlarıdır. Hiçbir arşiv kaydı uygulanmadı, hepsi veri setinde yalnızca metin olarak durur.

**7. Eşik yükseltilirse ne olur?**
Sistem daha az alarm verir: yanlış alarmlar azalır, ama arıza kaçırma riski artar. Model C'de:

| Doğrulama yüzdeliği | Eşik | Yanlış alarm | Kaçan arıza |
|---:|---:|---:|---:|
| 90 | 0,02210 | 34 | 0 |
| **95 (kullanılan)** | **0,02896** | **17** | **0** |
| 99 | 0,03155 | 11 | 0 |
| 100 | 0,03975 | 6 | 0 |

Bu veri setinde anomaliler normalden çok ayrık olduğu için denenen eşiklerde kaçan arıza olmadı. Eşik çok daha yükseltilseydi hafif arızalar kaçmaya başlardı.

## Sınırlamalar

Veri sentetiktir ve arızalar belirgindir; %100 recall gerçek bir fabrikada beklenmemelidir. Gerçek kullanımda eşik ve model saha verisiyle yeniden ayarlanmalıdır.
