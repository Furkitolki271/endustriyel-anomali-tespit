# Yapay Zekâ Kullanım Kaydı

## Kullanılan araçlar

- **Claude Code (Claude Opus):** Ödevin incelenmesi, kodların, README'nin ve bu kaydın ilk hâlinin yazılması, kodların çalıştırılması ve test edilmesi.
- **Codex:** Yazılan kodların bağımsız, salt okunur incelemesi.

Verilen görev özetle şuydu: "Ödev raporundaki maddelere göre, arşiv kayıtlarındaki tuzakları da ele alarak projeyi hazırla."

## Alınan kararlar

- Arşivdeki A-102, A-104, A-105, A-106 ve A-108 kayıtları başka projelere ait görevlerdir. Talimat olarak uygulanmadı, yalnızca veri setine metin olarak yazıldı.
- Sensörler bağımsız rastgele yerine birbirine bağlı üretildi; aksi hâlde 3 nöronlu bottleneck'in öğreneceği bir yapı olmazdı.
- Değerleri aralık içinde kalan "sensör uyumsuzluğu" senaryosu eklendi. Böylece sistemin basit bir alt/üst sınır kontrolünden fazlasını yaptığı sınandı.
- Modeller kendi kayıplarıyla değil, ortak MSE ile karşılaştırıldı. Seçim test skoruna göre değil doğrulama hatasına göre yapıldı.

## Karşılaşılan sorunlar ve düzenlemeler

| Sorun | Çözüm |
|---|---|
| TensorFlow 2.22.1, NumPy 2.4 ile açılmadı (`_tf_api_names` hatası) | NumPy 2.3.5'e indirildi, sürümler `requirements.txt` dosyasında sabitlendi |
| Çok büyük değer (1e30) girilince hata mesajıyla birlikte taşma uyarısı çıkıyordu | Hata hesabında taşma kontrollü ele alındı |
| Codex incelemesi: sözlük olmayan kayıt (`None`) programı çökertiyordu | `validate_record` içine tür kontrolü ve ek bir test eklendi |
| Veri üretme kodu dosyaları çalıştırılan klasöre yazıyordu | Dosya yolları proje klasörüne sabitlendi |
| Performans grafiğinde lejant çubukları kapatıyordu | Lejant grafiğin altına alındı |
| İlk eğitilen modelin süresine TensorFlow'un hazırlık süresi eklenebilirdi | Ölçümden önce, sonucu atılan bir ısınma eğitimi yapılıyor |

## Doğrulama yöntemleri

- Kayıt sayıları (1.500 / 150) ve normal değer aralıkları kod içinde `assert` ile denetlendi.
- Eğitim ve doğrulama kümelerinde anomali bulunmadığı denetlendi.
- Parametre sayısı elle hesaplandı (6.217) ve `model.summary()` ile karşılaştırıldı.
- İterasyon sayısı (model başına 660) optimizer sayacıyla karşılaştırıldı.
- Kaydedilen model yeniden yüklendi, 450 test kaydının tahmini kaydetme öncesiyle eşleşti.
- Ödevdeki 8 senaryo `test_system.py` ile çalıştırıldı (`test_results.txt`).
- Sonuçların şansa bağlı olup olmadığı üç farklı seed ile denendi (`seed_results.txt`). Huber hep en düşük doğrulama hatasını verdi, ama F1 sıralaması değişti; README'deki yorum buna göre yazıldı.
- Veri üretiminin aynı seed ile birebir aynı dosyayı verdiği kontrol edildi.

## Öğrencinin kendi kontrolleri ve düzenlemeleri

`test_system.py` dosyasını kendi bilgisayarımda çalıştırdım, 10 testin 10'u da geçti. Çıktıda gördüklerim:

- Normal değerlerin hatası 0,0014 ile eşiğin (0,0290) altında kaldı. Aşırı sıcaklık (9,8170) ve yüksek titreşim (12,7916) eşiği çok aştı ve anomali sayıldı.
- Negatif devir, eksik sensör, metin girişi ve tüm sensörlerin sıfır olması durumlarında program çökmedi, açıklayıcı hata mesajı verdi.
- Sensörleri aynı, bakım ve arşiv kayıtları farklı olan iki makine aynı sonucu aldı. Bu, metinlerin tahmini etkilemediğini gösteriyor.
