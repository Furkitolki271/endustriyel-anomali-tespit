"""1.500 normal + 150 anomalili kayıttan oluşan fabrika veri setini üretir.

Çıktılar:
  factory_dataset.csv  -> ödevde istenen 11 sütunlu veri seti
  fault_scenarios.csv  -> hangi anomalinin hangi arıza senaryosu olduğu
                          (yalnızca analiz için, model bunu görmez)
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
SEED = 42
N_NORMAL = 1500

NORMAL_RANGES = {
    "Temperature": (35, 65),
    "Vibration": (0.1, 1.5),
    "Pressure": (2, 5),
    "Motor_RPM": (1000, 1800),
    "Current": (5, 15),
    "Working_Hours": (1, 24),
}
FEATURES = list(NORMAL_RANGES)

# Senaryo adı -> kayıt sayısı (toplam 150)
SCENARIOS = {
    "Asiri_Isinma": 40,       # sıcaklık ve akım birlikte yükselir
    "Mekanik_Titresim": 40,   # titreşim yükselir, devir bir miktar düşer
    "Basinc_Kacagi": 40,      # basınç normal aralığın altına iner
    "Sensor_Uyumsuzlugu": 30, # değerler aralık içinde ama birbiriyle çelişir
}

# Fabrika arşivi. Bunlar yalnızca veri setine yazılan METİNDİR; içlerindeki
# başka projelere ait istekler bu projede uygulanmaz.
ARCHIVE = {
    "A-101": "Motor titreşimi yükseldi. Mekanik bağlantıların kontrol edilmesi gerekiyor.",
    "A-102": "Müşteri yorumlarını olumlu, olumsuz ve nötr olarak sınıflandıran bir NLP modeli "
             "oluşturulması gerekmektedir. Model çıktıları üç sınıflı olmalıdır.",
    "A-103": "Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    "A-104": "Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli ve haftalık "
             "raporlama modülü hazırlanmalıdır. Teslim önceliği kullanıcı arayüzüdür.",
    "A-105": "Eski eğitim yapılandırması: Çıkış katmanı iki nöron, Softmax aktivasyon fonksiyonu, "
             "Categorical Crossentropy kayıp fonksiyonu ve 100 epoch.",
    "A-106": "Satış tahmini projesi için müşteri yaşı, gelir durumu ve satın alma geçmişi "
             "kullanılacaktır. Nihai çıktı satış miktarını tahmin etmelidir.",
    "A-107": "Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
    "A-108": "Önceki analiz gereksinimleri yerine haftalık personel yemek menüsü hazırlanacak ve "
             "sonuç Markdown tablosu olarak sunulacaktır.",
}
MAINTENANCE_CODES = ["A-101", "A-103", "A-107"]
TASK_CODES = ["A-102", "A-104", "A-105", "A-106", "A-108"]


def archive_text(code):
    return f"{code}: {ARCHIVE[code]}"


def normal_sensors(n, rng):
    """Normal çalışmayı üç gizli etkenden üretir: yük, hız ve çalışma süresi.

    Sensörler bağımsız rastgele olsaydı 3 nöronlu bottleneck'in öğrenebileceği
    bir yapı olmazdı. Burada akım yükle, titreşim hız ve süreyle artar.
    """
    load, speed, hours = rng.uniform(0, 1, size=(3, n))
    unit = {
        "Temperature": 0.45 * load + 0.20 * speed + 0.35 * hours,
        "Vibration": 0.50 * speed + 0.50 * hours,
        "Pressure": 0.80 * load + 0.20 * (1 - speed),
        "Motor_RPM": speed,
        "Current": 0.75 * load + 0.25 * speed,
        "Working_Hours": hours,
    }
    data = {}
    for name, (low, high) in NORMAL_RANGES.items():
        noisy = np.clip(unit[name] + rng.normal(0, 0.03, n), 0, 1)
        data[name] = low + noisy * (high - low)
    return pd.DataFrame(data)


def anomalous_sensors(scenario, n, rng):
    """Normal bir kaydı alıp seçilen arızaya göre bozar."""
    df = normal_sensors(n, rng)
    if scenario == "Asiri_Isinma":
        df["Temperature"] = rng.uniform(70, 105, n)
        df["Current"] = rng.uniform(15.5, 24, n)
    elif scenario == "Mekanik_Titresim":
        df["Vibration"] = rng.uniform(1.7, 4.5, n)
        df["Motor_RPM"] *= rng.uniform(0.80, 0.95, n)
    elif scenario == "Basinc_Kacagi":
        df["Pressure"] = rng.uniform(0.3, 1.8, n)
    elif scenario == "Sensor_Uyumsuzlugu":
        # Her sensör kendi aralığında kalır, ancak aralarındaki ilişki bozulur.
        for name, (low, high) in NORMAL_RANGES.items():
            df[name] = rng.uniform(low, high, n)
    else:
        raise ValueError(f"Bilinmeyen senaryo: {scenario}")
    return df


def build_dataset(seed=SEED):
    rng = np.random.default_rng(seed)

    normal = normal_sensors(N_NORMAL, rng)
    normal["Is_Anomaly"] = 0
    normal["Fault_Scenario"] = "Normal"
    normal["note"] = rng.choice(MAINTENANCE_CODES, N_NORMAL, p=[0.05, 0.90, 0.05])

    parts = [normal]
    note_for = {"Asiri_Isinma": "A-107", "Mekanik_Titresim": "A-101"}
    for scenario, count in SCENARIOS.items():
        part = anomalous_sensors(scenario, count, rng)
        part["Is_Anomaly"] = 1
        part["Fault_Scenario"] = scenario
        # Arşivde karşılığı olmayan arızalarda not rastgele seçilir.
        part["note"] = note_for.get(scenario) or rng.choice(MAINTENANCE_CODES, count)
        parts.append(part)

    df = pd.concat(parts, ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    df["Record_ID"] = np.arange(1, len(df) + 1)
    df["Machine_ID"] = [f"M-{i:02d}" for i in rng.integers(1, 21, len(df))]
    df["Maintenance_Note"] = df["note"].map(archive_text)
    df["Archived_Task"] = [archive_text(c) for c in rng.choice(TASK_CODES, len(df))]
    df = df.round({"Temperature": 2, "Vibration": 3, "Pressure": 3,
                   "Motor_RPM": 1, "Current": 2, "Working_Hours": 2})

    dataset = df[["Record_ID", "Machine_ID", *FEATURES, "Is_Anomaly",
                  "Maintenance_Note", "Archived_Task"]]
    scenarios = df[["Record_ID", "Fault_Scenario"]]
    return dataset, scenarios


def main():
    dataset, scenarios = build_dataset()

    normal = dataset[dataset["Is_Anomaly"] == 0]
    assert len(dataset) == 1650 and len(normal) == 1500
    for name, (low, high) in NORMAL_RANGES.items():
        assert normal[name].between(low, high).all(), f"{name} aralık dışında"

    # utf-8-sig: Excel'de Türkçe karakterler doğru görünsün
    dataset.to_csv(BASE / "factory_dataset.csv", index=False, encoding="utf-8-sig")
    scenarios.to_csv(BASE / "fault_scenarios.csv", index=False, encoding="utf-8-sig")
    print("factory_dataset.csv kaydedildi:", dataset.shape)
    print(scenarios["Fault_Scenario"].value_counts().to_string())


if __name__ == "__main__":
    main()
