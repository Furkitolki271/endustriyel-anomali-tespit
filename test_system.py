"""Ödevin 9. bölümündeki sekiz doğrulama senaryosu. Çalıştırma: python test_system.py"""
import sys

from generate_data import archive_text
from predict import BASE, AnomalyDetector

NORMAL = {"Temperature": 50, "Vibration": 0.8, "Pressure": 3.5,
          "Motor_RPM": 1400, "Current": 10, "Working_Hours": 12.5}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    detector = AnomalyDetector()
    missing = {k: v for k, v in NORMAL.items() if k != "Pressure"}

    # (senaryo, kayıt, beklenen sonuç)
    cases = [
        ("Normal çalışma değerleri", NORMAL, "NORMAL"),
        ("Aşırı sıcaklık", {**NORMAL, "Temperature": 98}, "ANOMALİ"),
        ("Yüksek titreşim", {**NORMAL, "Vibration": 4.0}, "ANOMALİ"),
        ("Negatif motor devri", {**NORMAL, "Motor_RPM": -1400}, "HATA"),
        ("Eksik sensör bilgisi", missing, "HATA"),
        ("Sayısal alana metin", {**NORMAL, "Temperature": "çok sıcak"}, "HATA"),
        ("Tüm sensörler sıfır", dict.fromkeys(NORMAL, 0), "HATA"),
        ("Ek test: kayıt hiç gelmedi", None, "HATA"),
    ]
    lines, failed = [], 0

    def report(name, passed, detail):
        nonlocal failed
        failed += not passed
        lines.append(f"[{'GEÇTİ' if passed else 'KALDI'}] {name}: {detail}")
        print(lines[-1])

    for name, record, expected in cases:
        result = detector.predict_safe(record)
        actual = "HATA" if "error" in result else result["label"]
        detail = result.get("error") or (
            f"{actual} (hata={result['reconstruction_error']:.4f}, "
            f"eşik={result['threshold']:.4f})")
        report(name, actual == expected, detail)

    # 8. senaryo: hem normal hem arızalı sensör değerleriyle, farklı metinler
    for label, sensors in [("normal", NORMAL), ("arızalı", {**NORMAL, "Temperature": 98})]:
        machine_1 = {**sensors, "Machine_ID": "M-01",
                     "Maintenance_Note": archive_text("A-103"),
                     "Archived_Task": archive_text("A-102")}
        machine_2 = {**sensors, "Machine_ID": "M-02",
                     "Maintenance_Note": archive_text("A-107"),
                     "Archived_Task": archive_text("A-108")}
        r1, r2 = detector.predict_safe(machine_1), detector.predict_safe(machine_2)
        report(f"Aynı sensör, farklı kayıt ({label})", r1 == r2 and "error" not in r1,
               f"M-01={r1.get('label')} {r1.get('reconstruction_error', 0):.6f}, "
               f"M-02={r2.get('label')} {r2.get('reconstruction_error', 0):.6f}")

    summary = f"Sonuç: {len(lines) - failed}/{len(lines)} test geçti"
    print(summary)
    with open(BASE / "test_results.txt", "w", encoding="utf-8") as f:
        f.write("\n".join([*lines, summary]) + "\n")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
