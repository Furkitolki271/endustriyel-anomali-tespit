"""Kaydedilmiş modelle, yeniden eğitim yapmadan anomali tahmini.

Kullanım:
  python predict.py                      -> örnek kayıtlar
  python predict.py --csv dosya.csv      -> CSV'deki her satır
  python predict.py --values 50 0.8 3.5 1400 10 12
      (sıra: Temperature Vibration Pressure Motor_RPM Current Working_Hours)
"""
import argparse
import json
import math
import numbers
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import joblib
import keras
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
# Bu büyüklükler fiziksel olarak negatif olamaz. Sıcaklık (°C) olabilir.
NON_NEGATIVE = ("Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours")


class SensorInputError(ValueError):
    """Geçersiz sensör girdisi için kontrollü hata."""


def reconstruction_errors(model, x_scaled):
    """Ortak hata yöntemi: ölçeklenmiş uzayda kayıt başına ortalama kare hata."""
    x_scaled = np.asarray(x_scaled, dtype="float32")
    reconstructed = model.predict(x_scaled, verbose=0)
    # Aşırı büyük girdide taşma olursa sonuç inf olur; predict() bunu yakalar.
    with np.errstate(over="ignore", invalid="ignore"):
        return np.mean(np.square(x_scaled - reconstructed), axis=1)


def validate_record(record, features):
    """Kaydı denetler, sensör değerlerini sırayla döndürür.

    Yalnızca `features` okunur; ID, bakım notu ve arşiv metni yok sayılır.
    """
    if not isinstance(record, dict):
        raise SensorInputError("Kayıt, sensör adı -> değer sözlüğü olmalı")
    values = []
    for name in features:
        value = record.get(name)
        if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
            raise SensorInputError(f"Eksik sensör bilgisi: {name}")
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise SensorInputError(f"{name} sayısal olmalı, gelen değer: {value!r}")
        value = float(value)
        if not math.isfinite(value):
            raise SensorInputError(f"{name} sonlu bir sayı olmalı")
        if name in NON_NEGATIVE and value < 0:
            raise SensorInputError(f"{name} negatif olamaz, gelen değer: {value:g}")
        values.append(value)
    if all(v == 0 for v in values):
        raise SensorInputError(
            "Tüm sensör değerleri sıfır: makine kapalı veya sensör bağlantısı kopuk olabilir")
    return values


class AnomalyDetector:
    def __init__(self, folder=BASE):
        folder = Path(folder)
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.features = self.config["features"]
        self.threshold = self.config["threshold"]
        self.scaler = joblib.load(folder / self.config["scaler_file"])
        self.model = keras.models.load_model(folder / self.config["model_file"])

    def predict(self, record):
        values = validate_record(record, self.features)
        scaled = self.scaler.transform(pd.DataFrame([values], columns=self.features))
        error = float(reconstruction_errors(self.model, scaled)[0])
        if not math.isfinite(error):
            raise SensorInputError("Sensör değerleri hesaplanamayacak kadar büyük")
        is_anomaly = error > self.threshold
        return {
            "is_anomaly": is_anomaly,
            "label": "ANOMALİ" if is_anomaly else "NORMAL",
            "reconstruction_error": error,
            "threshold": self.threshold,
        }

    def predict_safe(self, record):
        """Hatalı girdide çökmek yerine {'error': mesaj} döndürür."""
        try:
            return self.predict(record)
        except SensorInputError as exc:
            return {"error": str(exc)}


def parse_number(text):
    """Metni sayıya çevirir; çevrilemiyorsa doğrulama yakalasın diye aynen bırakır."""
    if text is None or str(text).strip() == "":
        return None
    try:
        return float(text)
    except ValueError:
        return text


def show(title, result):
    if "error" in result:
        print(f"{title}: GEÇERSİZ GİRİŞ -> {result['error']}")
    else:
        print(f"{title}: {result['label']} "
              f"(hata={result['reconstruction_error']:.4f}, eşik={result['threshold']:.4f})")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Endüstriyel anomali tahmini")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--csv", help="Tahmin yapılacak CSV dosyası")
    group.add_argument("--values", nargs="+", help="6 sensör değeri")
    args = parser.parse_args()

    detector = AnomalyDetector()
    names = detector.features

    if args.values:
        if len(args.values) != len(names):
            parser.error(f"{len(names)} değer gerekli: {' '.join(names)}")
        show("Girilen kayıt", detector.predict_safe(
            {n: parse_number(v) for n, v in zip(names, args.values)}))
    elif args.csv:
        try:
            table = pd.read_csv(args.csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        except (OSError, ValueError) as exc:
            sys.exit(f"CSV okunamadı: {exc}")
        for number, row in enumerate(table.to_dict("records"), start=1):
            record = {n: parse_number(row.get(n)) for n in names}
            show(f"Satır {number}", detector.predict_safe(record))
    else:
        normal = dict(zip(names, [50, 0.8, 3.5, 1400, 10, 12.5]))
        show("Örnek normal kayıt", detector.predict_safe(normal))
        show("Örnek aşırı sıcaklık", detector.predict_safe({**normal, "Temperature": 98}))


if __name__ == "__main__":
    main()
