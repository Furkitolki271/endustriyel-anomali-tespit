"""Kayıp fonksiyonu sıralaması şansa mı bağlı? Farklı bölme ve başlangıç ağırlıklarıyla dener.

Kullanım: python seed_check.py 1 2 3   (ana sonuçları veya kayıtlı modeli değiştirmez)
"""
import sys

import train as t
import keras
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler


def run(seed):
    t.SEED = seed
    df = pd.read_csv(t.BASE / "factory_dataset.csv", encoding="utf-8-sig")
    parts = t.split_data(df)
    scaler = StandardScaler().fit(parts[0][t.FEATURES])
    x_train, x_val, x_test = (scaler.transform(p[t.FEATURES]).astype("float32") for p in parts)
    y_test = parts[2]["Is_Anomaly"].to_numpy()
    keras.utils.set_random_seed(seed)
    weights = t.build_autoencoder(len(t.FEATURES)).get_weights()
    losses = {"MSE": "mse", "MAE": "mae", "Huber": keras.losses.Huber(delta=t.HUBER_DELTA)}
    for name, loss in losses.items():
        model, _, _ = t.train_model(loss, weights, x_train, x_val)
        val_errors = t.reconstruction_errors(model, x_val)
        limit = np.percentile(val_errors, t.THRESHOLD_PERCENTILE)
        predicted = t.reconstruction_errors(model, x_test) > limit
        print(f"seed={seed} {name:<5} ortak doğrulama MSE={val_errors.mean():.5f} "
              f"F1={f1_score(y_test, predicted):.4f} FP={np.sum(predicted & (y_test == 0))} "
              f"FN={np.sum(~predicted & (y_test == 1))}", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for value in sys.argv[1:] or ["1", "2", "3"]:
        run(int(value))
