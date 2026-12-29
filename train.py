"""Üç autoencoder'ı (MSE, MAE, Huber) eğitir, karşılaştırır ve en iyisini kaydeder."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import json
import math
import sys
import time
from pathlib import Path

import joblib
import keras
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from generate_data import FEATURES
from predict import AnomalyDetector, reconstruction_errors

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
PLOTS = BASE / "grafikler"
SEED = 42
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001
HUBER_DELTA = 0.5
THRESHOLD_PERCENTILE = 95
LAYER_SIZES = [64, 32, 16, 3, 16, 32, 64]

EXCLUDED = {
    "Record_ID": "Yalnızca sıra numarası, makinenin durumu hakkında bilgi taşımaz.",
    "Machine_ID": "Kimlik bilgisi; model makineyi ezberlememeli, davranışı öğrenmeli.",
    "Is_Anomaly": "Etiket. Girdi olursa cevap sızar; sadece ayırma ve ölçümde kullanılır.",
    "Maintenance_Note": "Serbest metin; arızayı ele verebilir (veri sızıntısı), sensör değil.",
    "Archived_Task": "Başka projelerin görev metinleri, mevcut problemle ilgisiz.",
}


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def split_data(df):
    """Normal: %70/%10/%20. Anomaliler sadece teste eklenir."""
    normal = df[df["Is_Anomaly"] == 0]
    anomalies = df[df["Is_Anomaly"] == 1]
    train, rest = train_test_split(normal, train_size=1050, random_state=SEED)
    val, test_normal = train_test_split(rest, train_size=150, random_state=SEED)
    test = pd.concat([test_normal, anomalies]).sample(frac=1, random_state=SEED)
    return train, val, test


def build_autoencoder(n_features):
    model = keras.Sequential(name="autoencoder")
    model.add(keras.Input(shape=(n_features,), name="giris"))
    for i, units in enumerate(LAYER_SIZES):
        if units == 3:
            model.add(keras.layers.Dense(units, activation="linear", name="bottleneck"))
        else:
            side = "encoder" if i < 3 else "decoder"
            model.add(keras.layers.Dense(units, activation="relu", name=f"{side}_{units}"))
    # Girdiler standartlaştırıldığı için negatif olabilir: çıkış lineer.
    model.add(keras.layers.Dense(n_features, activation="linear", name="cikis"))
    return model


def manual_parameter_count(n_features):
    """Dense parametre = girdi x nöron + nöron (bias)."""
    sizes = [n_features, *LAYER_SIZES, n_features]
    total = 0
    for a, b in zip(sizes, sizes[1:]):
        print(f"  {a:>2} -> {b:>2}: {a}x{b} + {b} = {a * b + b}")
        total += a * b + b
    return total


def train_model(loss, initial_weights, x_train, x_val):
    keras.utils.set_random_seed(SEED)  # karıştırma sırası da üç modelde aynı olsun
    model = build_autoencoder(x_train.shape[1])
    model.set_weights(initial_weights)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss=loss)
    start = time.perf_counter()
    history = model.fit(x_train, x_train, validation_data=(x_val, x_val),
                        epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)
    return model, history.history, time.perf_counter() - start


def plot_losses(runs):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (name, run) in zip(axes, runs.items()):
        epochs = range(1, EPOCHS + 1)
        ax.plot(epochs, run["history"]["loss"], label="Eğitim")
        ax.plot(epochs, run["history"]["val_loss"], label="Doğrulama")
        ax.set(title=name, xlabel="Epoch", ylabel="Kendi kayıp değeri")
        ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "kayip_egrileri.png", dpi=140)
    plt.close(fig)


def plot_errors(runs, y_test):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, (name, run) in zip(axes, runs.items()):
        errors = run["test_errors"]
        bins = np.logspace(np.log10(errors.min()), np.log10(errors.max()), 40)
        ax.hist(errors[y_test == 0], bins=bins, alpha=0.65, label="Normal")
        ax.hist(errors[y_test == 1], bins=bins, alpha=0.65, label="Anomali")
        ax.axvline(run["threshold"], color="black", linestyle="--", label="Eşik")
        ax.set(xscale="log", title=name, xlabel="Yeniden oluşturma hatası (log)")
        ax.legend()
    axes[0].set_ylabel("Test kaydı sayısı")
    fig.tight_layout()
    fig.savefig(PLOTS / "hata_dagilimi.png", dpi=140)
    plt.close(fig)


def plot_confusion(runs):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (name, run) in zip(axes, runs.items()):
        cm = run["cm"]
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=15,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set(title=name, xticks=[0, 1], yticks=[0, 1], xlabel="Tahmin", ylabel="Gerçek",
               xticklabels=["Normal", "Anomali"], yticklabels=["Normal", "Anomali"])
    fig.tight_layout()
    fig.savefig(PLOTS / "confusion_matrix.png", dpi=140)
    plt.close(fig)


def plot_metrics(results):
    metrics = ["Accuracy", "Precision", "Recall", "F1_Score"]
    ax = results.set_index("Model")[metrics].T.plot.bar(figsize=(9, 4), rot=0, width=0.75)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set(ylim=(0, 1.1), ylabel="Skor", title="Test performansı")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax.figure.tight_layout()
    ax.figure.savefig(PLOTS / "performans.png", dpi=140)
    plt.close(ax.figure)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    PLOTS.mkdir(exist_ok=True)

    section("VERİ ÖN İŞLEME")
    df = pd.read_csv(BASE / "factory_dataset.csv", encoding="utf-8-sig")
    assert set(df.columns) == set(FEATURES) | set(EXCLUDED)
    print("Modele giren sütunlar:", ", ".join(FEATURES))
    print("Model dışında bırakılanlar:")
    for name, reason in EXCLUDED.items():
        print(f"  - {name}: {reason}")

    train, val, test = split_data(df)
    assert train["Is_Anomaly"].sum() == 0 and val["Is_Anomaly"].sum() == 0
    y_test = test["Is_Anomaly"].to_numpy()

    scaler = StandardScaler().fit(train[FEATURES])  # sadece eğitim verisi
    x_train, x_val, x_test = (scaler.transform(part[FEATURES]).astype("float32")
                              for part in (train, val, test))
    print(f"Eğitim girdisi X: {x_train.shape} | Eğitim hedefi y: {x_train.shape} (y = X)")
    print(f"Doğrulama girdisi X: {x_val.shape} | Doğrulama hedefi y: {x_val.shape} (y = X)")
    print(f"Test: {x_test.shape} -> {np.sum(y_test == 0)} normal + {np.sum(y_test == 1)} anomali")

    section("MİMARİ")
    keras.utils.set_random_seed(SEED)
    base_model = build_autoencoder(len(FEATURES))
    initial_weights = base_model.get_weights()
    base_model.summary()
    manual = manual_parameter_count(len(FEATURES))
    print(f"Elle hesaplanan: {manual} | model.summary(): {base_model.count_params()}")
    assert manual == base_model.count_params()

    section("EĞİTİM")
    steps = math.ceil(len(x_train) / BATCH_SIZE)
    # İlk çalıştırmadaki TensorFlow hazırlık maliyeti Model A'nın süresine yazılmasın.
    train_model("mse", initial_weights, x_train, x_val)

    losses = {
        "Model A (MSE)": "mse",
        "Model B (MAE)": "mae",
        "Model C (Huber)": keras.losses.Huber(delta=HUBER_DELTA),
    }
    runs, rows, threshold_rows = {}, [], []
    for name, loss in losses.items():
        model, history, seconds = train_model(loss, initial_weights, x_train, x_val)
        assert int(model.optimizer.iterations.numpy()) == steps * EPOCHS

        val_errors = reconstruction_errors(model, x_val)
        threshold = float(np.percentile(val_errors, THRESHOLD_PERCENTILE))
        test_errors = reconstruction_errors(model, x_test)
        predicted = (test_errors > threshold).astype(int)
        cm = confusion_matrix(y_test, predicted)
        residual = np.abs(x_test - model.predict(x_test, verbose=0))
        normal_rows = y_test == 0

        runs[name] = dict(model=model, history=history, threshold=threshold,
                          test_errors=test_errors, predicted=predicted, cm=cm)
        # Eşik yükselince ne olur? (yalnızca gözlem, seçimde kullanılmaz)
        for percentile in (90, 95, 99, 100):
            limit = float(np.percentile(val_errors, percentile))
            flagged = test_errors > limit
            threshold_rows.append({
                "Model": name, "Yuzdelik": percentile, "Esik": limit,
                "Yanlis_Alarm_FP": int(np.sum(flagged & normal_rows)),
                "Kacan_Ariza_FN": int(np.sum(~flagged & ~normal_rows)),
            })
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predicted),
            "Precision": precision_score(y_test, predicted),
            "Recall": recall_score(y_test, predicted),
            "F1_Score": f1_score(y_test, predicted),
            "MSE_Test": float(np.mean(residual ** 2)),
            "MAE_Test": float(np.mean(residual)),
            "MSE_Test_Normal": float(np.mean(residual[normal_rows] ** 2)),
            "MAE_Test_Normal": float(np.mean(residual[normal_rows])),
            "Ortak_Dogrulama_MSE": float(val_errors.mean()),
            "Egitim_Kaybi": history["loss"][-1],
            "Dogrulama_Kaybi": history["val_loss"][-1],
            "Egitim_Suresi_sn": seconds,
            "Esik_Degeri": threshold,
            "TN": cm[0, 0], "FP": cm[0, 1], "FN": cm[1, 0], "TP": cm[1, 1],
        })
        print(f"{name}: süre={seconds:.2f} sn, eğitim kaybı={history['loss'][-1]:.5f}, "
              f"doğrulama kaybı={history['val_loss'][-1]:.5f}, eşik={threshold:.5f}")
    print(f"Huber delta: {HUBER_DELTA}")
    print(f"İterasyon: {steps} adım x {EPOCHS} epoch x 3 model = {steps * EPOCHS * 3}")

    section("KARŞILAŞTIRMA (results.csv)")
    results = pd.DataFrame(rows)
    results.round(6).to_csv(BASE / "results.csv", index=False, encoding="utf-8-sig")
    print(results.set_index("Model").T.to_string(float_format=lambda v: f"{v:.5f}"))

    scenarios = pd.read_csv(BASE / "fault_scenarios.csv", encoding="utf-8-sig")
    names = test[["Record_ID"]].merge(scenarios, on="Record_ID")["Fault_Scenario"].to_numpy()
    by_scenario = pd.DataFrame({n: pd.Series(r["predicted"]).groupby(names).mean()
                                for n, r in runs.items()})
    by_scenario.index.name = "Senaryo"
    by_scenario.round(4).to_csv(BASE / "scenario_results.csv", encoding="utf-8-sig")
    print("\nAnomali olarak işaretlenme oranı (senaryoya göre):")
    print(by_scenario.to_string(float_format=lambda v: f"{v:.3f}"))

    effect = pd.DataFrame(threshold_rows)
    effect.round(6).to_csv(BASE / "threshold_effect.csv", index=False, encoding="utf-8-sig")
    print("\nEşik değerinin etkisi:")
    print(effect.to_string(index=False))

    plot_losses(runs)
    plot_errors(runs, y_test)
    plot_confusion(runs)
    plot_metrics(results)

    section("EN İYİ MODELİN KAYDEDİLMESİ")
    # Seçim test skoruna göre DEĞİL, doğrulama kümesindeki ortak hataya göre yapılır.
    best = results.loc[results["Ortak_Dogrulama_MSE"].idxmin(), "Model"]
    print("Seçilen model:", best)
    runs[best]["model"].save(BASE / "anomaly_model.keras")
    joblib.dump(scaler, BASE / "scaler.joblib")
    config = {
        "model_name": best,
        "model_file": "anomaly_model.keras",
        "scaler_file": "scaler.joblib",
        "features": FEATURES,
        "threshold": runs[best]["threshold"],
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "error_method": "Ölçeklenmiş 6 sensör üzerinde kayıt başına ortalama kare hata (MSE)",
        "huber_delta": HUBER_DELTA,
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "seed": SEED,
    }
    (BASE / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    # Diskten yeniden yükle ve kaydetme öncesiyle karşılaştır
    loaded = AnomalyDetector(BASE)
    x_again = loaded.scaler.transform(test[FEATURES]).astype("float32")
    errors_after = reconstruction_errors(loaded.model, x_again)
    np.testing.assert_allclose(errors_after, runs[best]["test_errors"], rtol=1e-5, atol=1e-7)
    assert np.array_equal((errors_after > loaded.threshold).astype(int), runs[best]["predicted"])
    print(f"Kaydetme öncesi ve sonrası {len(x_again)} test tahmini EŞLEŞTİ "
          f"(en büyük hata farkı: {np.abs(errors_after - runs[best]['test_errors']).max():.2e})")


if __name__ == "__main__":
    main()
