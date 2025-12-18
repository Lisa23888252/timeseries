import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from synthetic import generate_synthetic
from preprocess import add_anomalies, detect_zscore, hampel_filter, moving_average
from models import fit_arima, forecast_model
from plotting import plot_forecast
from metrics import compute_metrics


def load_real_data(path="data/Oschadbank (USD).xls"):
    df = pd.read_excel(path)
    df = df.dropna(how='all')
    nums = df.select_dtypes(include=[np.number])
    return {c: nums[c].values for c in nums.columns[:3]}


def process_series(name, y, anomalies=True):

    print(f"\n=== {name} ===")

    t = np.arange(len(y))
    y_orig = y.copy().astype(float)

    # --- 1. Аномалії ---
    if anomalies:
        y_anom, _ = add_anomalies(y_orig, percent=3, seed=123)
    else:
        y_anom = y_orig.copy()

    mask = detect_zscore(y_anom) | hampel_filter(y_anom)
    y_clean = y_anom.copy()
    y_clean[mask] = np.nan
    y_clean = pd.Series(y_clean).interpolate().values

    # --- 2. Moving Average ---
    y_ma = moving_average(y_clean, window=7)

    # --- 3. ARIMA ---
    model = fit_arima(y_ma, order=(2,1,2))

    # --- 4. Екстраполяція ---
    ratios = [0.5, 1.0, 1.5, 2.0]

    for r in ratios:
        steps = int(len(y) * r)
        y_pred = forecast_model(model, steps)
        t_ext = np.arange(len(y), len(y)+steps)

        # графік: оригінал + обробка + прогноз
        plt.figure(figsize=(10,4))
        plt.plot(t, y_orig, label="Оригінальні дані")
        plt.plot(t, y_ma, label="Після MA / очищення")
        plt.plot(t_ext, y_pred, "--", label="Прогноз ARIMA")
        plt.title(f"{name} — ARIMA прогноз на {r} інтервалу")
        plt.grid(True)
        plt.legend()
        plt.show()

        # метрики
        mse, r2 = compute_metrics(y_ma[-len(y_pred):], y_pred)
        print(f"ARIMA ratio={r:.1f} → MSE={mse:.4f}, R2={r2:.4f}")


def main():
    # --- SYNTHETIC ---
    t, synth = generate_synthetic()

    for name, y in synth.items():
        process_series(f"SYN_{name}", y, anomalies=True)

    # --- REAL ---
    real = load_real_data()
    for colname, arr in real.items():
        process_series(f"REAL_{colname}", arr, anomalies=False)


if __name__ == "__main__":
    main()
