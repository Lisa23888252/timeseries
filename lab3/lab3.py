# lab3_v3.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

plt.rcParams["figure.figsize"] = (10, 4.2)

# ---------- Синтетика ----------
def trend_linear(t, a=0.05, b=10.0):
    return a * t + b

def trend_quadratic(t, a=0.0008, b=0.06, c=9.0):
    return a * t**2 + b * t + c

def noise_uniform(n, low=-5, high=5, seed=None):
    rng = np.random.default_rng(seed)
    return rng.uniform(low, high, n)

def noise_chi2_centered(n, df=3, scale=1.0, seed=None):
    rng = np.random.default_rng(seed)
    return (rng.chisquare(df, n) - df) * scale

def generate_synthetic(n=300, seed=42):
    t = np.arange(n)
    rng = np.random.default_rng(seed)
    data = {}
    # 1) χ² + лінійний
    data["chi2_linear"] = trend_linear(t, a=0.05, b=10.0) + noise_chi2_centered(n, df=3, scale=2.0, seed=seed)
    # 2) рівномірний + лінійний
    data["uniform_linear"] = trend_linear(t, a=0.05, b=10.0) + noise_uniform(n, low=-5, high=5, seed=seed+1)
    # 3) χ² + квадратичний
    data["chi2_quadratic"] = trend_quadratic(t, a=0.0008, b=0.06, c=9.0) + noise_chi2_centered(n, df=3, scale=1.8, seed=seed+2)
    # 4) рівномірний + квадратичний
    data["uniform_quadratic"] = trend_quadratic(t, a=0.0008, b=0.06, c=9.0) + noise_uniform(n, low=-4, high=4, seed=seed+3)
    return t, data

# ---------- Аномалії ----------
def add_anomalies(y, percent=3, magnitude=None, seed=None):
    rng = np.random.default_rng(seed)
    y2 = y.copy().astype(float)
    n = len(y2)
    k = max(1, int(n * percent / 100))
    idx = rng.choice(n, k, replace=False)
    if magnitude is None:
        magnitude = max(5 * np.std(y2), 20.0)
    add = rng.uniform(magnitude/2, magnitude, k) * rng.choice([-1, 1], k)
    y2[idx] += add
    return y2, idx

# ---------- Виявлення аномалій ----------
def detect_zscore(y, thresh=3.0):
    mu = np.mean(y)
    sigma = np.std(y)
    if sigma == 0:
        return np.zeros_like(y, dtype=bool)
    z = (y - mu) / sigma
    return np.abs(z) > thresh

def hampel_filter(y, window_size=11, n_sigmas=3):
    n = len(y)
    k = (window_size - 1) // 2
    outliers = np.zeros(n, dtype=bool)
    for i in range(n):
        start = max(0, i - k)
        end = min(n, i + k + 1)
        window = y[start:end]
        med = np.nanmedian(window)
        mad = np.median(np.abs(window - med))
        if mad == 0:
            continue
        if np.abs(y[i] - med) > n_sigmas * 1.4826 * mad:
            outliers[i] = True
    return outliers

# ---------- Фільтри ----------
def alpha_beta_filter(z, alpha=0.85, beta=0.005, dt=1.0, x0=None, v0=0.0):
    n = len(z)
    x_hat = np.zeros(n)
    v_hat = np.zeros(n)
    x_hat[0] = z[0] if x0 is None else x0
    v_hat[0] = v0
    for k in range(1, n):
        x_pred = x_hat[k-1] + v_hat[k-1]*dt
        v_pred = v_hat[k-1]
        r = z[k] - x_pred
        x_hat[k] = x_pred + alpha * r
        v_hat[k] = v_pred + (beta / dt) * r
    return x_hat, v_hat

def alpha_beta_gamma_filter(z, alpha=0.2, beta=0.05, gamma=0.005, dt=1.0, x0=None, v0=0.0, a0=0.0):
    n = len(z)
    x = np.zeros(n)
    v = np.zeros(n)
    a = np.zeros(n)
    x[0] = z[0] if x0 is None else x0
    v[0] = v0
    a[0] = a0
    for k in range(1, n):
        x_pred = x[k-1] + v[k-1]*dt + 0.5*a[k-1]*dt**2
        v_pred = v[k-1] + a[k-1]*dt
        a_pred = a[k-1]
        r = z[k] - x_pred
        x[k] = x_pred + alpha * r
        v[k] = v_pred + (beta / dt) * r
        a[k] = a_pred + (gamma / (0.5 * dt**2)) * r
    return x, v, a

def adaptive_alpha_beta_filter(z, alpha0=0.6, beta0=0.01, dt=1.0, adapt_rate=0.02, window=20, threshold_increase=1.4):
    n = len(z)
    x_hat = np.zeros(n)
    v_hat = np.zeros(n)
    alpha = alpha0
    beta = beta0
    x_hat[0] = z[0]
    v_hat[0] = 0.0
    residuals = np.zeros(n)
    for k in range(1, n):
        x_pred = x_hat[k-1] + v_hat[k-1]*dt
        v_pred = v_hat[k-1]
        r = z[k] - x_pred
        residuals[k] = r
        if k > window:
            rms_recent = np.sqrt(np.mean(residuals[k-window+1:k+1]**2))
            rms_prev = np.sqrt(np.mean(residuals[k-2*window+1:k-window+1]**2)) if k > 2*window else rms_recent
            if rms_prev > 0 and (rms_recent / (rms_prev + 1e-12)) > threshold_increase:
                alpha = min(0.99, alpha + adapt_rate)
            else:
                alpha = max(alpha0*0.5, alpha - adapt_rate/2)
        x_hat[k] = x_pred + alpha * r
        v_hat[k] = v_pred + (beta / dt) * r
    return x_hat, v_hat

# ---------- Поліномна регресія ----------
def poly_regression_forecast(t, y, degree=2, extend_ratio=0.5):
    t = np.asarray(t)
    n = len(t)
    poly = PolynomialFeatures(degree)
    X = poly.fit_transform(t.reshape(-1,1))
    model = LinearRegression().fit(X, y)
    pred = model.predict(X)
    future_n = max(1, int(n * extend_ratio))
    t_ext = np.arange(n + future_n)
    X_ext = poly.transform(t_ext.reshape(-1,1))
    y_ext = model.predict(X_ext)
    return model, poly, pred, t_ext, y_ext

# ---------- Завантаження реальних даних ----------
def load_real_data(path="Oschadbank (USD).xls"):
    if not os.path.exists(path):
        for fname in os.listdir("."):
            if "oschad" in fname.lower() or "oschadbank" in fname.lower():
                path = fname
                break
    if not os.path.exists(path):
        raise FileNotFoundError(f"Файл не знайдено: {path}")
    df = pd.read_excel(path)
    df = df.dropna(axis=0, how='all')
    numeric_df = df.select_dtypes(include=[np.number])
    cols = numeric_df.columns
    result = {}
    for i, col in enumerate(cols[:3]):
        result[f"{col}"] = numeric_df[col].values
    return result

# ---------- Метрики ----------
def metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    m = min(len(y_true), len(y_pred))
    return r2_score(y_true[:m], y_pred[:m]), mean_squared_error(y_true[:m], y_pred[:m])

# ---------- Прогнози від фільтрів ----------
def forecast_from_ab(last_x, last_v, steps, dt=1.0):
    t = np.arange(1, steps+1)
    return last_x + last_v * dt * t

def forecast_from_abg(last_x, last_v, last_a, steps, dt=1.0):
    t = np.arange(1, steps+1)
    return last_x + last_v * dt * t + 0.5 * last_a * (dt*t)**2

# ---------- Малювання мінімалістично ----------
def plot_signal(t, y, title=""):
    plt.figure()
    plt.plot(t, y, label="Оригінал")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()

def plot_signal_with_anom(t, y_anom, title=""):
    plt.figure()
    plt.plot(t, y_anom, label="Ряд з аномаліями")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()

def plot_cleaned_trend(t, y_clean, poly_deg=None, extend_ratio=0.5, title=""):
    plt.figure()
    plt.plot(t, y_clean, label="Очищений")
    if poly_deg is not None:
        _, _, _, t_ext, y_ext = poly_regression_forecast(t, y_clean, degree=poly_deg, extend_ratio=extend_ratio)
        # тренд на поточному інтервалі
        plt.plot(t, y_ext[:len(t)], label=f"Тренд (deg={poly_deg})")
        # прогноз тренду: розміри узгоджені
        future_len = len(y_ext) - len(t)
        if future_len > 0:
            t_fore = np.arange(len(t), len(t) + future_len)
            y_fore = y_ext[len(t):len(t)+future_len]
            plt.plot(t_fore, y_fore, linestyle='--', label="Прогноз тренду")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()

def plot_filter(t, y_clean, y_filt, forecast=None, filt_name="", title=""):
    plt.figure()
    plt.plot(t, y_clean, label="Очищений")
    plt.plot(t, y_filt, label=filt_name)
    if forecast is not None:
        t_fore = np.arange(len(t), len(t) + len(forecast))
        plt.plot(t_fore, forecast, linestyle='--', label="Прогноз")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()

# ---------- Обробка одного ряду ----------
def process_series(name, y, make_anomalies=False, anomaly_percent=3, poly_on_clean=True, forecast_ratio=0.5):
    n = len(y)
    t = np.arange(n)
    y_orig = y.copy().astype(float)

    # додати аномалії (для синтетики)
    if make_anomalies:
        y_anom, idx = add_anomalies(y_orig, percent=anomaly_percent, seed=123)
    else:
        y_anom = y_orig.copy()
        idx = np.array([], dtype=int)

    # виявлення
    mask_z = detect_zscore(y_anom, thresh=3.0)
    mask_hampel = hampel_filter(y_anom, window_size=11, n_sigmas=3)
    mask_anom = mask_z | mask_hampel

    # очищення
    y_clean = y_anom.copy()
    y_clean[mask_anom] = np.nan
    y_clean = pd.Series(y_clean).interpolate(limit_direction='both').values

    # фільтри
    x_ab, v_ab = alpha_beta_filter(y_clean, alpha=0.85, beta=0.005)
    x_abg, v_abg, a_abg = alpha_beta_gamma_filter(y_clean, alpha=0.2, beta=0.05, gamma=0.005)
    x_adapt, v_adapt = adaptive_alpha_beta_filter(y_clean, alpha0=0.6, beta0=0.01, adapt_rate=0.03, window=20, threshold_increase=1.4)

    # прогнози від фільтрів
    future_steps = max(5, int(n * forecast_ratio))
    forecast_ab = forecast_from_ab(x_ab[-1], v_ab[-1], future_steps)
    forecast_abg = forecast_from_abg(x_abg[-1], v_abg[-1], a_abg[-1], future_steps)
    forecast_adapt = forecast_from_ab(x_adapt[-1], v_adapt[-1], future_steps)

    # поліном для очищених (опціонально)
    poly_deg = 2 if poly_on_clean else None

    # метрики
    r2_ab, mse_ab = metrics(y_clean, x_ab)
    r2_abg, mse_abg = metrics(y_clean, x_abg)
    r2_ad, mse_ad = metrics(y_clean, x_adapt)

    # вивід (тільки корисна інформація)
    print(f"\n=== {name} ===")
    print(f"Anomalies detected: {int(mask_anom.sum())}")
    print("Filters metrics (R2, MSE):")
    print(f"  alpha-beta:        R2={r2_ab:.4f}, MSE={mse_ab:.4f}")
    print(f"  alpha-beta-gamma:  R2={r2_abg:.4f}, MSE={mse_abg:.4f}")
    print(f"  adaptive alpha-b:  R2={r2_ad:.4f}, MSE={mse_ad:.4f}")

    # графіки: оригінал
    plot_signal(t, y_orig, title=f"{name} — оригінал")

    # графік: ряд з аномаліями (якщо синтетика) або точки аномалій для реальних
    if make_anomalies:
        plot_signal_with_anom(t, y_anom, title=f"{name} — з аномаліями")
    else:
        plt.figure()
        plt.plot(t, y_orig, label="Оригінал")
        if mask_anom.sum() > 0:
            plt.scatter(np.where(mask_anom)[0], y_orig[mask_anom], color='red', label='Виявлені аномалії')
            plt.title(f"{name} — виявлені аномалії")
        else:
            plt.title(f"{name} — виявлені аномалії (0)")
        plt.grid(True)
        plt.legend()
        plt.show()

    # графік: очищений + тренд (опційно)
    plot_cleaned_trend(t, y_clean, poly_deg=poly_deg, extend_ratio=forecast_ratio, title=f"{name} — очищений + тренд")

    # графіки фільтрів (кожен окремо, максимум 3 лінії)
    plot_filter(t, y_clean, x_ab, forecast_ab, filt_name="alpha-beta", title=f"{name} — alpha-beta")
    plot_filter(t, y_clean, x_abg, forecast_abg, filt_name="alpha-beta-gamma", title=f"{name} — alpha-beta-gamma")
    plot_filter(t, y_clean, x_adapt, forecast_adapt, filt_name="adaptive alpha-beta", title=f"{name} — adaptive alpha-beta")

    return {
        "name": name,
        "n": n,
        "anomalies": int(mask_anom.sum()),
        "metrics": {"ab": (r2_ab, mse_ab), "abg": (r2_abg, mse_abg), "adapt": (r2_ad, mse_ad)}
    }

# ---------- MAIN ----------
def main():
    forecast_ratio = 0.5
    poly_on_clean = True

    # генерація синтетики (4 комбінації)
    t, synth = generate_synthetic(n=300, seed=42)

    # блоки синтетики (відповідають варіанту)
    process_series("Block1_chi2_linear", synth["chi2_linear"], make_anomalies=True, poly_on_clean=poly_on_clean, forecast_ratio=forecast_ratio)
    process_series("Block2_uniform_linear", synth["uniform_linear"], make_anomalies=True, poly_on_clean=poly_on_clean, forecast_ratio=forecast_ratio)
    process_series("Block3_chi2_quadratic", synth["chi2_quadratic"], make_anomalies=True, poly_on_clean=poly_on_clean, forecast_ratio=forecast_ratio)
    process_series("Block4_uniform_quadratic", synth["uniform_quadratic"], make_anomalies=True, poly_on_clean=poly_on_clean, forecast_ratio=forecast_ratio)

    # блок реальних даних (перші 3 числові колонки)
    real = load_real_data()
    for colname, arr in real.items():
        process_series(f"Block5_real_{colname}", arr, make_anomalies=False, poly_on_clean=poly_on_clean, forecast_ratio=forecast_ratio)

if __name__ == "__main__":
    main()
