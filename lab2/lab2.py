import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error


# =========================================================
# 1. СИНТЕЗ ДАНИХ
# =========================================================

def trend_linear(t):
    return 0.5 * t + 5

def trend_quadratic(t):
    return 0.01 * t**2 + 0.3 * t + 10

def noise_uniform(n, low=-10, high=10):
    return np.random.uniform(low, high, n)

def noise_chi2(n, df=3):
    return np.random.chisquare(df, n)


def generate_synthetic():
    n = 400
    t = np.arange(n)

    datasets = {}

    # шум окремо
    datasets["uniform_noise"] = noise_uniform(n)
    datasets["chi2_noise"] = noise_chi2(n)

    # тренд + шум
    datasets["linear_chi2"] = trend_linear(t) + noise_chi2(n)
    datasets["quadratic_uniform"] = trend_quadratic(t) + noise_uniform(n)

    return t, datasets


# =========================================================
# 2. ДОДАВАННЯ АНОМАЛІЙ (тільки в синтетичні дані)
# =========================================================

def add_anomalies(data, percent=3):
    arr = data.copy()
    n = len(arr)
    k = int(n * percent / 100)

    idx = np.random.choice(n, k, replace=False)
    arr[idx] += np.random.uniform(100, 200, k)

    return arr, idx


# =========================================================
# 3. ОЧИЩЕННЯ ДАНИХ (Z-score)
# =========================================================

def clean_zscore(data, threshold=3):
    mean = np.mean(data)
    sd = np.std(data)
    z = (data - mean) / sd
    mask = np.abs(z) < threshold
    return data[mask], mask


# =========================================================
# 4. ПОЛІНОМІАЛЬНА РЕГРЕСІЯ
# =========================================================

def poly_regression(t, y, degree=2):
    t = t.reshape(-1, 1)

    poly = PolynomialFeatures(degree)
    X_poly = poly.fit_transform(t)

    model = LinearRegression()
    model.fit(X_poly, y)

    pred = model.predict(X_poly)

    r2 = r2_score(y, pred)
    mse = mean_squared_error(y, pred)

    return model, poly, pred, r2, mse


# =========================================================
# 5. ПРОГНОЗ
# =========================================================

def forecast(model, poly, t, extend_ratio=0.5):
    n = len(t)
    future_n = int(n * extend_ratio)

    t_ext = np.arange(n + future_n).reshape(-1, 1)
    X_ext = poly.transform(t_ext)

    y_ext = model.predict(X_ext)
    return t_ext, y_ext


# =========================================================
# 6. РЕАЛЬНІ ДАНІ (USD)
# =========================================================

def load_real_data(path="Oschadbank (USD).xls"):
    df = pd.read_excel(path)
    df = df.dropna()

    # вибрати ТІЛЬКИ числові стовпці (float, int)
    numeric_df = df.select_dtypes(include=[np.number])

    # перші три числові стовпці — це купівля, продаж, НБУ
    columns = numeric_df.columns

    return {
        "usd_buy": numeric_df[columns[0]].values,
        "usd_sell": numeric_df[columns[1]].values,
        "usd_nbu": numeric_df[columns[2]].values
    }


# =========================================================
# === MAIN =================================================
# =========================================================

t, synthetic = generate_synthetic()
real = load_real_data()

# список усіх наборів
all_datasets = {}

# --- синтетичні ---
for name, arr in synthetic.items():
    arr_anom, idx = add_anomalies(arr)  # додаємо аномалії
    arr_clean, mask = clean_zscore(arr_anom)

    all_datasets[name + "_orig"] = arr
    all_datasets[name + "_anom"] = arr_anom
    all_datasets[name + "_clean"] = arr_clean

# --- реальні ---
for name, arr in real.items():
    all_datasets[name] = arr   # без очищення і без аномалій


# =========================================================
# ОБРОБКА ВСІХ ДАНИХ: регресія, прогноз, графіки
# =========================================================

for name, y in all_datasets.items():

    t_local = np.arange(len(y))

    # поліном 2-го ступеня
    model, poly, pred, r2, mse = poly_regression(t_local, y, degree=2)

    # прогноз
    t_ext, y_ext = forecast(model, poly, t_local)

    # --- графік ---
    plt.figure(figsize=(10, 5))
    plt.plot(t_local, y, label="Дані")
    plt.plot(t_local, pred, label=f"Поліном 2 (R2={r2:.3f})")
    plt.plot(t_ext, y_ext, label="Прогноз", linestyle="--")
    plt.legend()
    plt.grid()
    plt.title(name)
    plt.show()

    print(f"\n=== {name.upper()} ===")
    print("R² =", r2)
    print("MSE =", mse)
