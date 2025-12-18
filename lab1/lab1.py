import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================================
# 1. ШУМ (похибки)
# ==========================================================

def noise_uniform(a, b, n):
    """Рівномірний шум"""
    return np.random.uniform(a, b, n)


def noise_chi_square(df, n):
    """χ² шум (chi-square distribution)"""
    return np.random.chisquare(df, n)


# ==========================================================
# 2. ТРЕНДИ
# ==========================================================

def trend_linear(a0, a1, n):
    t = np.arange(n)
    return a0 + a1 * t


def trend_quadratic(a0, a1, a2, n):
    t = np.arange(n)
    return a0 + a1 * t + a2 * (t ** 2)


# ==========================================================
# 3. АДИТИВНА МОДЕЛЬ
# ==========================================================

def additive_model(trend, noise):
    return trend + noise


# ==========================================================
# 4. СТАТИСТИЧНІ ХАРАКТЕРИСТИКИ
# ==========================================================

def statistics(x, title=""):
    print(f"\n=== {title} ===")
    print("Math expectation:", np.mean(x))
    print("Variance:", np.var(x))
    print("Std deviation:", np.std(x))

    plt.figure(figsize=(6, 4))
    plt.hist(x, bins=30, alpha=0.6)
    plt.title(f"Histogram — {title}")
    plt.grid(True)
    plt.show()


# ==========================================================
# 5. ВІЗУАЛІЗАЦІЯ
# ==========================================================

def plot_signal(trend, signal, title):
    plt.figure(figsize=(10, 5))
    plt.plot(signal, label='Signal (trend + noise)', alpha=0.7)
    plt.plot(trend, label='Ideal trend', linewidth=2)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()


# ==========================================================
# 6. РЕАЛЬНІ ДАНІ ОСЧАДБАНК
# ==========================================================

def load_real_data(filename, column):
    df = pd.read_excel(filename)
    return df[column].dropna().values


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    n = 1000  # довжина ряду

    # -------- ШУМ --------
    u_noise = noise_uniform(-5, 5, n)
    chi_noise = noise_chi_square(df=3, n=n)

    statistics(u_noise, "Рівномірний шум")
    statistics(chi_noise, "χ² шум")

    # -------- ТРЕНДИ --------
    linear = trend_linear(a0=10, a1=0.02, n=n)
    quadratic = trend_quadratic(a0=5, a1=0.01, a2=0.0002, n=n)

    # -------- АДИТИВНА МОДЕЛЬ --------
    model1 = additive_model(linear, chi_noise)
    model2 = additive_model(quadratic, u_noise)

    plot_signal(linear, model1, "Лінійний тренд + χ² шум")
    plot_signal(quadratic, model2, "Квадратичний тренд + рівномірний шум")

    statistics(model1, "Лінійний + χ²")
    statistics(model2, "Квадратичний + Рівномірний")

    # -------- РЕАЛЬНІ ДАНІ (3 показники) --------
    print("\n=== РЕАЛЬНІ ДАНІ ОСЧАДБАНК ===")

    col1 = load_real_data("Oschadbank (USD).xls", "Купівля")
    col2 = load_real_data("Oschadbank (USD).xls", "Продаж")
    col3 = load_real_data("Oschadbank (USD).xls", "КурсНбу")

    # побудувати їх
    plot_signal(col1, col1, "USD — Купівля")
    plot_signal(col2, col2, "USD — Продаж")
    plot_signal(col3, col3, "USD — Курс НБУ")

    statistics(col1, "Купівля USD")
    statistics(col2, "Продаж USD")
    statistics(col3, "Курс НБУ USD")
