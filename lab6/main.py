import numpy as np

from synthetic import generate_synthetic
from data_loader import load_real_data
from analysis import analyze_series
from smoothing import fit_smoothing
from forecasting import extrapolate
from metrics import compute_metrics
from plotting import plot_result


MODELS = ["ses", "holt", "holt-winters"]


def process_series(name, y, forecast_ratio=0.2):
    print(f"\n=== {name} ===")

    # 1. Аналіз властивостей
    props = analyze_series(y)
    print("Властивості:", props)

    steps = int(len(y) * forecast_ratio)
    t = np.arange(len(y))
    t_ext = np.arange(len(y), len(y) + steps)

    results = {}

    # 2. Перебір моделей експоненціального згладжування
    for model_type in MODELS:
        model = fit_smoothing(y, model_type)
        y_smooth = model.fittedvalues
        y_forecast = extrapolate(model, steps)

        mse, r2 = compute_metrics(
            y[-len(y_smooth):], y_smooth
        )

        results[model_type] = (mse, r2)

        print(
            f"{model_type.upper():15s} → "
            f"MSE={mse:.4f}, R2={r2:.4f}"
        )

        # 3. Візуалізація
        plot_result(
            t, y, y_smooth, t_ext, y_forecast,
            f"{name}: {model_type.upper()} експоненціальне згладжування"
        )

    # 4. Вибір оптимальної моделі
    best_model = min(results, key=lambda k: results[k][0])
    print(
        f"Оптимальна модель: {best_model.upper()} "
        f"(MSE={results[best_model][0]:.4f})"
    )


def main():
    # Синтетичні ряди
    _, synth = generate_synthetic()
    for name, y in synth.items():
        process_series(f"SYN_{name}", y)

    # Реальні дані
    real = load_real_data()
    for name, y in real.items():
        process_series(f"REAL_{name}", y)


if __name__ == "__main__":
    main()
