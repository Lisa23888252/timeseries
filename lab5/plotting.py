import matplotlib.pyplot as plt

def plot_forecast(t, y_original, y_processed, t_ext, y_forecast, title="Forecast"):
    plt.figure(figsize=(10, 5))

    # 1. Оригінальні дані
    plt.plot(t, y_original, label="Original", alpha=0.7)

    # 2. Оброблені дані (MA/clean/whatever)
    plt.plot(t, y_processed, label="Processed (MA / Clean)", linewidth=2)

    # 3. Прогноз
    plt.plot(t_ext, y_forecast, "--", label="Forecast", linewidth=2)

    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
