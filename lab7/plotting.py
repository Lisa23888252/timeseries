import matplotlib.pyplot as plt
from tensorflow.keras.utils import plot_model

def plot_series(y, y_pred, title):
    plt.figure(figsize=(10,5))
    plt.plot(y, label="Вхідні дані")
    plt.plot(range(len(y), len(y)+len(y_pred)), y_pred, "--", label="Прогноз")
    plt.legend()
    plt.title(title)
    plt.grid()
    plt.show()

def plot_architecture(model):
    plot_model(
        model,
        to_file="results/figures/lstm_architecture.png",
        show_shapes=True
    )
