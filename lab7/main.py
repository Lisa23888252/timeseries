from synthetic import generate_synthetic
from data_loader import load_real_data
from preprocessing import preprocess
from model import build_lstm
from train import train
from forecast import forecast
from metrics import compute_metrics
from plotting import plot_series, plot_architecture

WINDOW = 10
FORECAST_STEPS = 30

def process(name, series):
    X, y, scaler = preprocess(series, WINDOW)

    model = build_lstm(X.shape[1:])
    train(model, X, y)

    # Прогноз на навчальних даних
    y_pred = model.predict(X, verbose=0).flatten()
    y_pred = scaler.inverse_transform(y_pred.reshape(-1,1)).flatten()
    y_true = scaler.inverse_transform(y.reshape(-1,1)).flatten()

    metrics = compute_metrics(y_true, y_pred)
    print(name, metrics)

    # Екстраполяція поза межами
    last_window = X[-1].flatten()
    future = forecast(model, last_window, FORECAST_STEPS)
    future = scaler.inverse_transform(future.reshape(-1,1)).flatten()

    plot_series(series, future, f"{name} – обробка та екстраполяція LSTM")

    plot_architecture(model)


def main():
    for k, v in generate_synthetic().items():
        process(f"SYN_{k}", v)

    for k, v in load_real_data().items():
        process(f"REAL_{k}", v)

if __name__ == "__main__":
    main()
