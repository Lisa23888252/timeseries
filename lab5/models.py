import numpy as np
from statsmodels.tsa.arima.model import ARIMA

# ------------------------------
# 1. Простий ARIMA
# ------------------------------
def fit_arima(y, order=(2, 1, 2)):
    """
    Повертає fitted-модель ARIMA.
    """
    model = ARIMA(y, order=order)
    model_fit = model.fit()
    return model_fit

# ------------------------------
# 2. Forecast 
# ------------------------------
def forecast_model(model_fit, steps):
    """
    Робить прогноз на steps кроків вперед.
    """
    return model_fit.forecast(steps)
