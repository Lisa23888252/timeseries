from statsmodels.tsa.holtwinters import (
    SimpleExpSmoothing,
    Holt,
    ExponentialSmoothing
)

def fit_smoothing(y, model_type="ses"):
    if model_type == "ses":
        model = SimpleExpSmoothing(y).fit()
    elif model_type == "holt":
        model = Holt(y).fit()
    elif model_type == "holt-winters":
        model = ExponentialSmoothing(
            y, trend="add", seasonal=None
        ).fit()
    else:
        raise ValueError("Unknown smoothing model")

    return model
