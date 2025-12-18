# synth.py
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import pmdarima as pm
from .preprocess import infer_and_regularize, normalize
from .features import compute_basic_stats, compute_acf_features

def synth_additive(length, trend=0.0, seasonal_period=4, seasonal_amp=1.0, noise_std=1.0, start=None, freq='Q'):
    if start is None:
        start = pd.Timestamp.today()
    if freq.upper().startswith('Q'):
        idx = pd.date_range(start=start, periods=length, freq='Q')
    else:
        idx = pd.date_range(start=start, periods=length, freq=freq)
    t = np.arange(length)
    trend_comp = trend * t
    seasonal_comp = seasonal_amp * np.sin(2*np.pi*t/seasonal_period)
    noise = np.random.normal(scale=noise_std, size=length)
    y = trend_comp + seasonal_comp + noise
    return pd.Series(y, index=idx)

def fit_sarima_and_simulate(real_s, n_periods=None):
    # regularize
    s = infer_and_regularize(real_s)
    if n_periods is None:
        n_periods = len(s)
    try:
        # auto_arima to select order
        model = pm.auto_arima(s, seasonal=True, error_action='ignore', suppress_warnings=True)
        order = model.order
        seasonal_order = model.seasonal_order
        # fit statsmodels ARIMA with found orders
        mod = ARIMA(s, order=order, seasonal_order=seasonal_order).fit()
        # simulate future n_periods (in-sample simulate to allow direct index comparison)
        sim = mod.simulate(nsimulations=n_periods, initial_state=None)
        sim.index = s.index[:n_periods]
        return sim, {'order':order, 'seasonal_order':seasonal_order, 'aic':mod.aic}
    except Exception as e:
        # fallback: simple additive synth with same mean/std
        mu = s.mean(); sd = s.std()
        sim = synth_additive(n_periods, trend=0.0, seasonal_period=4, seasonal_amp=sd*0.5, noise_std=sd)
        return sim, {'fallback':True, 'error':str(e)}

def evaluate_real_vs_synth(real, synth):
    # align
    idx = real.index.intersection(synth.index)
    r = real.reindex(idx).fillna(method='ffill').fillna(0)
    s = synth.reindex(idx).fillna(method='ffill').fillna(0)
    rmse = float(((r - s)**2).mean()**0.5)
    # compare features
    fr = compute_basic_stats(r); fs = compute_basic_stats(s)
    acfr = compute_acf_features(r); acfs = compute_acf_features(s)
    return {'rmse':rmse, 'real_stats':fr, 'synth_stats':fs, 'real_acf':acfr, 'synth_acf':acfs}
