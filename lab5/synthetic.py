import numpy as np

def trend_linear(t, a=0.05, b=10.0):
    return a * t + b

def trend_quadratic(t, a=0.0008, b=0.06, c=9.0):
    return a * t**2 + b*t + c

def noise_uniform(n, low=-5, high=5, seed=None):
    rng = np.random.default_rng(seed)
    return rng.uniform(low, high, n)

def noise_chi2_centered(n, df=3, scale=1.0, seed=None):
    rng = np.random.default_rng(seed)
    return (rng.chisquare(df, n) - df) * scale

def generate_synthetic(n=300, seed=42):
    t = np.arange(n)

    data = {
        "chi2_linear": trend_linear(t) + noise_chi2_centered(n, scale=2.0, seed=seed),
        "uniform_linear": trend_linear(t) + noise_uniform(n, -5, 5, seed=seed+1),
        "chi2_quadratic": trend_quadratic(t) + noise_chi2_centered(n, scale=1.8, seed=seed+2),
        "uniform_quadratic": trend_quadratic(t) + noise_uniform(n, -4, 4, seed=seed+3),
    }
    return t, data
