import numpy as np

def generate_synthetic(n=200):
    t = np.arange(n)

    data = {
        "chi2_linear": t + np.random.chisquare(2, n) * 5,
        "uniform_linear": t + np.random.uniform(-10, 10, n),
        "chi2_quadratic": 0.05 * t**2 + np.random.chisquare(2, n) * 10,
        "uniform_quadratic": 0.05 * t**2 + np.random.uniform(-20, 20, n),
    }
    return data
