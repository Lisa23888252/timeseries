import numpy as np

def generate_synthetic(n=200, seed=42):
    np.random.seed(seed)
    t = np.arange(n)

    data = {}

    # Лінійний тренд
    linear = 0.5 * t + 10
    data["chi2_linear"] = linear + np.random.chisquare(df=3, size=n)
    data["uniform_linear"] = linear + np.random.uniform(-10, 10, size=n)

    # Квадратичний тренд
    quadratic = 0.02 * t**2 - t + 50
    data["chi2_quadratic"] = quadratic + np.random.chisquare(df=3, size=n)
    data["uniform_quadratic"] = quadratic + np.random.uniform(-20, 20, size=n)

    return t, data
