import matplotlib.pyplot as plt
import numpy as np

def plot_result(t, y, y_smooth, t_ext, y_forecast, title):
    plt.figure(figsize=(10, 5))
    plt.plot(t, y, label="Вхідні дані")
    plt.plot(t, y_smooth, label="Згладжування")
    plt.plot(t_ext, y_forecast, "--", label="Екстраполяція")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()
