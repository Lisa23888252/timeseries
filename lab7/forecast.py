import numpy as np

def forecast(model, last_window, steps):
    preds = []
    window = last_window.copy()

    for _ in range(steps):
        p = model.predict(window[None, ..., None], verbose=0)[0, 0]
        preds.append(p)
        window = np.roll(window, -1)
        window[-1] = p

    return np.array(preds)
