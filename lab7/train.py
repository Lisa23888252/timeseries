def train(model, X, y):
    history = model.fit(
        X, y,
        epochs=30,
        batch_size=16,
        verbose=0
    )
    return history
