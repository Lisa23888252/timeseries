from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.optimizers import Adam

def build_lstm(input_shape):
    model = Sequential([
        Input(shape=input_shape),
        LSTM(50, activation="tanh"),
        Dense(1)
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="mse"
    )
    return model
