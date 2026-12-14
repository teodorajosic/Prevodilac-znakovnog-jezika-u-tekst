from tensorflow import keras
from tensorflow.keras import layers


def build_model(sequence_length: int, features: int, num_classes: int) -> keras.Model:
    model = keras.Sequential([
        keras.Input(shape=(sequence_length, features)),
        layers.Masking(mask_value=0.0),
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(128),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model
