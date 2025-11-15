import flwr as fl
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

data = load_breast_cancer()
X = data.data
y = data.target

scaler = StandardScaler()
X = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

def build_model():
    model = keras.Sequential([
        keras.layers.Input(shape=(30,)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


class FlowerClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        return build_model().get_weights()

    def fit(self, parameters, config):
        model = build_model()
        model.set_weights(parameters)
        model.fit(X_train, y_train, epochs=3, batch_size=16, verbose=1)
        return model.get_weights(), len(X_train), {}

    def evaluate(self, parameters, config):
        model = build_model()
        model.set_weights(parameters)
        loss, acc = model.evaluate(X_test, y_test, verbose=0)
        return loss, len(X_test), {"accuracy": acc}


fl.client.start_numpy_client(
    server_address="127.0.0.1:8080",
    client=FlowerClient()
)
