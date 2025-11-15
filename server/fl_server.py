import flwr as fl
import tensorflow as tf


def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(30,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model



class SaveFinalStrategy(fl.server.strategy.FedAvg):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.final_params = None

    def aggregate_fit(self, rnd, results, failures):
        aggregated = super().aggregate_fit(rnd, results, failures)
        if aggregated is not None:
            self.final_params, _ = aggregated  # store weights after last round
        return aggregated



initial_model = build_model()

strategy = SaveFinalStrategy(
    fraction_fit=1.0,
    fraction_evaluate=1.0,
    min_fit_clients=3,
    min_evaluate_clients=3,
    min_available_clients=3,
    initial_parameters=fl.common.ndarrays_to_parameters(
        initial_model.get_weights()
    )
)


history = fl.server.start_server(
    server_address="127.0.0.1:8080",
    config=fl.server.ServerConfig(num_rounds=3),
    strategy=strategy,
)

print("\n✅ Federated Learning Finished")


print("\n✅ Saving final global model...")

final_weights = fl.common.parameters_to_ndarrays(strategy.final_params)

final_model = build_model()
final_model.set_weights(final_weights)
final_model.save("global_model.h5")

print("✅ global_model.h5 saved successfully!")
