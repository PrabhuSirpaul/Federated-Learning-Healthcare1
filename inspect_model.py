from keras.models import load_model
import numpy as np

print("Loading model...")
model = load_model("global_model.h5")
print("✅ Model loaded successfully!\n")

print("===== MODEL SUMMARY =====")
model.summary()

print("\n===== LAYER WEIGHTS =====")
for layer in model.layers:
    weights = layer.get_weights()
    print(f"\nLayer: {layer.name}")
    for w in weights:
        print("Weight shape:", w.shape)

print("\n===== SAMPLE PREDICTION =====")
sample = np.random.rand(1, 30)  # 30 features (Breast Cancer dataset)
prediction = model.predict(sample)
print("Prediction:", prediction)
