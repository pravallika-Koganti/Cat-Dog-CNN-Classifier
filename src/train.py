import tensorflow as tf
import json
import os

from .data_loader import load_datasets
from .model import build_cnn_model

# 1. Load datasets
train_ds, val_ds, test_ds = load_datasets()

# 2. Build CNN model
model = build_cnn_model()

# 3. Configure training
EPOCHS = 10

# 4. Train the model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# 5. Save trained model
os.makedirs("models", exist_ok=True)
model.save("models/cat_dog_cnn.keras")

# 6. Save training history
history_data = {
    key: [float(value) for value in values]
    for key, values in history.history.items()
}

with open("outputs/training_history.json", "w") as file:
    json.dump(history_data, file, indent=4)

print("\nModel training completed!")
print("Model saved successfully!")
print("Training history saved successfully!")