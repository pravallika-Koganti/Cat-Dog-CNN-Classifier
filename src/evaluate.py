import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import matplotlib.pyplot as plt
import os

from .data_loader import load_datasets

# 1. Load test dataset
train_ds, val_ds, test_ds = load_datasets()

# 2. Load trained model
model = tf.keras.models.load_model(
    "models/cat_dog_cnn.keras"
)

# 3. Evaluate model
test_loss, test_accuracy = model.evaluate(test_ds)

print("\n========== TEST RESULTS ==========")
print("Test Loss:", test_loss)
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

# 4. Get actual labels
y_true = np.concatenate(
    [labels.numpy().flatten() for images, labels in test_ds]
)

# 5. Get model predictions
predictions = model.predict(test_ds)

y_pred = (predictions.flatten() >= 0.5).astype(int)

# 6. Classification report
print("\n========== CLASSIFICATION REPORT ==========")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=["Cat", "Dog"]
    )
)

# 7. Calculate confusion matrix
cm = confusion_matrix(y_true, y_pred)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

# 8. Generate confusion matrix visualization
os.makedirs("outputs", exist_ok=True)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Cat", "Dog"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("Cat vs Dog CNN - Confusion Matrix")
plt.savefig(
    "outputs/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nConfusion matrix graph saved successfully!")

