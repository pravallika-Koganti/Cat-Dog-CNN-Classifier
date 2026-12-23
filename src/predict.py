import tensorflow as tf
import numpy as np
import sys

from PIL import Image

MODEL_PATH = "models/cat_dog_cnn.keras"
IMAGE_SIZE = (128, 128)

def predict_image(image_path):

    # Load trained model
    model = tf.keras.models.load_model(MODEL_PATH)

    # Load and resize input image
    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMAGE_SIZE)

    # Convert image to array
    image_array = np.array(image, dtype=np.float32)

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Model prediction
    prediction = model.predict(image_array, verbose=0)[0][0]

    if prediction >= 0.5:
        label = "Dog"
        confidence = prediction * 100
    else:
        label = "Cat"
        confidence = (1 - prediction) * 100

    print("\n========== PREDICTION RESULT ==========")
    print("Image:", image_path)
    print("Predicted Class:", label)
    print("Confidence: {:.2f}%".format(confidence))


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python -m src.predict <image_path>")
    else:
        predict_image(sys.argv[1])