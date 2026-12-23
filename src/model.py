import tensorflow as tf
from tensorflow.keras import layers, models

def build_cnn_model():

    model = models.Sequential([

        # Normalize pixel values from 0-255 to 0-1
       layers.Input(shape=(128, 128, 3)),
layers.Rescaling(1.0 / 255),

        # First Convolution Block
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        # Second Convolution Block
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        # Third Convolution Block
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        # Classification Layers
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model