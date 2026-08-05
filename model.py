"""The Nvidia CNN that predicts the steering angle.

Author: Ram Grover
"""
import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
from keras import layers
from utils import IMG_HEIGHT, IMG_WIDTH

# 1e-3 was too big: together with the augmented images the model just settled
# on predicting the average angle and never turned
LEARNING_RATE = 1e-4
DROPOUT = 0.5


def build_model(learning_rate=LEARNING_RATE):
    """Five convolutional layers and four fully connected layers."""
    model = keras.Sequential(name="nvidia")
    model.add(layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)))

    # the first three layers use stride 2 to downsample instead of pooling
    model.add(layers.Conv2D(24, (5, 5), strides=(2, 2), activation="elu"))
    model.add(layers.Conv2D(36, (5, 5), strides=(2, 2), activation="elu"))
    model.add(layers.Conv2D(48, (5, 5), strides=(2, 2), activation="elu"))
    model.add(layers.Conv2D(64, (3, 3), activation="elu"))
    model.add(layers.Conv2D(64, (3, 3), activation="elu"))

    model.add(layers.Flatten())
    model.add(layers.Dropout(DROPOUT))

    model.add(layers.Dense(100, activation="elu"))
    model.add(layers.Dense(50, activation="elu"))
    model.add(layers.Dense(10, activation="elu"))

    # one output and no activation, because this is regression and not classification
    model.add(layers.Dense(1))

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="mse", metrics=["mae"])
    return model


if __name__ == "__main__":
    build_model().summary()
