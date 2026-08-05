"""Train the steering angle model.

Run it with:  .venv/bin/python src/train.py

Author: Ram Grover
"""
import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import matplotlib
import numpy as np
import keras
from augmentation import augment
from model import build_model
from preprocess import balance_data, check_data, split_data
from utils import MODEL_PATH, OUTPUTS_DIR, RANDOM_STATE, load_data, load_image, preprocess_image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EPOCHS = 30
BATCH_SIZE = 64
PATIENCE = 10


def batch_generator(image_paths, steerings, batch_size, is_training):
    """Divide the dataset into batches of the given size.

    Only the images of the current batch are read, so the whole dataset does
    not have to fit in memory. Training batches are augmented, validation
    batches are not.
    """
    while True:
        batch_images = []
        batch_steerings = []

        for _ in range(batch_size):
            index = np.random.randint(0, len(image_paths))
            img = load_image(image_paths[index])
            steering = steerings[index]

            if is_training:
                img, steering = augment(img, steering)

            batch_images.append(preprocess_image(img))
            batch_steerings.append(steering)

        yield np.asarray(batch_images), np.asarray(batch_steerings, dtype="float32")


def plot_history(history):
    """Save the training and validation curves."""
    for metric, title in (("loss", "MSE loss"), ("mae", "Mean absolute error")):
        plt.figure(figsize=(7, 4))
        plt.plot(history.history[metric], label="training")
        plt.plot(history.history["val_" + metric], label="validation")
        plt.title(title)
        plt.xlabel("epoch")
        plt.ylabel(metric)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        path = OUTPUTS_DIR + "/training_" + metric + ".png"
        plt.savefig(path)
        plt.close()
        print("Saved plot: " + path)


def main():
    keras.utils.set_random_seed(RANDOM_STATE)

    data = load_data()
    print("total samples recorded: %d" % len(data))
    check_data(data)
    balanced = balance_data(data)
    x_train, x_val, y_train, y_val = split_data(balanced)

    steps_per_epoch = max(1, len(x_train) // BATCH_SIZE)
    validation_steps = max(1, len(x_val) // BATCH_SIZE)

    model = build_model()
    model.summary()

    callbacks = [
        # keep the weights of the best epoch, not the last one
        keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_loss",
                                        save_best_only=True, verbose=1),
        # stop when the validation loss stops improving
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                      restore_best_weights=True, verbose=1),
    ]

    history = model.fit(
        batch_generator(x_train, y_train, BATCH_SIZE, is_training=True),
        steps_per_epoch=steps_per_epoch,
        validation_data=batch_generator(x_val, y_val, BATCH_SIZE, is_training=False),
        validation_steps=validation_steps,
        epochs=EPOCHS, callbacks=callbacks, shuffle=False, verbose=1)

    plot_history(history)

    val_loss, val_mae = model.evaluate(
        batch_generator(x_val, y_val, BATCH_SIZE, is_training=False),
        steps=validation_steps, verbose=0)
    print("")
    print("validation MSE: %.5f" % val_loss)
    print("validation MAE: %.5f" % val_mae)

    model.save(MODEL_PATH)
    print("Saved model: " + MODEL_PATH)


if __name__ == "__main__":
    main()
