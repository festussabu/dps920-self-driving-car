"""Paths, constants and image helpers used by the other scripts.

Author: Festus Sabu
"""
import os

import cv2
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
IMG_DIR = os.path.join(DATA_DIR, "IMG")
DRIVING_LOG = os.path.join(DATA_DIR, "driving_log.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODELS_DIR, "model.keras")
BALANCED_LOG = os.path.join(DATA_DIR, "balanced_log.csv")

IMG_WIDTH = 200
IMG_HEIGHT = 66
CROP_TOP = 60
CROP_BOTTOM = 135
RANDOM_STATE = 42

COLUMNS = ["center", "left", "right", "steering", "throttle", "brake", "speed"]


def load_data(path=DRIVING_LOG):
    """Read driving_log.csv and return the center image paths and steering angles."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            "driving_log.csv not found at %s.\n"
            "Record a run in Training Mode and put driving_log.csv and the IMG "
            "folder inside the data folder." % path)

    # some versions of the simulator write a header row and some do not
    first_cell = str(pd.read_csv(path, nrows=1, header=None).iloc[0, 0]).strip().lower()
    data = pd.read_csv(path, names=COLUMNS, header=0 if first_cell == "center" else None)

    # the log keeps the full path from the machine that recorded it, and it uses
    # backslashes on Windows, so we only keep the file name
    data["center"] = data["center"].apply(
        lambda p: os.path.join(IMG_DIR, str(p).strip().replace("\\", "/").split("/")[-1]))
    data["steering"] = data["steering"].astype(float)
    return data[["center", "steering"]].reset_index(drop=True)


def load_image(path):
    """Read an image and convert it to RGB."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError("could not read image: " + path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocess_image(img):
    """Crop the road, convert to YUV, blur, resize to 200x66 and normalize."""
    img = img[CROP_TOP:CROP_BOTTOM, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img / 255.0
    return img.astype("float32")
