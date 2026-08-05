"""Data augmentation, used on the training images only.

Author: Festus Sabu
"""
import cv2
import numpy as np


def random_pan(img):
    """Shift the image left/right and up/down."""
    height, width = img.shape[:2]
    tx = np.random.uniform(-0.1, 0.1) * width
    ty = np.random.uniform(-0.1, 0.1) * height
    matrix = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(img, matrix, (width, height))


def random_zoom(img):
    """Zoom in between 1.0x and 1.3x."""
    height, width = img.shape[:2]
    scale = np.random.uniform(1.0, 1.3)
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 0, scale)
    return cv2.warpAffine(img, matrix, (width, height))


def random_rotation(img):
    """Rotate the image by a small angle."""
    height, width = img.shape[:2]
    angle = np.random.uniform(-5, 5)
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
    return cv2.warpAffine(img, matrix, (width, height))


def random_brightness(img):
    """Make the image brighter or darker."""
    return cv2.convertScaleAbs(img, alpha=np.random.uniform(0.4, 1.3), beta=0)


def random_flip(img, steering):
    """Mirror the image, so the steering angle has to be reversed too."""
    return cv2.flip(img, 1), -steering


def augment(img, steering, probability=0.5):
    """Apply each transformation randomly, not to every image."""
    if np.random.rand() < probability:
        img = random_pan(img)
    if np.random.rand() < probability:
        img = random_zoom(img)
    if np.random.rand() < probability:
        img = random_rotation(img)
    if np.random.rand() < probability:
        img = random_brightness(img)
    if np.random.rand() < probability:
        img, steering = random_flip(img, steering)
    return img, steering
