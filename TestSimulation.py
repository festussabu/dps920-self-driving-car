"""Drive the car in the simulator with the trained model.

Run it with:  .venv/bin/python src/TestSimulation.py
Then start the simulator and select AUTONOMOUS MODE.

Author: Jaishnav Prasad
"""
import base64
import os
from io import BytesIO

os.environ.setdefault("KERAS_BACKEND", "torch")

import eventlet
import numpy as np
import socketio
from flask import Flask
from PIL import Image

import keras
from utils import MODEL_PATH, preprocess_image

PORT = 4567
MAX_SPEED = 15.0
MIN_SPEED = 5.0

# the model turns too little because there are few large angles in the
# recording, and it gets worse the sharper the corner is: gentle bends need
# about 1.4x, sharp ones about 2.4x. So the gain grows with the predicted angle
# instead of being a single number.
STEERING_GAIN = 1.3
STEERING_GAIN_SLOPE = 6.0
STEERING_GAIN_MAX = 3.0

sio = socketio.Server()
app = Flask(__name__)
model = None


def send_control(steering_angle, throttle):
    sio.emit("steer", data={
        "steering_angle": str(steering_angle),
        "throttle": str(throttle),
    })


@sio.on("connect")
def connect(sid, environ):
    print("simulator connected: " + str(sid))
    send_control(0.0, 0.0)


@sio.on("disconnect")
def disconnect(sid):
    print("simulator disconnected: " + str(sid))


@sio.on("telemetry")
def telemetry(sid, data):
    """Called for every frame the simulator sends."""
    if not data:
        sio.emit("manual", data={})
        return

    speed = float(data["speed"])

    # the frame comes as a base64 encoded JPEG
    image = Image.open(BytesIO(base64.b64decode(data["image"])))
    image = np.asarray(image)

    # the same preprocessing as in training
    image = preprocess_image(image)
    steering_angle = float(model.predict(np.array([image]), verbose=0)[0][0])
    gain = min(STEERING_GAIN + STEERING_GAIN_SLOPE * abs(steering_angle), STEERING_GAIN_MAX)
    steering_angle = float(np.clip(steering_angle * gain, -1.0, 1.0))

    # speed up when slow, ease off near the top speed and in sharp turns
    throttle = 1.0 - (speed / MAX_SPEED) - (abs(steering_angle) * 0.5)
    if speed < MIN_SPEED:
        throttle = 0.5
    throttle = float(np.clip(throttle, -1.0, 1.0))

    print("steering: %7.4f   throttle: %6.4f   speed: %6.3f"
          % (steering_angle, throttle, speed))
    send_control(steering_angle, throttle)


def main():
    global model

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "trained model not found at %s, run src/train.py first" % MODEL_PATH)

    model = keras.models.load_model(MODEL_PATH)
    print("Loaded model: " + MODEL_PATH)
    print("Listening on port %d, start the simulator in AUTONOMOUS MODE." % PORT)

    eventlet.wsgi.server(eventlet.listen(("", PORT)), socketio.Middleware(sio, app))


if __name__ == "__main__":
    main()
