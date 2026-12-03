from cv2 import data
import socketio
import eventlet
from flask import Flask
from keras.models import load_model
import base64
from io import BytesIO
from PIL import Image
import numpy as np
import cv2

sio = socketio.Server()
app = Flask(__name__)
MAX_SPEED = 30
MIN_SPEED = 9  # in tight corners
TURN_FOR_MIN_SPEED = 0.5  # |steering| at which the target has dropped to MIN_SPEED

STEER_SMOOTHING = 0.3

prev_steering = 0.0


def img_preprocess(img):
    img = img[60:135, :, :]
    # The NVIDIA paper recommends YUV rather than RBG
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img / 255
    return img


@sio.on("telemetry")
def telemetry(sid, data):
    global prev_steering
    image = Image.open(BytesIO(base64.b64decode(data["image"])))
    image = np.asarray(image)
    image = img_preprocess(image)
    image = np.expand_dims(image, axis=0)
    speed = float(data["speed"])

    raw_steering = float(model(image, training=False).numpy()[0][0])
    steering_angle = (
        STEER_SMOOTHING * prev_steering + (1.0 - STEER_SMOOTHING) * raw_steering
    )
    steering_angle = float(np.clip(steering_angle, -1.0, 1.0))
    prev_steering = steering_angle

    # slow down in proportion to how hard we are turning. The target speed falls
    # from MAX_SPEED to MIN_SPEED as |steering| rises, and the throttle chases it.
    turn = min(1.0, abs(steering_angle) / TURN_FOR_MIN_SPEED)
    target_speed = MAX_SPEED - (MAX_SPEED - MIN_SPEED) * turn
    # Negative throttle brakes in the simulator, so cap it to avoid stopping dead.
    throttle = float(np.clip(1.0 - speed / target_speed, -0.5, 1.0))

    send_control(steering_angle, throttle)


@sio.on("connect")
def connect(sid, environ):
    global prev_steering
    print("Client connected:", sid)
    prev_steering = 0.0
    send_control(0, 0)


def send_control(steering_angle, throttle):
    sio.emit(
        "steer",
        data={
            "steering_angle": steering_angle.__str__(),
            "throttle": throttle.__str__(),
        },
    )


if __name__ == "__main__":
    model = load_model("models/new_data_model_v3.keras") # v3 is the best performing model so far
    app = socketio.WSGIApp(sio, app)
    eventlet.wsgi.server(eventlet.listen(("", 4567)), app)
