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
SPEED_LIMIT = 15
MIN_SPEED = 8

def img_preprocess(img):
    img = img[60:135, :, :]
    # The NVIDIA paper recommends YUV rather than RBG
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3,3), 0)
    img = cv2.resize(img, (200, 66))
    img = img/255
    return img
  

@sio.on('telemetry')
def telemetry(sid, data):
  image = Image.open(BytesIO(base64.b64decode(data['image'])))
  image = np.asarray(image)
  image = img_preprocess(image)
  image = np.array([image])
  speed = float(data['speed'])
  steering_angle = float(model(image, training=False).numpy()[0][0])
  steering_angle = float(np.clip(steering_angle, -1.0, 1.0))

  turn = min(1.0, abs(steering_angle) / 0.5)
  target_speed = SPEED_LIMIT - (SPEED_LIMIT - MIN_SPEED) * turn
  throttle = float(np.clip(1.0 - speed / target_speed, -0.5, 1.0))
  send_control(steering_angle, throttle)


@sio.on('connect')
def connect(sid, environ):
  print("Client connected:", sid)
  send_control(0, 0)
  
  
def send_control(steering_angle, throttle):
  sio.emit("steer", data={
    "steering_angle": steering_angle.__str__(),
    "throttle": throttle.__str__()
  })
  
  
if __name__ == '__main__':
  model = load_model('.././model3_cant_do1or2.keras')
  app = socketio.WSGIApp(sio, app)
  eventlet.wsgi.server(eventlet.listen(('', 4567)), app)