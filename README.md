# Links to my LLM chats
- https://claude.ai/share/c9658db5-3291-4e1c-b231-1e8ce229bf60

## First Model
Only used track 1 data, got around track 1 in about 1 minute 50 seconds
![alt text](/images/image.png)

```
def train_and_test_model(model, X_train, y_train, X_valid, y_valid):
    print(model.summary())
    history = model.fit(
      batch_generator(X_train, y_train, 100, 1), 
      steps_per_epoch=300, 
      epochs=20, 
      validation_data=batch_generator(X_valid, y_valid, 300, 0), 
      validation_steps=200, 
      verbose=1,
      shuffle=1,
      )
    model.save('basic_augmented_nvidia_model.keras')
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.legend(['training', 'validation'])
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.show()
    
    
def nvidia_model():
    model = Sequential()
    model.add(Conv2D(24, (5,5), strides=(2,2), input_shape=(66, 200, 3), activation="elu"))
    model.add(Conv2D(36, (5,5), strides=(2,2), activation="elu"))
    model.add(Conv2D(48, (5,5), strides=(2,2), activation="elu"))
    model.add(Conv2D(64, (3,3), activation="elu"))
    model.add(Conv2D(64, (3,3), activation="elu"))
    model.add(Dropout(0.3))
    model.add(Flatten())
    model.add(Dense(100, activation="elu"))
    model.add(Dropout(0.3))
    model.add(Dense(50, activation="elu"))
    model.add(Dropout(0.3))
    model.add(Dense(10, activation="elu"))
    model.add(Dropout(0.3))
    model.add(Dense(1))
    optimizer = Adam(learning_rate = 0.001)
    model.compile(loss='mse', optimizer = optimizer)
    return model
```

## Second Model
The code as first model but with both tracks used to train. Makes it around track 1, and almost makes it around track 2. I think i need to re-record the data for track 2 with smoother turns.
![alt text](/images/model2.png)


## Third Model
Re-recorded track 2 with one lap either direction. Model cannot go around track 1 or 2. Track 1 gets stuck on the bridge, track 2 gets stuck on corners.

Epoch 20/20
300/300 ━━━━━━━━━━━━━━━━━━━━ 187s 625ms/step - loss: 0.1187 - val_loss: 0.0902
![alt text](/images/model3.png)


## Fourth Model
Re-Recorded track 2 with one lap each direction. Still had problem with the bridge on track 1 and the corner on track 2.
![alt text](/images/model4.png)


## Fifth Model
still had problem with the bridge on track 1 and the corner on track 2.
![alt text](/images/model5.png)


## Sixth Model
300/300 ━━━━━━━━━━━━━━━━━━━━ 65s 217ms/step - loss: 0.1684 - val_loss: 0.1500 - learning_rate: 1.9531e-06
![alt text](/images/model6.png)


## Seventh Model
Might be the worst model yet, goes of the road straight away for both tracks.

Epoch 20/60
300/300 ━━━━━━━━━━━━━━━━━━━━ 68s 227ms/step - loss: 0.1245 - val_loss: 0.1337 - learning_rate: 3.1250e-05
![alt text](/images/model7.png)

## Eight Model
Epoch 36/60
300/300 ━━━━━━━━━━━━━━━━━━━━ 84s 281ms/step - loss: 0.1271 - val_loss: 0.1360 - learning_rate: 1.9531e-06

![alt text](/images/model8.png)


## Ninth Model
Re recorded training data. Didnt get stuck on the bridge in track 1 and made it fully around.
Almost made it around track 2 but got stuck at one corner, i think i will add more recovery data for that corner.

Epoch 45/60
300/300 ━━━━━━━━━━━━━━━━━━━━ 72s 241ms/step - loss: 0.0989 - val_loss: 0.0881 - learning_rate: 3.9063e-06

![alt text](/images/model9.png.png)


## Tenth Model
Made it around track 1 but couldnt even go 5 meters with crashing on track 2.

Epoch 23/60
300/300 ━━━━━━━━━━━━━━━━━━━━ 78s 261ms/step - loss: 0.1215 - val_loss: 0.1019 - learning_rate: 3.1250e-05

![alt text](/images/model10.png)

## Eleventh Model
Model was smoother around track 1 but still had the same issues with one of the corners on track2

Epoch 48/60
300/300 ━━━━━━━━━━━━━━━━━━━━ 70s 236ms/step - loss: 0.0926 - val_loss: 0.0825 - learning_rate: 7.8125e-06

![alt text](/images/model11.png)


## Twelfth Model

Epoch 34/60
300/300 ━━━━━━━━━━━━━━━━━━━━ 92s 306ms/step - loss: 0.0916 - val_loss: 0.0817 - learning_rate: 6.2500e-05

![alt text](/images/model12.png)


## Thirteenth

Epoch 18/60
300/300 ━━━━━━━━━━━━━━━━━━━━ 69s 230ms/step - loss: 0.0899 - val_loss: 0.1046 - learning_rate: 2.5000e-04

![alt text](/images/model13.png)


## Fouteennth

Epoch 26/60
300/300 ━━━━━━━━━━━━━━━━━━━━ 63s 209ms/step - loss: 0.1575 - val_loss: 0.1245 - learning_rate: 1.5625e-05

![alt text](/images/model14.png)


## Fifteenth

Epoch 13/60
300/300 ━━━━━━━━━━━━━━━━━━━━ 91s 305ms/step - loss: 0.1562 - val_loss: 0.1306 - learning_rate: 1.2500e-04

![alt text](/images/model15.png)

Epoch 39/60
300/300 ━━━━━━━━━━━━━━━━━━━━ 84s 282ms/step - loss: 0.1014 - val_loss: 0.0815 - learning_rate: 7.8125e-06

## Sixteenth

![alt text](/images/model16.png)


## Seventeenth

![alt text](/images/model17.png)

Epoch 41/60
300/300 ━━━━━━━━━━━━━━━━━━━━ 80s 269ms/step - loss: 0.0945 - val_loss: 0.0792 - learning_rate: 1.5625e-05


## Eighteenth

Epoch 60/60
300/300 ━━━━━━━━━━━━━━━━━━━━ 95s 317ms/step - loss: 0.0966 - val_loss: 0.0800 - learning_rate: 1.2207e-07

### Track 1: 
- MAX_SPEED = 35 
- ~1m50sec

### Track 2:
- MAX_SPEED = 35
- ~4m25sec

![alt text](/images/model18.png)
