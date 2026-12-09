import numpy as np
import matplotlib.pyplot as plt
import tensorflow.keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import Dropout, Flatten
from tensorflow.keras.layers import Conv2D
import cv2
import pandas as pd
import random
import os
import ntpath
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
import matplotlib.image as mpimg
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from image_processing import display_augmented_and_original, batch_generator

num_bins = 25
samples_per_bin = 700
data_dirs = [
    "./training_data/track1",
    "./training_data/track2",
    "./training_data/track2Rec2", # recording of track 2 going the opposite direction
]
recovery_dirs = [
    "./training_data/recovery1",
    "./training_data/recovery2",
    "./training_data/recovery3",
    "./training_data/recovery4",
    "./training_data/recovery5",
    "./training_data/recovery6",
]
RECOVERY_REPEAT = 2 # how many times to repeat recovery frames
MIN_RECOVERY_STEERING = 0.05 # minimum steering angle for recovery frames
CORRECTION = 0.18


def main():
    # added this just so that the training is more reproducible
    tensorflow.keras.utils.set_random_seed(77)

    main_data = load_data(data_dirs)
    bins, centre = bin_and_plot_data(main_data)
    balanced_data = balance_data(main_data, bins) # removes most straight driving data

    recovery_data = load_data(recovery_dirs)
    
    # Drop the near-straight frames: in a recovery clip these are the car sitting or
    # drifting at the edge, not the steer-back, and repeating them teaches "go straight".
    n_before = len(recovery_data)
    recovery_data = recovery_data[
        recovery_data["steering"].abs() > MIN_RECOVERY_STEERING # minimum steering angle for recovery frames
    ].reset_index(drop=True)
    print(f"Recovery frames kept: {len(recovery_data)} of {n_before}")

    # put the recovery and normal data together
    balanced_data = pd.concat([balanced_data, recovery_data], ignore_index=True)
    plot_balanced_data(balanced_data, centre)
    X_train, X_valid, y_train, y_valid, image_paths = split_data(balanced_data)
    X_train, y_train = oversample_recovery_data(X_train, y_train)

    plot_validation_training_distribution(y_train, y_valid)
    display_augmented_and_original(X_train, y_train)
    model = nvidia_model()
    train_and_test_model(model, X_train, y_train, X_valid, y_valid)


def plot_validation_training_distribution(y_train, y_valid):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(y_train, bins=num_bins, width=0.05, color="blue")
    axes[0].set_title("Training data")
    axes[1].hist(y_valid, bins=num_bins, width=0.05, color="red")
    axes[1].set_title("Validation data")
    plt.show()


def train_and_test_model(model, X_train, y_train, X_valid, y_valid):
    print(model.summary())
    # I added EarlyStopping to stop training when the validation loss stops improving
    # and ReduceLROnPlateau to reduce the learning rate when the validation loss plateaus.
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]
    history = model.fit(
        batch_generator(X_train, y_train, 64, 1), # 64 images at a time
        steps_per_epoch=300, # 300 * 64 = 19200 images per epoch
        epochs=60,
        validation_data=batch_generator(X_valid, y_valid, 64, 0),
        validation_steps=int(np.ceil(len(X_valid) / 64)), # how many validation batches per epoch
        verbose=1,
        shuffle=1,
        callbacks=callbacks,
    )
    model.save("models/test_dont_use.keras")
    # this is a regression problem so accuracy is not an appropriate metric
    # you would have to get the steering angle exactly right for it to be
    # conunted as accurate. As there is an infinite number of possible steering angles,
    # this is almost imposible. Plot the loss instead
    plt.plot(history.history["loss"])
    plt.plot(history.history["val_loss"])
    plt.legend(["training", "validation"])
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.show()


def nvidia_model():
    model = Sequential()
    model.add(Conv2D(24, (5, 5), strides=(2, 2), input_shape=(66, 200, 3), activation="elu"))
    model.add(Conv2D(36, (5, 5), strides=(2, 2), activation="elu"))
    model.add(Conv2D(48, (5, 5), strides=(2, 2), activation="elu"))
    model.add(Conv2D(64, (3, 3), activation="elu"))
    model.add(Conv2D(64, (3, 3), activation="elu"))
    model.add(Dropout(0.25)) # I made the dropout rate 0.25 because 0.5 seemed too high
    model.add(Flatten())
    model.add(Dense(100, activation="elu"))
    model.add(Dropout(0.25))
    model.add(Dense(50, activation="elu"))
    model.add(Dropout(0.25))
    model.add(Dense(10, activation="elu"))
    model.add(Dropout(0.25))
    model.add(Dense(1))
    optimizer = Adam(learning_rate=0.001)
    model.compile(loss="mse", optimizer=optimizer)
    return model


def split_data(data):
    image_paths, steerings = load_steering_img(data)
    X_train, X_valid, y_train, y_valid = train_test_split(
        image_paths, steerings, test_size=0.2, random_state=77
    )
    print(f"Training samples {len(X_train)}, Validation samples {len(X_valid)}")
    return X_train, X_valid, y_train, y_valid, image_paths


def load_steering_img(data):
    image_path, steerings = [], []
    for _, row in data.iterrows():
        steering = float(row["steering"])
        image_path.append(row["center"])
        steerings.append(steering)
        # Side cameras need a corrected label: the left camera looks like the car has
        # drifted left, so it should steer back right (+); the right camera the opposite.
        # Using the centre angle for all three teaches the model nothing about recovery.
        image_path.append(row["left"])
        steerings.append(float(np.clip(steering + CORRECTION, -1.0, 1.0)))
        image_path.append(row["right"])
        steerings.append(float(np.clip(steering - CORRECTION, -1.0, 1.0)))
    return np.asarray(image_path), np.asarray(steerings)


def plot_balanced_data(balanced_data, centre):
    hist, _ = np.histogram(balanced_data["steering"], num_bins)
    plt.bar(centre, hist, width=0.05)
    plt.plot(
        (np.min(balanced_data["steering"]), np.max(balanced_data["steering"])),
        (samples_per_bin, samples_per_bin),
    )
    plt.show()


def balance_data(data, bins):
    # Too many zeros, this would bias the model to pretty much always drive straight. This would be dangerous
    remove_list = []
    for i in range(num_bins):
        list_ = []
        for j in range(len(data["steering"])):
            if bins[i] <= data["steering"][j] <= bins[i + 1]:
                list_.append(j)
        list_ = shuffle(list_)
        list_ = list_[samples_per_bin:]
        remove_list.extend(list_)
    print("Remove: ", len(remove_list))
    data = data.drop(data.index[remove_list])
    print("Remaining: ", len(data))
    return data


def bin_and_plot_data(data):
    hist, bins = np.histogram(data["steering"], num_bins)
    print(bins)
    centre = (bins[:-1] + bins[1:]) * 0.5
    plt.bar(centre, hist, width=0.05)
    plt.show()
    return bins, centre


def oversample_recovery_data(X_train, y_train):
    # finds the training images that came from the recovery folders
    # by checking if their file paths match the recovery folders.
    # and oversamples them to increase their representation in the training set.
    recovery_img_dirs = {
        os.path.normpath(os.path.join(d, "IMG")) for d in recovery_dirs
    }
    is_recovery = np.array(
        [os.path.dirname(os.path.normpath(p)) in recovery_img_dirs for p in X_train]
    )
    assert is_recovery.any(), "No recovery images matched"
    extra_X = np.tile(X_train[is_recovery], RECOVERY_REPEAT - 1)
    extra_y = np.tile(y_train[is_recovery], RECOVERY_REPEAT - 1)
    X_train = np.concatenate([X_train, extra_X])
    y_train = np.concatenate([y_train, extra_y])
    share = (is_recovery.sum() * RECOVERY_REPEAT) / len(X_train)
    print(
        f"Recovery images: {is_recovery.sum()} x{RECOVERY_REPEAT} = {share:.0%} of {len(X_train)} training images"
    )
    return X_train, y_train


def load_data(data_dirs):
    columns = ["center", "left", "right", "steering", "throttle", "reverse", "speed"]
    frames = []
    # Reads the driving csv from each dataset and updates the image paths so they point to the correct image files.
    for data_dir in data_dirs:
        df = pd.read_csv(os.path.join(data_dir, "driving_log.csv"), names=columns)
        img_dir = os.path.join(data_dir, "IMG")
        for cam in ["center", "left", "right"]:
            df[cam] = df[cam].apply(
                lambda p: os.path.join(img_dir, path_leaf(p).strip())
            )
        df["data_dir"] = os.path.basename(data_dir)
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    print(data["data_dir"].value_counts())
    return data


def path_leaf(path):
    head, tail = ntpath.split(path)
    return tail


if __name__ == "__main__":
    main()
