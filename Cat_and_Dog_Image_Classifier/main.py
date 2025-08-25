

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import os
import numpy as np
import matplotlib.pyplot as plt
import zipfile
import urllib.request

# ----------------------------
# DOWNLOAD DATASET
# ----------------------------
"""url = "https://cdn.freecodecamp.org/project-data/cats-and-dogs/cats_and_dogs.zip"
zip_file = "cats_and_dogs.zip"

if not os.path.exists(zip_file):
    print("Downloading dataset...")
    urllib.request.urlretrieve(url, zip_file)

if not os.path.exists("cats_and_dogs"):
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_file, 'r') as zip_ref:
        zip_ref.extractall(".")"""

PATH = r"M:\PROJECTS\FreeCodeCamp\Cat_and_Dog_Image_Classifier\cats_and_dogs"
train_dir = os.path.join(PATH, "train")
validation_dir = os.path.join(PATH, "validation")
test_dir = os.path.join(PATH, "test")

# ----------------------------
# DATASET STATS
# ----------------------------
total_train = sum([len(files) for r, d, files in os.walk(train_dir)])
total_val = sum([len(files) for r, d, files in os.walk(validation_dir)])
total_test = len(os.listdir(test_dir))

print("Training images:", total_train)
print("Validation images:", total_val)
print("Test images:", total_test)

# ----------------------------
# VARIABLES
# ----------------------------
batch_size = 128
epochs = 15
IMG_HEIGHT = 150
IMG_WIDTH = 150

# ----------------------------
# IMAGE GENERATORS
# ----------------------------
train_image_generator = ImageDataGenerator(rescale=1.0/255.)
validation_image_generator = ImageDataGenerator(rescale=1.0/255.)
test_image_generator = ImageDataGenerator(rescale=1.0/255.)

train_data_gen = train_image_generator.flow_from_directory(
    batch_size=batch_size,
    directory=train_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    class_mode="binary"
)

val_data_gen = validation_image_generator.flow_from_directory(
    batch_size=batch_size,
    directory=validation_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    class_mode="binary"
)

# Test images are unlabeled → put them in a dummy "test" folder
test_data_gen = test_image_generator.flow_from_directory(
    directory=PATH,
    classes=["test"],   # point to test dir
    class_mode=None,
    batch_size=1,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    shuffle=False
)

# ----------------------------
# PLOT SAMPLE IMAGES
# ----------------------------
def plotImages(images_arr, probabilities=False):
    fig, axes = plt.subplots(len(images_arr), 1, figsize=(5, len(images_arr) * 3))
    if probabilities is False:
        for img, ax in zip(images_arr, axes):
            ax.imshow(img)
            ax.axis("off")
    else:
        for img, probability, ax in zip(images_arr, probabilities, axes):
            ax.imshow(img)
            ax.axis("off")
            if probability > 0.5:
                ax.set_title("%.2f" % (probability * 100) + "% dog")
            else:
                ax.set_title("%.2f" % ((1 - probability) * 100) + "% cat")
    plt.show()

sample_training_images, _ = next(train_data_gen)
plotImages(sample_training_images[:5])

# ----------------------------
# AUGMENTED IMAGE GENERATOR
# ----------------------------
train_image_generator = ImageDataGenerator(
    rescale=1.0/255.,
    rotation_range=45,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.2,
    zoom_range=0.5,
    horizontal_flip=True,
    fill_mode="nearest"
)

train_data_gen = train_image_generator.flow_from_directory(
    batch_size=batch_size,
    directory=train_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    class_mode="binary"
)

augmented_images = [train_data_gen[0][0][0] for i in range(5)]
plotImages(augmented_images)

# ----------------------------
# BUILD MODEL
# ----------------------------
model = Sequential([
    Conv2D(16, 3, padding="same", activation="relu", input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    MaxPooling2D(),
    Conv2D(32, 3, padding="same", activation="relu"),
    MaxPooling2D(),
    Conv2D(64, 3, padding="same", activation="relu"),
    MaxPooling2D(),
    Dropout(0.2),
    Flatten(),
    Dense(512, activation="relu"),
    Dense(1, activation="sigmoid")  # Binary classification (cat vs dog)
])

model.compile(optimizer="adam",
              loss="binary_crossentropy",
              metrics=["accuracy"])

model.summary()

# ----------------------------
# TRAIN MODEL
# ----------------------------
history = model.fit(
    train_data_gen,
    steps_per_epoch=total_train // batch_size,
    epochs=epochs,
    validation_data=val_data_gen,
    validation_steps=total_val // batch_size
)

# ----------------------------
# PLOT TRAINING RESULTS
# ----------------------------
acc = history.history["accuracy"]
val_acc = history.history["val_accuracy"]

loss = history.history["loss"]
val_loss = history.history["val_loss"]

epochs_range = range(epochs)

plt.figure(figsize=(8, 8))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label="Training Accuracy")
plt.plot(epochs_range, val_acc, label="Validation Accuracy")
plt.legend(loc="lower right")
plt.title("Training and Validation Accuracy")

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label="Training Loss")
plt.plot(epochs_range, val_loss, label="Validation Loss")
plt.legend(loc="upper right")
plt.title("Training and Validation Loss")
plt.show()

# ----------------------------
# TEST PREDICTIONS
# ----------------------------
probabilities = model.predict(test_data_gen)

# Show predictions
test_images = [test_data_gen[i][0] for i in range(5)]
plotImages([img[0] for img in test_images], probabilities[:5])

# ----------------------------
# FINAL CHALLENGE CHECK
# ----------------------------
answers =  [1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0,
            1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0,
            1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1,
            1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 
            0, 0, 0, 0, 0, 0]

correct = 0
for probability, answer in zip(probabilities, answers):
    if round(probability[0]) == answer:
        correct += 1

percentage_identified = (correct / len(answers)) * 100
print(f"Your model correctly identified {round(percentage_identified, 2)}% of the images of cats and dogs.")

if percentage_identified >= 63:
    print("You passed the challenge!")
else:
    print("You haven't passed yet. Try tuning the model (increase epochs, adjust layers).")
