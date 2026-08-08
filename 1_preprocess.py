import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

IMG_SIZE = 32

df = pd.read_csv("dataset/Train.csv")

images = []
labels = []

print("Loading Images...")

for _, row in df.iterrows():

    path = os.path.join("dataset", row["Path"])

    img = cv2.imread(path)

    if img is None:
        continue

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    images.append(img)
    labels.append(row["ClassId"])

X = np.array(images, dtype=np.float32) / 255.0
y = np.array(labels)

# Convert NHWC -> NCHW
X = X.transpose(0,3,1,2)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

np.save("dataset/X_train.npy", X_train)
np.save("dataset/X_val.npy", X_val)
np.save("dataset/y_train.npy", y_train)
np.save("dataset/y_val.npy", y_val)

print("Preprocessing Complete")
print("X_train:", X_train.shape)
print("X_val:", X_val.shape)