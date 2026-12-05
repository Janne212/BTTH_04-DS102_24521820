import numpy as np
import os
import cv2 as cv
import json
from pathlib import Path
from svm import SVM

BASE_DIR = r"E:\python_env_for_all\DS102\BTTH 04\data"

LABEL = {
    'art': 1,
    'architecture': -1
}

def get_data(split: str = "train", seed: int = 42):
    images, labels = [], []
    for folder in sorted(os.listdir(os.path.join(BASE_DIR, split))):
        label = LABEL[folder]
        for img_file in sorted(os.listdir(os.path.join(BASE_DIR, split, folder))):
            img_path = os.path.join(BASE_DIR, split, folder, img_file)
            img = cv.imread(img_path)
            img = cv.resize(img, (256, 256), interpolation=cv.INTER_NEAREST_EXACT)
            img = img.reshape(-1).astype(np.float32) / 255.0
            images.append(img)
            labels.append(label)

    X = np.stack(images)
    y = np.stack(labels)

    del images

    idx = np.random.RandomState(seed).permutation(len(X))
    X = X[idx]
    y = y[idx]

    return X, y

if __name__ == "__main__":
    print("Getting data...")
    X_train, y_train = get_data("train")
    X_test, y_test = get_data("test")

    print("Modeling...")
    model = SVM(
        C = 1.0 / len(X_train), 
        epochs = 100, 
        learning_rate = 1e-8
    )
    model.fit(X_train, y_train)
    metrics = model.evaluate(X_test, y_test)
    print("Result")
    for metric_name, value in metrics.items():
        print(f"{metric_name:<10}: {value:.4f}")
