import argparse
from pathlib import Path

import cv2

from extract_hsv import extract_hsv


MODEL_PATH = Path(__file__).parent / "train-samples" / "svm_hsv.xml"


def predict(svm, image_path):
    features = extract_hsv(image_path).reshape(1, -1)
    _, labels = svm.predict(features)
    return int(labels[0, 0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict a banknote denomination.")
    parser.add_argument("image", type=Path)
    args = parser.parse_args()

    svm = cv2.ml.SVM_load(str(MODEL_PATH))
    print(predict(svm, args.image))
