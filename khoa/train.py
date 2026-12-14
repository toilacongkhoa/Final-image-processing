import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from extract import extract_features, extract_hog, extract_hsv


def train_models(train_dir, output_dir):
    with (train_dir / "labels.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    images = [train_dir / row["filename"] for row in rows]
    labels = np.array([int(row["denomination_vnd"]) for row in rows], dtype=np.int32)
    output_dir.mkdir(parents=True, exist_ok=True)

    extractors = {
        "hog": extract_hog,
        "hsv": extract_hsv,
        "hog_hsv": extract_features,
    }
    for name, extractor in extractors.items():
        features = np.array([extractor(image) for image in images], dtype=np.float32)

        svm = cv2.ml.SVM_create()
        svm.setType(cv2.ml.SVM_C_SVC)
        svm.setKernel(cv2.ml.SVM_LINEAR)
        svm.train(features, cv2.ml.ROW_SAMPLE, labels)

        model_path = output_dir / f"svm_{name}.xml"
        svm.save(str(model_path))
        print(f"Saved {model_path} ({len(labels)} images, {features.shape[1]} features)")


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train SVM models for HOG, HSV and HOG + HSV.")
    parser.add_argument("--train-dir", type=Path, default=project_dir / "train-samples")
    parser.add_argument("--output-dir", type=Path, default=project_dir / "models")
    args = parser.parse_args()

    train_models(args.train_dir, args.output_dir)
