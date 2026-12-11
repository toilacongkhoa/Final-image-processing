import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from predict_svm import MODEL_PATH, predict


parser = argparse.ArgumentParser(description="Evaluate SVM on labeled test images.")
parser.add_argument("test_dir", type=Path)
args = parser.parse_args()

with (args.test_dir / "labels.csv").open(encoding="utf-8-sig", newline="") as file:
    rows = list(csv.DictReader(file))

svm = cv2.ml.SVM_load(str(MODEL_PATH))
actual = np.array([int(row["denomination_vnd"]) for row in rows])
predicted = np.array([predict(svm, args.test_dir / row["filename"]) for row in rows])
classes = np.union1d(actual, predicted)

precision = []
recall = []
f1 = []
for label in classes:
    actual_class = actual == label
    predicted_class = predicted == label
    correct = np.count_nonzero(actual_class & predicted_class)
    actual_count = np.count_nonzero(actual_class)
    predicted_count = np.count_nonzero(predicted_class)
    precision.append(correct / max(predicted_count, 1))
    recall.append(correct / max(actual_count, 1))
    f1.append(2 * correct / (actual_count + predicted_count))

print(f"Accuracy:  {np.mean(actual == predicted):.2%}")
print(f"Precision: {np.mean(precision):.2%} (macro)")
print(f"Recall:    {np.mean(recall):.2%} (macro)")
print(f"F1-score:  {np.mean(f1):.2%} (macro)")
