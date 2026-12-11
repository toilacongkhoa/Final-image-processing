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

summary = (
    f"Accuracy:  {np.mean(actual == predicted):.2%}\n"
    f"Precision: {np.mean(precision):.2%} (macro)\n"
    f"Recall:    {np.mean(recall):.2%} (macro)\n"
    f"Macro F1:  {np.mean(f1):.2%}"
)
header = "Denomination (VND)   Precision      Recall    F1-score"
class_scores = "\n".join(
    f"{label:>18}  {p:>10.2%}  {r:>10.2%}  {score:>10.2%}"
    for label, p, r, score in zip(classes, precision, recall, f1)
)
report = f"{summary}\n\n{header}\n{class_scores}\n"

report_path = args.test_dir / "svm-results.txt"
report_path.write_text(report, encoding="utf-8")
print(summary)
print(f"Saved {report_path}")
