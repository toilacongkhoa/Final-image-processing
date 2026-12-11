import csv
from pathlib import Path

import cv2
import numpy as np

from extract_hog import extract_hog

train_dir = Path(__file__).parent / "train-samples"
with (train_dir / "labels.csv").open(encoding="utf-8-sig", newline="") as file:
    rows = list(csv.DictReader(file))

X = np.array([extract_hog(train_dir / row["filename"]) for row in rows], dtype=np.float32)
y = np.array([int(row["denomination_vnd"]) for row in rows], dtype=np.int32)

svm = cv2.ml.SVM_create()
svm.setType(cv2.ml.SVM_C_SVC)
svm.setKernel(cv2.ml.SVM_LINEAR)
svm.train(X, cv2.ml.ROW_SAMPLE, y)

model_path = train_dir / "svm_hog.xml"
svm.save(str(model_path))
print(f"Saved {model_path.name} ({len(y)} training images)")
