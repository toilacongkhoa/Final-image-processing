import argparse
import csv
from pathlib import Path

import numpy as np

from evaluate_svm import write_report
from predict import MODEL_NAMES, predict


MODEL_DIR = Path(__file__).parent / "train-samples"


def evaluate(test_dir, model_name, model_dir):
    with (test_dir / "labels.csv").open(encoding="utf-8-sig", newline="") as labels_file:
        rows = list(csv.DictReader(labels_file))

    actual = np.array([int(row["denomination_vnd"]) for row in rows])
    predicted = np.array([predict(test_dir / row["filename"], model_name, model_dir) for row in rows])
    write_report(actual, predicted, test_dir / f"{model_name}-results.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a banknote recognition model.")
    parser.add_argument("test_dir", type=Path)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()

    evaluate(args.test_dir, args.model, args.model_dir)
