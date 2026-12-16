import numpy as np

from src.extract import load_labeled_features
from src.predict import EXTRACTORS, predict_features

def evaluate(test_dir, model_name, model_dir, report_dir):
    _, feature_name = model_name.split("_", 1)
    actual, test_features = load_labeled_features(test_dir, EXTRACTORS[feature_name])

    predicted_labels = []
    for features in test_features:
        predicted_labels.append(predict_features(features, model_name, model_dir))
    predicted = np.array(predicted_labels)

    write_report(actual, predicted, str(report_dir) + "/" + model_name + "-results.txt")

def write_report(actual, predicted, report_path):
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

    with open(report_path, "w", encoding="utf-8") as report_file:
        report_file.write(report)
    print(summary)
    print(f"Saved {report_path}")
