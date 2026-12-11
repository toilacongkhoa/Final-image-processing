from evaluate_svm import evaluate, read_test_dir
from predict_hsv import MODEL_PATH, predict


if __name__ == "__main__":
    test_dir = read_test_dir("Evaluate HSV + SVM on labeled test images.")
    evaluate(test_dir, MODEL_PATH, predict, "svm-hsv-results.txt")
