import cv2

from extract import extract_hog, extract_hsv, extract_hog_hsv

EXTRACTORS = {
    "hog": extract_hog,
    "hsv": extract_hsv,
    "hog_hsv": extract_hog_hsv,
}

MODEL_NAMES = (
    "svm_hog",
    "svm_hsv",
    "svm_hog_hsv",
    "knn_hog",
    "knn_hsv",
    "knn_hog_hsv",
)

def predict_features(features, model_name, model_dir):
    classifier_name, _ = model_name.split("_", 1)
    features = features.reshape(1, -1)
    # biến vector một chiều thành mảng hai chiều có đúng một hàng.

    if classifier_name == "svm":
        svm = cv2.ml.SVM_load(str(model_dir) + "/" + model_name + ".xml")
        # nạp mô hình đã huấn luyện từ file XML để dùng lại

        _, labels = svm.predict(features)
        # dự đoán

    else:
        knn = cv2.ml.KNearest_load(str(model_dir) + "/" + model_name + ".xml")
        # nạp mô hình đã huấn luyện từ file XML để dùng lại

        _, labels, _, _ = knn.findNearest(features, knn.getDefaultK())
        # dự đoán

    return int(labels[0, 0])

def predict(image_path, model_name, model_dir):
    _, feature_name = model_name.split("_", 1)
    features = EXTRACTORS[feature_name](image_path)
    return predict_features(features, model_name, model_dir)