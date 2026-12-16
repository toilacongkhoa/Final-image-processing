import cv2

from src.extract import extract_hog_hsv, extract_hog, extract_hsv, load_labeled_features

def create_svm():
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    # Phân loại có giám sát, dùng tham số C để điều chỉnh mức phạt lỗi.

    svm.setKernel(cv2.ml.SVM_LINEAR)
    # Học ranh giới tuyến tính từ vector đặc trưng.

    return svm

def create_knn():
    knn = cv2.ml.KNearest_create()
    knn.setIsClassifier(True)
    # chế độ phân loại. chọn nhãn theo phiếu của các hàng xóm gần nhất.

    knn.setDefaultK(1)
    # K = 1

    return knn

def _train_model(train_dir, model_path, extract_features, classifier):
    training_labels, training_features = load_labeled_features(train_dir, extract_features)
    classifier.train(training_features, cv2.ml.ROW_SAMPLE, training_labels)
    # Mỗi hàng trong training_features có một nhãn mệnh giá tương ứng trong training_labels.

    classifier.save(model_path)

def train_svm_hog(train_dir, output_dir):
    _train_model(train_dir, str(output_dir) + "/svm_hog.xml", extract_hog, create_svm())

def train_svm_hsv(train_dir, output_dir):
    _train_model(train_dir, str(output_dir) + "/svm_hsv.xml", extract_hsv, create_svm())

def train_svm_hog_hsv(train_dir, output_dir):
    _train_model(train_dir, str(output_dir) + "/svm_hog_hsv.xml", extract_hog_hsv, create_svm())

def train_knn_hog(train_dir, output_dir):
    _train_model(train_dir, str(output_dir) + "/knn_hog.xml", extract_hog, create_knn())

def train_knn_hsv(train_dir, output_dir):
    _train_model(train_dir, str(output_dir) + "/knn_hsv.xml", extract_hsv, create_knn())

def train_knn_hog_hsv(train_dir, output_dir):
    _train_model(train_dir, str(output_dir) + "/knn_hog_hsv.xml", extract_hog_hsv, create_knn())

def train_all(train_dir, output_dir):
    train_svm_hog(train_dir, output_dir)
    train_svm_hsv(train_dir, output_dir)
    train_svm_hog_hsv(train_dir, output_dir)
    train_knn_hog(train_dir, output_dir)
    train_knn_hsv(train_dir, output_dir)
    train_knn_hog_hsv(train_dir, output_dir)
