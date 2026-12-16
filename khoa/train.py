import csv
import cv2
import numpy as np

from extract import extract_hog_hsv, extract_hog, extract_hsv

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
    with open(train_dir / "labels.csv", encoding="utf-8-sig", newline="") as labels_file:
        label_rows = list(csv.DictReader(labels_file))
    # lấy dòng đầu làm tên cột, lưu thành danh sách

    denomination_labels = []
    feature_vectors = []
    for label_row in label_rows:
        image_path = train_dir / label_row["filename"]
        denomination_labels.append(int(label_row["denomination_vnd"]))
        feature_vectors.append(extract_features(image_path))
    training_labels = np.array(denomination_labels, dtype=np.int32)
    training_features = np.array(feature_vectors, dtype=np.float32)
    # tạo cặp gồm nhãn mệnh giá và vector đặc trưng của ảnh để huấn luyện

    classifier.train(training_features, cv2.ml.ROW_SAMPLE, training_labels)
    # Mỗi hàng trong training_features có một nhãn mệnh giá tương ứng trong training_labels.

    model_path.parent.mkdir(parents=True, exist_ok=True)
    # tạo thư mục chứa file mô hình

    classifier.save(str(model_path))

def train_svm_hog(train_dir, output_dir):
    _train_model(train_dir, output_dir / "svm_hog.xml", extract_hog, create_svm())

def train_svm_hsv(train_dir, output_dir):
    _train_model(train_dir, output_dir / "svm_hsv.xml", extract_hsv, create_svm())

def train_svm_hog_hsv(train_dir, output_dir):
    _train_model(train_dir, output_dir / "svm_hog_hsv.xml", extract_hog_hsv, create_svm())

def train_knn_hog(train_dir, output_dir):
    _train_model(train_dir, output_dir / "knn_hog.xml", extract_hog, create_knn())

def train_knn_hsv(train_dir, output_dir):
    _train_model(train_dir, output_dir / "knn_hsv.xml", extract_hsv, create_knn())

def train_knn_hog_hsv(train_dir, output_dir):
    _train_model(train_dir, output_dir / "knn_hog_hsv.xml", extract_hog_hsv, create_knn())
