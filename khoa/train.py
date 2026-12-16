import csv
import cv2
import numpy as np

from extract import extract_hog_hsv, extract_hog, extract_hsv

import argparse
from pathlib import Path

def _train_model(train_dir, model_path, extractor):
    with open(train_dir / "labels.csv", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    # lấy dòng đầu làm tên cột, lưu thành danh sách

    label_list = []
    feature_list = []
    for row in rows:
        label_list.append(int(row["denomination_vnd"]))
        feature_list.append(extractor(train_dir / row["filename"]))
    label_list = np.array(label_list, dtype=np.int32)
    feature_list = np.array(feature_list, dtype=np.float32)
    # tạo cặp gồm nhãn mệnh giá và vector đặc trưng của ảnh để huấn luyện

    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    # Phân loại có giám sát, dùng tham số C để điều chỉnh mức phạt lỗi.

    svm.setKernel(cv2.ml.SVM_LINEAR)
    # Học ranh giới tuyến tính từ vector đặc trưng.

    svm.train(feature_list, cv2.ml.ROW_SAMPLE, label_list)
    # huấn luyện mô hình, mỗi hàng trong feature_list là vector của một ảnh, còn label_list chứa mệnh giá thật theo cùng thứ tự.

    model_path.parent.mkdir(parents=True, exist_ok=True)
    # tạo thư mục chứa file mô hình

    svm.save(str(model_path))
    print(f"Saved {model_path} ({len(label_list)} images, {feature_list.shape[1]} features)")


def train_hog(train_dir, output_dir):
    _train_model(train_dir, output_dir / "svm_hog.xml", extract_hog)


def train_hsv(train_dir, output_dir):
    _train_model(train_dir, output_dir / "svm_hsv.xml", extract_hsv)


def train_hog_hsv(train_dir, output_dir):
    _train_model(train_dir, output_dir / "svm_hog_hsv.xml", extract_hog_hsv)


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train SVM models for HOG, HSV and HOG + HSV.")
    parser.add_argument("--train-dir", type=Path, default=project_dir / "train-samples")
    parser.add_argument("--output-dir", type=Path, default=project_dir / "train-samples")
    args = parser.parse_args()

    train_hog(args.train_dir, args.output_dir)
    train_hsv(args.train_dir, args.output_dir)
    train_hog_hsv(args.train_dir, args.output_dir)
