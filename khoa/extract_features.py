import argparse
from pathlib import Path

import numpy as np

from extract_hog import extract_hog
from extract_hsv import extract_hsv

def normalize_l2(features):
    norm = np.linalg.norm(features)
    # tính độ dài L2 của vector
    if norm == 0:
        return features
    return features / norm
# đưa một vector về độ dài L2 bằng 1, cân bằng độ lớn của hai nhóm đầu vào
# SVM và KNN đều dựa vào khoảng cách giữa các vector. Khoảng cách này được cộng dồn từ mọi chiều, nên phần nào có tổng độ lớn lớn hơn thì quyết định phần lớn kết quả.



def extract_features(file):
    hog_features = normalize_l2(extract_hog(file))
    hsv_features = normalize_l2(extract_hsv(file))
    return np.concatenate((hog_features, hsv_features))
# output là mảng 3.780 + 288 = 4.068 giá trị


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract HOG and HSV features from a banknote image.")
    parser.add_argument("image", type=Path)
    args = parser.parse_args()

    features = extract_features(args.image)
    print(args.image.name, features.shape)
