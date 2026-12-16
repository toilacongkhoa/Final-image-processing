import csv
import cv2
import numpy as np

def load_labeled_features(image_dir, extract_features):
    labels = []
    features = []
    with open(str(image_dir) + "/labels.csv", encoding="utf-8-sig", newline="") as labels_file:
        for row in csv.DictReader(labels_file):
        # lấy dòng đầu làm tên cột, lưu thành danh sách
            image_path = str(image_dir) + "/" + row["filename"]
            labels.append(int(row["denomination_vnd"]))
            features.append(extract_features(image_path))
    labels = np.array(labels, dtype=np.int32)
    features = np.array(features, dtype=np.float32)
    return labels, features
# tạo cặp gồm nhãn mệnh giá và vector đặc trưng của ảnh

def l2_normalize(feature_vector):
    vector_norm = np.linalg.norm(feature_vector)
    # tính độ dài L2 của vector

    return feature_vector / vector_norm
# đưa một vector về độ dài L2 bằng 1, cân bằng độ lớn của hai nhóm đầu vào
# SVM và KNN đều dựa vào khoảng cách giữa các vector. Khoảng cách này được cộng dồn từ mọi chiều, nên phần nào có tổng độ lớn lớn hơn thì quyết định phần lớn kết quả.

def extract_hog(image_path):
    hog_descriptor = cv2.HOGDescriptor((128, 64), (16, 16), (8, 8), (8, 8), 9)
    # (128, 64) là kích thước ảnh dùng để tính HOG (rộng × cao).
    # (16, 16) là kích thước mỗi block, gồm 4 cell xếp thành ô 2 × 2.
    # (8, 8) thứ nhất là bước trượt block. Hai block liền nhau chồng lên nhau 8 pixel.
    # (8, 8) thứ hai là kích thước mỗi cell.
    # Mỗi cell có 9 nhóm hướng, mỗi nhóm rộng 20°. Hai gradient lệch nhau 180° được xem là cùng hướng(hướng gradient không dấu). Ví dụ, hai góc 0° và 180°

    gray_image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    # output imread là mảng 2 chiều. Mỗi phần tử là độ sáng của một pixel, từ 0 đến 255

    resized_image = cv2.resize(gray_image, hog_descriptor.winSize)

    return hog_descriptor.compute(resized_image).ravel()
# output là mảng 1 chiều 3780 số

def extract_hsv(image_path):
    bgr_image = cv2.imread(str(image_path))
    # output imread là mảng 3 chiều. Một bảng 2 chiều gồm các pixel, mỗi ô chứa 3 số BGR

    hsv_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    # chuyển BGR qua HSV

    hsv_histogram = cv2.calcHist([hsv_image], [0, 1, 2], None, [18, 4, 4], [0, 180, 0, 256, 0, 256])
    # đếm số pixel rơi vào từng nhóm kết hợp H, S và V.
    # [hsv_image]: Danh sách ảnh đầu vào. Ở đây có một ảnh HSV.
    # [0, 1, 2]: Dùng cả ba kênh: 0 là H, 1 là S, 2 là V.
    # None: Tính trên toàn bộ ảnh. Nếu truyền mặt nạ, chỉ các pixel được chọn mới được đếm.
    # [18, 4, 4]: Chia H thành 18 nhóm, S thành 4 nhóm, V thành 4 nhóm.
    # [0, 180, 0, 256, 0, 256]: Ba cặp khoảng giá trị: H từ 0 đến 179, S và V từ 0 đến 255. Cận trên 180 và 256 không được tính vào khoảng.

    return (hsv_histogram / hsv_histogram.sum()).ravel()
# output là mảng 1 chiều 288 số

def extract_hog_hsv(image_path):
    hog_features = l2_normalize(extract_hog(image_path))
    hsv_features = l2_normalize(extract_hsv(image_path))
    return np.concatenate((hog_features, hsv_features))
# output là mảng 3.780 + 288 = 4.068 giá trị
