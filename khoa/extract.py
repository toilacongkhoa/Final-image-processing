import cv2
import numpy as np

def normalize_l2(features):
    norm = np.linalg.norm(features)
    # tính độ dài L2 của vector
    if norm == 0:
        return features
    return features / norm
# đưa một vector về độ dài L2 bằng 1, cân bằng độ lớn của hai nhóm đầu vào
# SVM và KNN đều dựa vào khoảng cách giữa các vector. Khoảng cách này được cộng dồn từ mọi chiều, nên phần nào có tổng độ lớn lớn hơn thì quyết định phần lớn kết quả.

def extract_hog(file):
    hog = cv2.HOGDescriptor((128, 64), (16, 16), (8, 8), (8, 8), 9)
    # (128, 64) là kích thước ảnh dùng để tính HOG (rộng × cao).
    # (16, 16) là kích thước mỗi block, gồm 4 cell xếp thành ô 2 × 2.
    # (8, 8) thứ nhất là bước trượt block. Hai block liền nhau chồng lên nhau 8 pixel.
    # (8, 8) thứ hai là kích thước mỗi cell.
    # Mỗi cell có 9 nhóm hướng, mỗi nhóm rộng 20°. Hai gradient lệch nhau 180° được xem là cùng hướng(hướng gradient không dấu). Ví dụ, hai góc 0° và 180°
    gray = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    # output imread là mảng 2 chiều. Mỗi phần tử là độ sáng của một pixel, từ 0 đến 255
    resized = cv2.resize(gray, hog.winSize)
    return hog.compute(resized).ravel()
# output là mảng 1 chiều 3780 số

def extract_hsv(file):
    image = cv2.imread(str(file))
    # output imread là mảng 3 chiều. Một bảng 2 chiều gồm các pixel, mỗi ô chứa 3 số BGR
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # chuyển BGR qua HSV
    histogram = cv2.calcHist([hsv], [0, 1, 2], None, [18, 4, 4], [0, 180, 0, 256, 0, 256])
    # đếm số pixel rơi vào từng nhóm kết hợp H, S và V.
    # [hsv]: Danh sách ảnh đầu vào. Ở đây có một ảnh HSV.
    # [0, 1, 2]: Dùng cả ba kênh: 0 là H, 1 là S, 2 là V.
    # None: Tính trên toàn bộ ảnh. Nếu truyền mặt nạ, chỉ các pixel được chọn mới được đếm.
    # [18, 4, 4]: Chia H thành 18 nhóm, S thành 4 nhóm, V thành 4 nhóm.
    # [0, 180, 0, 256, 0, 256]: Ba cặp khoảng giá trị: H từ 0 đến 179, S và V từ 0 đến 255. Cận trên 180 và 256 không được tính vào khoảng.
    return (histogram / histogram.sum()).ravel()
# output là mảng 1 chiều 288 số

def extract_features(file):
    hog_features = normalize_l2(extract_hog(file))
    hsv_features = normalize_l2(extract_hsv(file))
    return np.concatenate((hog_features, hsv_features))
# output là mảng 3.780 + 288 = 4.068 giá trị
