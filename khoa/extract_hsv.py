import argparse
from pathlib import Path

import cv2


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

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract HSV histograms from JPG images.")
    sample_dir = Path(__file__).parent / "train-samples"
    parser.add_argument("image_dir", type=Path, nargs="?", default=sample_dir)
    args = parser.parse_args()

    for file in sorted(args.image_dir.glob("*.jpg"), key=lambda file: int(file.stem)):
        features = extract_hsv(file)
        print(file.name, file.stem, features.shape)
