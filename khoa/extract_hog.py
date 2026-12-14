import argparse
from pathlib import Path

import cv2

sample_dir = Path(__file__).parent / "train-samples"
hog = cv2.HOGDescriptor((128, 64), (16, 16), (8, 8), (8, 8), 9)
# (128, 64) là kích thước ảnh dùng để tính HOG (rộng × cao).
# (16, 16) là kích thước mỗi block, gồm 4 cell xếp thành ô 2 × 2.
# (8, 8) thứ nhất là bước trượt block. Hai block liền nhau chồng lên nhau 8 pixel.
# (8, 8) thứ hai là kích thước mỗi cell.
# Mỗi cell có 9 nhóm hướng, mỗi nhóm rộng 20°. Hai gradient lệch nhau 180° được xem là cùng hướng(hướng gradient không dấu). Ví dụ, hai góc 0° và 180°

def extract_hog(file):
    gray = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    # output imread là mảng 2 chiều. Mỗi phần tử là độ sáng của một pixel, từ 0 đến 255
    resized = cv2.resize(gray, (128, 64))
    # kéo giãn hoặc co toàn bộ ảnh cho vừa kích thước
    return hog.compute(resized).ravel()
# output là mảng 1 chiều 3780 số


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract HOG features from JPG images.")
    parser.add_argument("image_dir", type=Path, nargs="?", default=sample_dir)
    args = parser.parse_args()

    for file in sorted(args.image_dir.glob("*.jpg"), key=lambda file: int(file.stem)):
        features = extract_hog(file)
        print(file.name, file.stem, features.shape)
        # print(features.tolist())
