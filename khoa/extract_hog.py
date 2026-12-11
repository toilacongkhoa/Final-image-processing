import argparse
from pathlib import Path

import cv2

sample_dir = Path(__file__).parent / "train-samples"
hog = cv2.HOGDescriptor((128, 64), (16, 16), (8, 8), (8, 8), 9)

def extract_hog(file):
    gray = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    resized = cv2.resize(gray, (128, 64))
    return hog.compute(resized).ravel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract HOG features from JPG images.")
    parser.add_argument("image_dir", type=Path, nargs="?", default=sample_dir)
    args = parser.parse_args()

    for file in sorted(args.image_dir.glob("*.jpg"), key=lambda file: int(file.stem)):
        features = extract_hog(file)
        print(file.name, file.stem, features.shape)
        # print(features.tolist())
