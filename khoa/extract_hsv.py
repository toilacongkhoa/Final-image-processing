import argparse
from pathlib import Path

import cv2


def extract_hsv(file):
    image = cv2.imread(str(file))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Chia H, S, V lần lượt thành 18, 4 và 4 khoảng.
    histogram = cv2.calcHist([hsv], [0, 1, 2], None, [18, 4, 4], [0, 180, 0, 256, 0, 256])
    return (histogram / histogram.sum()).ravel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract HSV histograms from JPG images.")
    sample_dir = Path(__file__).parent / "train-samples"
    parser.add_argument("image_dir", type=Path, nargs="?", default=sample_dir)
    args = parser.parse_args()

    for file in sorted(args.image_dir.glob("*.jpg"), key=lambda file: int(file.stem)):
        features = extract_hsv(file)
        print(file.name, file.stem, features.shape)
