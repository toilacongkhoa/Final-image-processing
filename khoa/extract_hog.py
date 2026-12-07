from pathlib import Path

import cv2

sample_dir = Path(__file__).parent / "test-samples"
hog = cv2.HOGDescriptor((128, 64), (16, 16), (8, 8), (8, 8), 9)

for file in sorted(sample_dir.glob("*.jpg"), key=lambda file: int(file.stem)):
    gray = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    resized = cv2.resize(gray, (128, 64))
    features = hog.compute(resized).ravel()
    print(file.name, file.stem, features.shape)
