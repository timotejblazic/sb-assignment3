import sys
from pathlib import Path

import cv2


def load_detector():
    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError(
            'Ta različica OpenCV nima CascadeClassifier. Namesti paket "opencv-python>=4.8,<5".'
        )
    path = Path(__file__).with_name("haarcascade_frontalface_default.xml")
    cascade = cv2.CascadeClassifier(str(path))
    if cascade.empty():
        raise RuntimeError(f"Kaskade ni mogoče naložiti: {path}")
    return cascade


def detect_faces(cascade, image, scale_factor=1.05, min_neighbors=5):
    return cascade.detectMultiScale(
        image, scaleFactor=scale_factor, minNeighbors=min_neighbors
    )


def main(filename):
    image = cv2.imread(filename)
    if image is None:
        raise FileNotFoundError(filename)
    for x, y, w, h in detect_faces(load_detector(), image):
        cv2.rectangle(image, (x, y), (x + w, y + h), (128, 255, 0), 4)
    if not cv2.imwrite(filename + ".detected.jpg", image):
        raise OSError(f"Slike ni mogoče shraniti: {filename}.detected.jpg")


if __name__ == "__main__":
    main(sys.argv[1])
