"""Prepoznavanje oseb na celotnih fotografijah ali na zaznanih obrazih (--detected)."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from detector import detect_faces, load_detector


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
SIZE = 128


def test_images():
    images = {}
    with (DATA / "CelebA-HQ-small.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["split"] == "test":
                # Več anotacij iste fotografije predstavlja eno samo poizvedbo.
                idx, identity = int(row["idx"]), int(row["identity"])
                if images.setdefault(idx, identity) != identity:
                    raise ValueError(f"Slika {idx} ima več različnih identitet.")
    return sorted(images.items())


def spatial_lbp(image):
    # Osem sosedov v krogu. Enakomerni vzorci imajo največ dva prehoda 0/1.
    padded = cv2.copyMakeBorder(image, 1, 1, 1, 1, cv2.BORDER_REFLECT_101)
    bits = np.stack([
        padded[y:y + SIZE, x:x + SIZE] >= image
        for y, x in [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    ])
    transitions = (bits != np.roll(bits, 1, axis=0)).sum(axis=0)
    codes = np.where(transitions <= 2, bits.sum(axis=0), 9)
    cells = []
    for y in range(0, SIZE, 16):
        for x in range(0, SIZE, 16):
            histogram = np.bincount(codes[y:y + 16, x:x + 16].ravel(), minlength=10)
            cells.append(np.sqrt(histogram / histogram.sum()))
    return np.concatenate(cells)


def extract_features(images, detection=None):
    hog = cv2.HOGDescriptor((SIZE, SIZE), (16, 16), (8, 8), (8, 8), 9)
    sift = cv2.SIFT_create()
    grid = [cv2.KeyPoint(x, y, 12, 0) for y in range(8, SIZE, 16) for x in range(8, SIZE, 16)]
    features = {"LBP": [], "HOG": [], "Dense SIFT": []}
    used = []
    crop_log = []
    if detection is not None:
        cascade = load_detector()
    for position, (idx, _) in enumerate(images):
        path = DATA / "CelebA-HQ-small" / f"{idx}.jpg"
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise OSError(f"Slike ni mogoče prebrati: {path}")
        if detection is not None:
            boxes = detect_faces(cascade, image, detection["scale_factor"], detection["min_neighbors"])
            if not len(boxes):
                crop_log.append((idx, 0, "", "", "", ""))
                continue
            # Pri portretu izberemo največjo zaznavo, brez vpogleda v anotacije.
            x, y, w, h = max((tuple(map(int, box)) for box in boxes),
                             key=lambda b: (b[2] * b[3], -b[1], -b[0]))
            crop_log.append((idx, len(boxes), x, y, w, h))
            image = image[y:y+h, x:x+w]
        used.append(position)
        image = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        features["LBP"].append(spatial_lbp(image))
        features["HOG"].append(hog.compute(image).ravel())
        _, descriptors = sift.compute(image, grid)
        # RootSIFT: vsak lokalni histogram posebej normaliziramo in korenimo.
        descriptors /= np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-12)
        features["Dense SIFT"].append(np.sqrt(descriptors).ravel())
    return features, np.array(used, dtype=int), crop_log


def identification_ranks(vectors, labels):
    vectors = np.asarray(vectors, dtype=np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    similarities = vectors @ vectors.T
    np.fill_diagonal(similarities, -np.inf)
    # Osebo predstavlja najbolj podobna druga fotografija te osebe.
    identities, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    scores = np.column_stack([similarities[:, labels == identity].max(axis=1) for identity in identities])
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = (identities[order] == labels[:, None]).argmax(axis=1) + 1
    # Če osebi ostane le poizvedba, njene identitete v galeriji ni.
    return np.where(counts[inverse] > 1, ranks, np.inf)


def main(detected=False):
    images = test_images()
    labels = np.array([identity for _, identity in images])
    detection = None
    if detected:
        saved = json.loads((ROOT / "output" / "detection.json").read_text())
        detection = max(saved["train"], key=lambda row: (row["f1"], row["mean_iou"]))
        print(f"scaleFactor={detection['scale_factor']} minNeighbors={detection['min_neighbors']}", flush=True)
    features, used, crop_log = extract_features(images, detection)
    output = ROOT / "output" / ("detected_faces" if detected else "whole_images")
    output.mkdir(parents=True, exist_ok=True)
    if detected:
        with (output / "detections.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["idx", "num_detections", "x", "y", "width", "height"])
            writer.writerows(crop_log)
        print(f"Slike z zaznavo: {len(used)}/{len(images)}")
    with (output / "cmc.csv").open("w", newline="") as cmc_file, (output / "metrics.csv").open("w", newline="") as metrics_file:
        cmc, metrics = csv.writer(cmc_file), csv.writer(metrics_file)
        cmc.writerow(["method", "rank", "accuracy"])
        metrics.writerow(["method", "queries", "identities", "rank1_correct", "rank5_correct", "rank1", "rank5"])
        for method, vectors in features.items():
            # V imenovalcu ostanejo vse poizvedbe, tudi slike brez zaznave.
            ranks = np.full(len(images), np.inf)
            if len(used):
                ranks[used] = identification_ranks(vectors, labels[used])
            identity_count = len(np.unique(labels))
            for rank in range(1, identity_count + 1):
                cmc.writerow([method, rank, (ranks <= rank).mean()])
            first, fifth = (ranks == 1).sum(), (ranks <= 5).sum()
            metrics.writerow([method, len(images), identity_count, first, fifth, first / len(images), fifth / len(images)])
            print(f"{method}: Rank-1 {first}/{len(images)}, Rank-5 {fifth}/{len(images)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detected", action="store_true", help="Uporabi izreze detektorja Viola–Jones.")
    main(parser.parse_args().detected)
