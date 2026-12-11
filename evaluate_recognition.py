"""Eksperiment II: prepoznavanje oseb na celotnih testnih fotografijah."""

import csv
from pathlib import Path

import cv2
import numpy as np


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


def extract_features(images):
    hog = cv2.HOGDescriptor((SIZE, SIZE), (16, 16), (8, 8), (8, 8), 9)
    sift = cv2.SIFT_create()
    grid = [cv2.KeyPoint(x, y, 12, 0) for y in range(8, SIZE, 16) for x in range(8, SIZE, 16)]
    features = {"LBP": [], "HOG": [], "Dense SIFT": []}
    for idx, _ in images:
        path = DATA / "CelebA-HQ-small" / f"{idx}.jpg"
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise OSError(f"Slike ni mogoče prebrati: {path}")
        image = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        features["LBP"].append(spatial_lbp(image))
        features["HOG"].append(hog.compute(image).ravel())
        _, descriptors = sift.compute(image, grid)
        # RootSIFT: vsak lokalni histogram posebej normaliziramo in korenimo.
        descriptors /= np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-12)
        features["Dense SIFT"].append(np.sqrt(descriptors).ravel())
    return features


def identification_ranks(vectors, labels):
    vectors = np.asarray(vectors, dtype=np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    similarities = vectors @ vectors.T
    np.fill_diagonal(similarities, -np.inf)
    # Osebo predstavlja najbolj podobna druga fotografija te osebe.
    identities, counts = np.unique(labels, return_counts=True)
    if np.any(counts < 2):
        raise ValueError("Vsaka testna oseba potrebuje vsaj dve fotografiji.")
    scores = np.column_stack([similarities[:, labels == identity].max(axis=1) for identity in identities])
    order = np.argsort(-scores, axis=1, kind="stable")
    return (identities[order] == labels[:, None]).argmax(axis=1) + 1


def main():
    images = test_images()
    labels = np.array([identity for _, identity in images])
    features = extract_features(images)
    output = ROOT / "output" / "whole_images"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cmc.csv").open("w", newline="") as cmc_file, (output / "metrics.csv").open("w", newline="") as metrics_file:
        cmc, metrics = csv.writer(cmc_file), csv.writer(metrics_file)
        cmc.writerow(["method", "rank", "accuracy"])
        metrics.writerow(["method", "queries", "identities", "rank1_correct", "rank5_correct", "rank1", "rank5"])
        for method, vectors in features.items():
            ranks = identification_ranks(vectors, labels)
            identity_count = len(np.unique(labels))
            for rank in range(1, identity_count + 1):
                cmc.writerow([method, rank, (ranks <= rank).mean()])
            first, fifth = (ranks == 1).sum(), (ranks <= 5).sum()
            metrics.writerow([method, len(images), identity_count, first, fifth, first / len(images), fifth / len(images)])
            print(f"{method}: Rank-1 {first}/{len(images)}, Rank-5 {fifth}/{len(images)}")


if __name__ == "__main__":
    main()
