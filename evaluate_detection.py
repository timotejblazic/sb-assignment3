"""Primerjava nastavitev Viola–Jones na učni množici in končna ocena na testni."""

import csv
import json
from pathlib import Path

import cv2

from detector import detect_faces, load_detector


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
IOU_THRESHOLD = 0.5


def load_annotations():
    splits = {"train": {}, "test": {}}
    with (DATA / "CelebA-HQ-small.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            boxes = splits[row["split"]].setdefault(row["idx"], [])
            boxes.append(tuple(int(row[key]) for key in ("x_1", "y_1", "width", "height")))
    return splits


def visible_box(box, width, height):
    x, y, w, h = box
    return max(0, x), max(0, y), min(width, x + w), min(height, y + h)


def iou(a, b):
    # Koordinate so (levo, zgoraj, desno, spodaj).
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)


def match_boxes(truth, predicted):
    # Vsak pravokotnik lahko uporabimo samo enkrat. Neujemanje prispeva IoU 0.
    pairs = sorted(
        ((iou(a, b), i, j) for i, a in enumerate(truth) for j, b in enumerate(predicted)),
        reverse=True,
    )
    scores = [0.0] * len(truth)
    used = set()
    for score, i, j in pairs:
        if score == 0:
            break
        if scores[i] == 0 and j not in used:
            scores[i] = score
            used.add(j)
    return scores


def evaluate(cascade, annotations, scale_factor, min_neighbors):
    scores = []
    predictions = 0
    for idx, boxes in annotations.items():
        path = DATA / "CelebA-HQ-small" / f"{idx}.jpg"
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise OSError(f"Slike ni mogoče prebrati: {path}")
        height, width = image.shape
        truth = [visible_box(box, width, height) for box in boxes]
        found = detect_faces(cascade, image, scale_factor, min_neighbors)
        predicted = [visible_box(tuple(map(int, box)), width, height) for box in found]
        scores.extend(match_boxes(truth, predicted))
        predictions += len(predicted)
    tp = sum(score >= IOU_THRESHOLD for score in scores)
    return {
        "scale_factor": scale_factor, "min_neighbors": min_neighbors,
        "images": len(annotations), "annotations": len(scores),
        "tp": tp, "fp": predictions - tp, "fn": len(scores) - tp,
        "mean_iou": sum(scores) / len(scores),
        "precision": tp / predictions if predictions else 0.0,
        "recall": tp / len(scores), "f1": 2 * tp / (predictions + len(scores)),
    }


def tune_and_test(cascade, splits, train):
    results = {(row["scale_factor"], row["min_neighbors"]): row for row in train}

    def measure(factor, neighbors):
        key = (factor, neighbors)
        if key not in results:
            row = evaluate(cascade, splits["train"], factor, neighbors)
            results[key] = row
            train.append(row)
            print(f"train {factor=} {neighbors=} F1={row['f1']:.4f} IoU={row['mean_iou']:.4f}", flush=True)
        return results[key]

    for factor in (1.05, 1.10):
        for neighbors in (3, 5):
            measure(factor, neighbors)

    # Pri izbranem faktorju preverimo strožje pogoje do prvega zastoja F1.
    peak = 5
    while measure(1.10, peak + 2)["f1"] > measure(1.10, peak)["f1"]:
        peak += 2
    for neighbors in (peak - 1, peak + 1):
        measure(1.10, neighbors)

    best = max(train, key=lambda row: (row["f1"], row["mean_iou"]))
    test = evaluate(cascade, splits["test"], best["scale_factor"], best["min_neighbors"])
    print("test", json.dumps(test, indent=2))
    output = ROOT / "output" / "detection.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps({
        "opencv": cv2.__version__, "iou_threshold": IOU_THRESHOLD,
        "train": train, "test": test,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    tune_and_test(load_detector(), load_annotations(), [])
