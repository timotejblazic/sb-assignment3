# Image Based Biometry — Assignment 3

This project evaluates Viola–Jones face detection and compares three descriptors
(LBP, HOG and Dense SIFT) on whole photographs and automatically cropped faces.
See the [assignment instructions](IBBLabs_A3.pdf) and the
[two-page report](report/IBB_Report_Template/Assignment_3_Face_Identification_With_Viola__Jones_Detection.pdf).

## Setup

Run the commands from the repository root in a terminal with Conda available.
If you already have the `sb-face` environment, skip the first command.

```powershell
conda create -n sb-face python=3.11 -y
conda activate sb-face
python -m pip install numpy==2.4.6 opencv-python==4.14.0.94 reportlab==4.4.9
```

Download the [CelebA-HQ small subset](https://tinyurl.com/celebahqsmall)
and extract the JPEG files directly into `dataset/CelebA-HQ-small/`.
For example, the first annotation refers to `dataset/CelebA-HQ-small/112.jpg`.
The repository includes the annotations (`dataset/CelebA-HQ-small.csv`) and
the detector (`haarcascade_frontalface_default.xml`). The photographs are excluded from Git.

## Reproduce the experiments

Run these commands in order. Each script overwrites its corresponding files in
`output/`. The saved results are also available without rerunning the experiments.

```powershell
# I. Tune the detector on the training split and evaluate it on the test split
python evaluate_detection.py

# II. Identify people using whole photographs
python evaluate_recognition.py
python plot_cmc.py

# III. Repeat identification using the detector selected in step I
python evaluate_recognition.py --detected
python plot_cmc.py --detected
```

| Output | Contents |
| --- | --- |
| [detection.json](output/detection.json) | Training results for all settings and test metrics for the selected detector |
| [whole_images/](output/whole_images/) | Rank-1 and Rank-5 in `metrics.csv`, cumulative match curves in `cmc.csv` and `cmc.pdf` |
| [detected_faces/](output/detected_faces/) | The same recognition outputs plus `detections.csv` with the detection count and selected crop for each image |

### Detection comparison (Table I)

Step I selects the highest training F1, breaking ties by mean IoU. A detection
counts as correct at IoU ≥ 0.50. Mean IoU includes a zero for each unmatched
annotation. The selected setting was `scaleFactor=1.10`, `minNeighbors=11`.

Step I only tests the selected setting. To reproduce the five-neighbor baseline
at the same scale factor, run the following command. It prints the metrics
without changing the selected detector or the [saved comparison](output/detection_test_comparison.csv).

```powershell
python -c "import evaluate_detection as d; print(d.evaluate(d.load_detector(), d.load_annotations()['test'], 1.10, 5))"
```

| minNeighbors | TP | FP | FN | F1 | Mean IoU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 377 | 34 | 35 | 0.9162 | 0.671 |
| 11 | 364 | 9 | 48 | 0.9274 | 0.647 |

### Identification results (Table II)

The training and test splits contain different people. Each of the 395 test
photographs serves once as the query, with the other 394 forming the gallery.
Each of the 50 identities is ranked by its best cosine similarity to the query.

| Descriptor | Whole image Rank-1 | Whole image Rank-5 | Detected face Rank-1 | Detected face Rank-5 |
| --- | ---: | ---: | ---: | ---: |
| LBP | 19.49% | 42.78% | 27.59% | 49.62% |
| HOG | 32.66% | **59.75%** | **36.71%** | 58.48% |
| Dense SIFT | 28.10% | 53.16% | 29.62% | 55.19% |

Step III uses the largest detected box in each photograph. Images without a
detection are omitted from the gallery and count as failed queries at every
rank. This happened for 31 photographs, so the [detected-face CMC curves](output/detected_faces/cmc.pdf)
reach 364/395 (92.15%) at rank 50. The [whole-image curves](output/whole_images/cmc.pdf)
reach 100%.
