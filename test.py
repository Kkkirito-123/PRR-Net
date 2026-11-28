"""Evaluate PRR-Net on the IRSTD-1K or NUDT-SIRST paper test split."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from inference import DATASETS, load_model, predict_mask


def components(mask):
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    indices = range(1, count + 1)
    centers = ndimage.center_of_mass(mask, labels, indices) if count else []
    areas = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    return centers, areas


@dataclass
class Counts:
    images: int = 0
    intersection: int = 0
    union: int = 0
    detected_targets: int = 0
    target_count: int = 0
    false_alarm_pixels: int = 0
    pixel_count: int = 0

    def update(self, prediction, target):
        self.images += 1
        self.intersection += int(np.count_nonzero(prediction & target))
        self.union += int(np.count_nonzero(prediction | target))
        self.pixel_count += prediction.size

        pred_centers, pred_areas = components(prediction)
        target_centers, _ = components(target)
        self.target_count += len(target_centers)
        # Each target claims the first available prediction within three pixels.
        matched = set()
        for target_center in target_centers:
            for index, pred_center in enumerate(pred_centers):
                distance = np.linalg.norm(np.subtract(pred_center, target_center))
                if index not in matched and distance < 3:
                    matched.add(index)
                    break
        self.detected_targets += len(matched)
        self.false_alarm_pixels += sum(int(area) for i, area in enumerate(pred_areas) if i not in matched)

    def scores(self):
        return {
            **asdict(self),
            "iou": self.intersection / self.union if self.union else 0.0,
            "pd": self.detected_targets / self.target_count if self.target_count else 0.0,
            "fa": self.false_alarm_pixels / self.pixel_count if self.pixel_count else 0.0,
        }


def evaluate(dataset, data_root, weights):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(weights, dataset, device)
    split = Path(__file__).resolve().parent / "splits" / dataset / "test.txt"
    counts = Counts()
    for image_id in split.read_text(encoding="utf-8").splitlines():
        name = image_id + ".png"
        prediction = predict_mask(model, data_root / "images" / name, device)
        with Image.open(data_root / "masks" / name) as mask:
            target = np.asarray(mask.convert("L")) > 127
        if prediction.shape != target.shape:
            raise ValueError(f"{name}: prediction {prediction.shape} and mask {target.shape} differ")
        counts.update(prediction, target)
    return counts.scores()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--data-root", required=True, type=Path, help="Folder containing images/ and masks/")
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    scores = evaluate(args.dataset, args.data_root, args.weights)
    print(f"{args.dataset} | {scores['images']} images")
    print(f"IoU  {100 * scores['iou']:.2f}%  ({scores['intersection']}/{scores['union']} pixels)")
    print(f"Pd   {100 * scores['pd']:.2f}%  ({scores['detected_targets']}/{scores['target_count']} targets)")
    print(f"Fa   {1e6 * scores['fa']:.2f} ppm  ({scores['false_alarm_pixels']}/{scores['pixel_count']} pixels)")


if __name__ == "__main__":
    main()
