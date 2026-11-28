"""Predict a binary mask for one infrared image."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import PRRNet


DATASETS = ("IRSTD-1K", "NUDT-SIRST")


def load_model(weights, dataset=None, device="cpu"):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    recorded = checkpoint.get("dataset")
    if recorded is not None and dataset is not None and recorded != dataset:
        raise ValueError(f"Checkpoint is for {recorded}, but --dataset is {dataset}.")
    dataset = recorded if recorded is not None else dataset
    if dataset not in DATASETS:
        raise ValueError("Specify --dataset IRSTD-1K or --dataset NUDT-SIRST for these weights.")

    # Older checkpoints include two auxiliary heads unused by the final mask.
    state = checkpoint.get("model", checkpoint).copy()
    for name in ("auxiliary_head", "half_head"):
        state.pop(f"{name}.weight", None)
        state.pop(f"{name}.bias", None)
    model = PRRNet()
    model.load_state_dict(state)
    if dataset == "IRSTD-1K":
        model.use_irstd_paper_lambda()
    return model.to(device).eval()


@torch.inference_mode()
def predict_mask(model, image_path, device):
    with Image.open(image_path) as image:
        pixels = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    inputs = torch.from_numpy(pixels)[None, None].to(device)
    mask = model(inputs)[0, 0].sigmoid() > 0.5
    return mask.cpu().numpy()


def predict(weights, image_path, output_path, dataset=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(weights, dataset, device)
    mask = predict_mask(model, image_path, device)
    Image.fromarray(mask.astype(np.uint8) * 255).save(output_path, format="PNG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Destination PNG mask")
    parser.add_argument("--dataset", choices=DATASETS, help="Required for a plain state_dict")
    args = parser.parse_args()
    if args.output.resolve() in (args.image.resolve(), args.weights.resolve()):
        parser.error("--output must be different from --image and --weights")
    predict(args.weights, args.image, args.output, args.dataset)


if __name__ == "__main__":
    main()
