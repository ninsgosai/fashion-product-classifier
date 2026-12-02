"""Print one official-test prediction from the holdout-F1 winner."""

import argparse
import json
from pathlib import Path

import torch

from config import CLASS_NAMES, SEED
from data import collect, prepare
from models import BaselineCNN, ConvAE, ConvVAE, LatentHead, VanillaAE

ROOT = Path(__file__).resolve().parent


def build(name):
    if name.startswith("baseline") or name == "semi_cnn_10pct":
        return BaselineCNN()
    if "vae" in name:
        return LatentHead(ConvVAE(32), 32)
    if "vanilla" in name or "contractive" in name:
        return LatentHead(VanillaAE(32), 32)
    if "conv_16" in name:
        return LatentHead(ConvAE(16), 16)
    if "conv_64" in name:
        return LatentHead(ConvAE(64), 64)
    dropout = 0.3 if "drop03" in name else 0.5
    return LatentHead(ConvAE(32), 32, dropout=dropout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    metrics = json.loads((ROOT / "outputs" / "metrics.json").read_text(encoding="utf-8"))
    name = metrics["best_classifier_by_holdout_f1"]
    model = build(name)
    checkpoint = torch.load(ROOT / "outputs" / name / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    _train, _holdout_unused, images, labels = None, None, None, None
    splits = prepare(SEED)
    images, labels = collect(splits["official_test"])
    image = images[args.index : args.index + 1]
    with torch.no_grad():
        pred = int(model(image).argmax(dim=1))
    print(name)
    print("true", CLASS_NAMES[int(labels[args.index])])
    print("pred", CLASS_NAMES[pred])


if __name__ == "__main__":
    main()
