"""Fashion-MNIST loading and the stratified 70/15/15 split.

The official 60,000 training images are split. The official 10,000 test images
stay out of training, validation, and model selection.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

DATA_ROOT = Path.home() / ".cache" / "fashion_mnist"


class SubsetImages(Dataset):
    def __init__(self, base, indices):
        self.base = base
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return int(self.indices.size)

    def __getitem__(self, item):
        image, label = self.base[int(self.indices[item])]
        return image, int(label)


def load_base(data_root=DATA_ROOT):
    transform = transforms.ToTensor()
    train = datasets.FashionMNIST(data_root, train=True, download=True, transform=transform)
    official_test = datasets.FashionMNIST(data_root, train=False, download=True, transform=transform)
    return train, official_test


def stratified_indices(labels, seed):
    rng = np.random.default_rng(seed)
    train_parts, val_parts, holdout_parts = [], [], []
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        n_train = int(round(len(idx) * 0.70))
        n_val = int(round(len(idx) * 0.15))
        train_parts.append(idx[:n_train])
        val_parts.append(idx[n_train : n_train + n_val])
        holdout_parts.append(idx[n_train + n_val :])
    return (
        np.sort(np.concatenate(train_parts)),
        np.sort(np.concatenate(val_parts)),
        np.sort(np.concatenate(holdout_parts)),
    )


def labeled_subset(indices, labels, fraction, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    for cls in np.unique(labels):
        idx = indices[labels[indices] == cls]
        take = max(1, int(round(len(idx) * fraction)))
        chosen.append(rng.choice(idx, size=take, replace=False))
    return np.sort(np.concatenate(chosen))


def prepare(seed):
    train_base, official_test = load_base()
    labels = np.array([int(label) for _, label in train_base], dtype=np.int64)
    train_idx, val_idx, holdout_idx = stratified_indices(labels, seed)
    labeled_idx = labeled_subset(train_idx, labels, 0.10, seed + 1)
    return {
        "train": SubsetImages(train_base, train_idx),
        "val": SubsetImages(train_base, val_idx),
        "holdout": SubsetImages(train_base, holdout_idx),
        "labeled": SubsetImages(train_base, labeled_idx),
        "official_test": official_test,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "holdout_idx": holdout_idx,
        "labeled_idx": labeled_idx,
        "train_labels": labels[train_idx],
    }


def make_loader(dataset, shuffle, seed, batch_size):
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
    )
    return loader, generator


def collect(dataset):
    images, labels = [], []
    for image, label in dataset:
        images.append(image)
        labels.append(int(label))
    return torch.stack(images), torch.tensor(labels, dtype=torch.long)


PREPROCESSING = {
    "dataset": "torchvision FashionMNIST",
    "normalization": "ToTensor maps uint8 to [0, 1]; no extra mean/std",
    "split": "stratified 70/15/15 of the official 60,000 training images",
    "official_test_used_for_training": False,
    "labels_used_in_autoencoder_loss": False,
}
