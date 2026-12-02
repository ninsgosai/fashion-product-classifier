"""Build metrics and figures from saved checkpoints. This does not train."""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)

from config import CLASS_NAMES, GAUSSIAN_STD, PRIMARY_LATENT, SEED
from data import collect, prepare
from models import BaselineCNN, ConvAE, ConvVAE, LatentHead, VanillaAE

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"
DEVICE = torch.device("cpu")


def save_fig(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=140, bbox_inches="tight")
    plt.close(fig)


def load_model(path, model):
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def batched(function, images, batch_size=256):
    outputs = []
    with torch.no_grad():
        for start in range(0, images.size(0), batch_size):
            outputs.append(function(images[start : start + batch_size]))
    return torch.cat(outputs)


def per_image_mse(prediction, target):
    return (prediction - target).square().mean(dim=(1, 2, 3))


def clf_metrics(model, images, labels):
    logits = batched(model, images)
    pred = logits.argmax(dim=1).numpy()
    y = labels.numpy()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "predictions": pred,
    }


def minutes(run):
    frame = pd.read_csv(OUTPUT / run / "history.csv")
    return float(frame["epoch_seconds"].sum() / 60.0), frame


def count_parameters(model):
    return int(sum(parameter.numel() for parameter in model.parameters()))


def gradcam(model, image, class_index):
    activation = {}
    features = model.features

    def forward_hook(_module, _inputs, output):
        activation["value"] = output

    def backward_hook(_module, _grad_in, grad_out):
        activation["grad"] = grad_out[0]

    handle_f = features[6].register_forward_hook(forward_hook)
    handle_b = features[6].register_full_backward_hook(backward_hook)
    model.zero_grad(set_to_none=True)
    logits = model(image)
    logits[0, class_index].backward()
    weights = activation["grad"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activation["value"]).sum(dim=1, keepdim=True))
    cam = cam / cam.max().clamp_min(1e-8)
    handle_f.remove()
    handle_b.remove()
    cam = torch.nn.functional.interpolate(cam, size=(28, 28), mode="bilinear", align_corners=False)
    return cam[0, 0].detach()


def main():
    torch.set_num_threads(2)
    FIGURES.mkdir(parents=True, exist_ok=True)
    splits = prepare(SEED)
    train_images, train_labels = collect(splits["train"])
    holdout_images, holdout_labels = collect(splits["holdout"])
    official_images, official_labels = collect(splits["official_test"])
    val_images, _val_labels = collect(splits["val"])

    fig, axis = plt.subplots(figsize=(8, 3.5))
    counts = np.bincount(train_labels.numpy(), minlength=10)
    axis.bar(CLASS_NAMES, counts)
    axis.set_title("Training split class counts")
    axis.tick_params(axis="x", rotation=45)
    save_fig(fig, "class_distribution.png")

    fig, axes = plt.subplots(2, 10, figsize=(12, 3))
    for col, name in enumerate(CLASS_NAMES):
        index = int((train_labels == col).nonzero()[0][0])
        axes[0, col].imshow(train_images[index, 0], cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(name, fontsize=7)
        axes[0, col].axis("off")
        axes[1, col].axis("off")
    axes[1, 0].hist(train_images[:2000].numpy().ravel(), bins=30, color="#4C78A8")
    axes[1, 0].axis("on")
    axes[1, 0].set_title("Pixel values", fontsize=7)
    fig.suptitle("Fashion-MNIST training examples and pixel range")
    save_fig(fig, "sample_images.png")

    fig, axis = plt.subplots(figsize=(6, 3.5))
    axis.hist(train_images.numpy().ravel(), bins=40, color="#4C78A8")
    axis.set_xlabel("Pixel value in [0, 1]")
    axis.set_ylabel("Count")
    axis.set_title("Pixel histogram on the training split")
    save_fig(fig, "pixel_histogram.png")

    results = {"ai_assisted": True, "track": "C", "dataset": "Fashion-MNIST", "models": {}}

    def add_curve(names, filename, title, train_key, val_key, ylabel):
        fig, axis = plt.subplots(figsize=(8, 4.5))
        for name in names:
            frame = pd.read_csv(OUTPUT / name / "history.csv")
            axis.plot(frame["epoch"], frame[train_key], label=f"{name} train")
            axis.plot(frame["epoch"], frame[val_key], linestyle="--", label=f"{name} val")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.legend(fontsize=6, ncol=2)
        save_fig(fig, filename)

    add_curve(
        ["baseline_cnn", "baseline_cnn_cosine"],
        "baseline_curves.png",
        "Baseline CNN: constant Adam versus cosine annealing",
        "train_loss",
        "val_loss",
        "Cross-entropy",
    )
    add_curve(
        ["vanilla_ae_32", "conv_ae_32", "denoising_ae_32", "vae_32", "contractive_ae_32"],
        "ae_loss_curves.png",
        "Autoencoder validation and training reconstruction MSE",
        "train_mse",
        "val_mse",
        "MSE per pixel",
    )

    ae_specs = {
        "vanilla_ae_32": VanillaAE(32),
        "conv_ae_16": ConvAE(16),
        "conv_ae_32": ConvAE(32),
        "conv_ae_64": ConvAE(64),
        "denoising_ae_32": ConvAE(32),
        "vae_32": ConvVAE(32),
        "contractive_ae_32": VanillaAE(32),
    }
    encoders = {}
    for name, model in ae_specs.items():
        model, checkpoint = load_model(OUTPUT / name / "best.pt", model)
        encoders[name] = model
        if isinstance(model, ConvVAE):
            recon = batched(lambda batch: model.decode(model.encode(batch)), holdout_images)
        else:
            recon = batched(model, holdout_images)
        mse = float(per_image_mse(recon, holdout_images).mean())
        taken, frame = minutes(name)
        results["models"][name] = {
            "kind": "autoencoder",
            "latent_dim": int(checkpoint["config"].get("latent_dim", PRIMARY_LATENT)),
            "holdout_mse": mse,
            "best_val_mse": float(frame["val_mse"].min()),
            "best_epoch": int(frame.loc[frame["val_mse"].idxmin(), "epoch"]),
            "minutes": taken,
            "parameters": count_parameters(model),
            "checkpoint_bytes": (OUTPUT / name / "best.pt").stat().st_size,
        }
        print(name, "mse", round(mse, 5), flush=True)

    rng = np.random.default_rng(SEED)
    show = torch.tensor(rng.choice(len(holdout_images), size=8, replace=False), dtype=torch.long)

    def recon_grid(name, filename, corrupt=False):
        model = encoders[name]
        originals = holdout_images[show]
        inputs = originals
        if corrupt:
            inputs = torch.clamp(originals + torch.randn_like(originals) * GAUSSIAN_STD, 0, 1)
        with torch.no_grad():
            if isinstance(model, ConvVAE):
                restored = model.decode(model.encode(inputs))
            else:
                restored = model(inputs)
        fig, axes = plt.subplots(3 if corrupt else 2, 8, figsize=(10, 3.6 if corrupt else 2.6))
        rows = [originals, restored] if not corrupt else [originals, inputs, restored]
        captions = ["original", "reconstruction"] if not corrupt else ["original", f"gaussian std {GAUSSIAN_STD}", "denoised"]
        for row, (images, caption) in enumerate(zip(rows, captions)):
            for col in range(8):
                axes[row, col].imshow(images[col, 0], cmap="gray", vmin=0, vmax=1)
                axes[row, col].axis("off")
            axes[row, 0].text(-0.1, 0.5, caption, transform=axes[row, 0].transAxes, va="center", ha="right", fontsize=7, clip_on=False)
        fig.suptitle(name)
        save_fig(fig, filename)

    recon_grid("vanilla_ae_32", "vanilla_reconstructions.png")
    recon_grid("conv_ae_32", "conv_reconstructions.png")
    recon_grid("denoising_ae_32", "denoising_reconstructions.png", corrupt=True)
    recon_grid("vae_32", "vae_reconstructions.png")

    codes = {}
    for name in ("conv_ae_32", "vanilla_ae_32", "vae_32"):
        codes[name] = batched(encoders[name].encode, holdout_images).numpy()
    subset = rng.choice(len(holdout_images), size=2500, replace=False)
    embedding = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(codes["conv_ae_32"][subset])
    fig, axis = plt.subplots(figsize=(6, 5))
    scatter = axis.scatter(embedding[:, 0], embedding[:, 1], c=holdout_labels.numpy()[subset], cmap="tab10", s=6)
    axis.set_title("t-SNE of conv AE 32 holdout means, 2,500 points, seed 42")
    fig.colorbar(scatter, ax=axis, label="Class")
    save_fig(fig, "latent_tsne.png")

    pca = PCA(n_components=2, random_state=SEED).fit(batched(encoders["conv_ae_32"].encode, train_images).numpy())
    projected = pca.transform(codes["conv_ae_32"])
    fig, axis = plt.subplots(figsize=(6, 5))
    scatter = axis.scatter(projected[:, 0], projected[:, 1], c=holdout_labels.numpy(), cmap="tab10", s=4)
    axis.set_title("PCA fit on training codes, holdout codes transformed")
    axis.set_xlabel("PC1")
    axis.set_ylabel("PC2")
    fig.colorbar(scatter, ax=axis, label="Class")
    save_fig(fig, "latent_pca.png")
    results["pca_variance_ratio"] = pca.explained_variance_ratio_.tolist()

    pixel_sample = holdout_images[:4000].view(4000, -1).numpy()
    pca_pixels = PCA(n_components=32, random_state=SEED).fit_transform(pixel_sample)
    ae_sample = codes["conv_ae_32"][:4000]
    results["silhouette_pca32_pixels"] = float(silhouette_score(pca_pixels, holdout_labels[:4000].numpy()))
    results["silhouette_conv32"] = float(silhouette_score(ae_sample, holdout_labels[:4000].numpy()))

    clf_specs = {
        "baseline_cnn": BaselineCNN(),
        "baseline_cnn_cosine": BaselineCNN(),
        "frozen_vanilla_32": LatentHead(VanillaAE(32), 32),
        "frozen_conv_16": LatentHead(ConvAE(16), 16),
        "frozen_conv_32": LatentHead(ConvAE(32), 32),
        "frozen_conv_64": LatentHead(ConvAE(64), 64),
        "frozen_conv_32_drop03": LatentHead(ConvAE(32), 32, dropout=0.3),
        "frozen_denoising_32": LatentHead(ConvAE(32), 32),
        "frozen_vae_32": LatentHead(ConvVAE(32), 32),
        "frozen_contractive_32": LatentHead(VanillaAE(32), 32),
    }
    finetune_dirs = [path.name for path in OUTPUT.iterdir() if path.is_dir() and path.name.startswith("finetune_")]
    for name in finetune_dirs:
        winner = name.replace("finetune_", "")
        if "vae" in winner:
            clf_specs[name] = LatentHead(ConvVAE(32), 32)
        elif "vanilla" in winner or "contractive" in winner:
            clf_specs[name] = LatentHead(VanillaAE(32), 32)
        elif "conv_16" in winner:
            clf_specs[name] = LatentHead(ConvAE(16), 16)
        elif "conv_64" in winner:
            clf_specs[name] = LatentHead(ConvAE(64), 64)
        else:
            dropout = 0.3 if "drop03" in winner else 0.5
            clf_specs[name] = LatentHead(ConvAE(32), 32, dropout=dropout)
    for name in ("semi_cnn_10pct",):
        clf_specs[name] = BaselineCNN()
    if (OUTPUT / "semi_frozen_conv32_10pct" / "best.pt").exists():
        clf_specs["semi_frozen_conv32_10pct"] = LatentHead(ConvAE(32), 32)

    predictions = {}
    for name, model in clf_specs.items():
        model, checkpoint = load_model(OUTPUT / name / "best.pt", model)
        holdout = clf_metrics(model, holdout_images, holdout_labels)
        official = clf_metrics(model, official_images, official_labels)
        taken, frame = minutes(name)
        started = time.perf_counter()
        _ = batched(model, official_images[:1000])
        elapsed_ms = (time.perf_counter() - started) * 1000 / 1000
        record = {
            "kind": "classifier",
            "holdout_accuracy": holdout["accuracy"],
            "holdout_precision_macro": holdout["precision_macro"],
            "holdout_recall_macro": holdout["recall_macro"],
            "holdout_f1_macro": holdout["f1_macro"],
            "official_test_accuracy": official["accuracy"],
            "official_test_f1_macro": official["f1_macro"],
            "best_val_f1": float(frame["val_macro_f1"].max()),
            "best_epoch": int(frame.loc[frame["val_macro_f1"].idxmax(), "epoch"]),
            "minutes": taken,
            "parameters": count_parameters(model),
            "checkpoint_bytes": (OUTPUT / name / "best.pt").stat().st_size,
            "ms_per_image": elapsed_ms,
        }
        results["models"][name] = record
        predictions[name] = {"model": model, "official_pred": official["predictions"], "holdout_pred": holdout["predictions"]}
        print(name, "holdout_f1", round(holdout["f1_macro"], 4), "official_acc", round(official["accuracy"], 4), flush=True)

    compare_names = [
        "baseline_cnn",
        "baseline_cnn_cosine",
        "frozen_vanilla_32",
        "frozen_conv_32",
        "frozen_denoising_32",
        "frozen_vae_32",
        "frozen_contractive_32",
    ]
    compare_names += [name for name in finetune_dirs if name in results["models"]]
    fig, axis = plt.subplots(figsize=(9, 4))
    axis.bar(compare_names, [results["models"][name]["holdout_f1_macro"] for name in compare_names])
    axis.tick_params(axis="x", rotation=40)
    axis.set_ylabel("Holdout macro F1")
    axis.set_title("Classifier comparison on the 15% holdout")
    save_fig(fig, "classification_comparison.png")

    def draw_confusion(name, filename):
        matrix = confusion_matrix(official_labels.numpy(), predictions[name]["official_pred"])
        fig, axis = plt.subplots(figsize=(7, 6))
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right", fontsize=7)
        axis.set_yticks(range(10), CLASS_NAMES, fontsize=7)
        axis.set_title(f"Official test confusion: {name}")
        fig.colorbar(image, ax=axis)
        save_fig(fig, filename)
        return matrix

    draw_confusion("baseline_cnn", "confusion_baseline.png")
    ranked = sorted(compare_names, key=lambda name: results["models"][name]["holdout_f1_macro"], reverse=True)
    best_name = ranked[0]
    results["best_classifier_by_holdout_f1"] = best_name
    draw_confusion(best_name, "confusion_best.png")

    f1_base = f1_score(official_labels.numpy(), predictions["baseline_cnn"]["official_pred"], average=None)
    f1_best = f1_score(official_labels.numpy(), predictions[best_name]["official_pred"], average=None)
    fig, axis = plt.subplots(figsize=(8, 4))
    x = np.arange(10)
    axis.bar(x - 0.2, f1_base, width=0.4, label="baseline_cnn")
    axis.bar(x + 0.2, f1_best, width=0.4, label=best_name)
    axis.set_xticks(x, CLASS_NAMES, rotation=45, ha="right")
    axis.set_ylabel("F1")
    axis.set_title("Per-class F1 on the official test set")
    axis.legend(fontsize=7)
    save_fig(fig, "per_class_f1.png")

    dims = [16, 32, 64]
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.plot(dims, [results["models"][f"conv_ae_{dim}"]["holdout_mse"] for dim in dims], marker="o", label="recon MSE")
    axis.set_xlabel("Latent dimension")
    axis.set_ylabel("Holdout MSE")
    axis2 = axis.twinx()
    axis2.plot(dims, [results["models"][f"frozen_conv_{dim}"]["holdout_f1_macro"] for dim in dims], marker="s", color="#F58518", label="F1")
    axis2.set_ylabel("Holdout macro F1")
    axis.set_title("Bottleneck size: reconstruction MSE and frozen-encoder F1")
    save_fig(fig, "bottleneck_tradeoff.png")

    errors = []
    labels_for_error = []
    recon = batched(encoders["conv_ae_32"], holdout_images)
    err = per_image_mse(recon, holdout_images).numpy()
    for cls in range(10):
        errors.append(float(err[holdout_labels.numpy() == cls].mean()))
    fig, axis = plt.subplots(figsize=(8, 3.5))
    axis.bar(CLASS_NAMES, errors)
    axis.tick_params(axis="x", rotation=45)
    axis.set_ylabel("MSE")
    axis.set_title("Conv AE 32 reconstruction MSE by class")
    save_fig(fig, "recon_error_by_class.png")
    results["recon_mse_by_class_conv32"] = dict(zip(CLASS_NAMES, errors))

    clean_scores = per_image_mse(batched(encoders["conv_ae_32"], holdout_images), holdout_images)
    corrupted = torch.clamp(holdout_images + torch.randn_like(holdout_images) * 0.8, 0, 1)
    corrupt_scores = per_image_mse(batched(encoders["conv_ae_32"], corrupted), holdout_images)
    y_true = np.concatenate([np.zeros(len(clean_scores)), np.ones(len(corrupt_scores))])
    y_score = torch.cat([clean_scores, corrupt_scores]).numpy()
    results["anomaly_auc_gaussian_0.8"] = float(roc_auc_score(y_true, y_score))
    val_scores = per_image_mse(batched(encoders["conv_ae_32"], val_images), val_images)
    threshold = float(torch.quantile(val_scores, 0.95))
    results["anomaly_threshold_val_95"] = threshold
    results["anomaly_fpr_holdout"] = float((clean_scores > threshold).float().mean())
    results["anomaly_tpr_corrupted"] = float((corrupt_scores > threshold).float().mean())
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.hist(clean_scores.numpy(), bins=40, alpha=0.7, label="clean holdout")
    axis.hist(corrupt_scores.numpy(), bins=40, alpha=0.7, label="gaussian std 0.8")
    axis.axvline(threshold, color="black", linestyle="--", label="val 95th percentile")
    axis.set_xlabel("Reconstruction MSE against the clean image")
    axis.set_title("Anomaly scores from conv AE 32")
    axis.legend(fontsize=7)
    save_fig(fig, "anomaly_scores.png")
    fpr, tpr, _thresholds = roc_curve(y_true, y_score)
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.plot(fpr, tpr)
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title(f"Anomaly ROC, AUC {results['anomaly_auc_gaussian_0.8']:.3f}")
    save_fig(fig, "anomaly_roc.png")

    pred = predictions[best_name]["official_pred"]
    wrong = np.where(pred != official_labels.numpy())[0][:12]
    fig, axes = plt.subplots(2, 6, figsize=(10, 3.5))
    for axis, index in zip(np.ravel(axes), wrong):
        axis.imshow(official_images[index, 0], cmap="gray", vmin=0, vmax=1)
        axis.set_title(f"t {CLASS_NAMES[int(official_labels[index])]}\np {CLASS_NAMES[int(pred[index])]}", fontsize=6)
        axis.axis("off")
    fig.suptitle(f"Official-test mistakes from {best_name}")
    save_fig(fig, "misclassified.png")

    semi_names = [name for name in ("semi_cnn_10pct", "semi_frozen_conv32_10pct", "baseline_cnn", "frozen_conv_32") if name in results["models"]]
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.bar(semi_names, [results["models"][name]["holdout_f1_macro"] for name in semi_names])
    axis.tick_params(axis="x", rotation=20)
    axis.set_ylabel("Holdout macro F1")
    axis.set_title("10% labels versus full training split")
    save_fig(fig, "semi_supervised.png")

    fig, axis = plt.subplots(figsize=(10, 3))
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 3)
    axis.axis("off")
    boxes = [
        (0.2, "28x28"),
        (2.0, "Conv encoder\n28-14-7-4"),
        (4.2, "Latent 16/32/64"),
        (6.4, "Decoder to 28x28\nor Dense 256"),
        (8.4, "Class or\nreconstruction"),
    ]
    for x, text in boxes:
        axis.add_patch(plt.Rectangle((x, 1.0), 1.6, 1.0, fill=False))
        axis.text(x + 0.8, 1.5, text, ha="center", va="center", fontsize=8)
    axis.set_title("Track C stack: encoder, bottleneck, then reconstruction or a classifier")
    save_fig(fig, "architecture_diagram.png")

    model = encoders["conv_ae_32"]
    first = int((holdout_labels == 0).nonzero()[0][0])
    second = int((holdout_labels == 1).nonzero()[0][0])
    with torch.no_grad():
        z0 = model.encode(holdout_images[first : first + 1])
        z1 = model.encode(holdout_images[second : second + 1])
        steps = torch.linspace(0, 1, 8).view(-1, 1)
        latent = (1 - steps) * z0 + steps * z1
        row = model.decode(latent)
    fig, axes = plt.subplots(1, 8, figsize=(10, 1.6))
    for axis, image in zip(axes, row):
        axis.imshow(image[0], cmap="gray", vmin=0, vmax=1)
        axis.axis("off")
    fig.suptitle("Latent interpolation, conv AE 32, T-shirt/top toward Trouser")
    save_fig(fig, "latent_interpolation.png")

    cnn, _checkpoint = load_model(OUTPUT / "baseline_cnn" / "best.pt", BaselineCNN())
    fig, axes = plt.subplots(2, 6, figsize=(10, 3.4))
    picks = [int((official_labels == cls).nonzero()[0][0]) for cls in range(6)]
    for column, index in enumerate(picks):
        image = official_images[index : index + 1]
        cam = gradcam(cnn, image, int(official_labels[index]))
        axes[0, column].imshow(image[0, 0], cmap="gray", vmin=0, vmax=1)
        axes[1, column].imshow(image[0, 0], cmap="gray", vmin=0, vmax=1)
        axes[1, column].imshow(cam, cmap="jet", alpha=0.45)
        axes[0, column].axis("off")
        axes[1, column].axis("off")
        axes[0, column].set_title(CLASS_NAMES[int(official_labels[index])], fontsize=7)
    fig.suptitle("Grad-CAM on the baseline CNN, true-class gradient at the second ReLU")
    save_fig(fig, "gradcam.png")

    size_names = compare_names
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.scatter(
        [results["models"][name]["checkpoint_bytes"] / 1e6 for name in size_names],
        [results["models"][name]["holdout_f1_macro"] for name in size_names],
    )
    for name in size_names:
        axis.annotate(name, (results["models"][name]["checkpoint_bytes"] / 1e6, results["models"][name]["holdout_f1_macro"]), fontsize=6)
    axis.set_xlabel("best.pt size (MB)")
    axis.set_ylabel("Holdout macro F1")
    axis.set_title("Checkpoint size versus holdout F1")
    save_fig(fig, "size_vs_accuracy.png")

    full_f1 = results["models"]["frozen_conv_32"]["holdout_f1_macro"]
    semi_f1 = results["models"]["semi_frozen_conv32_10pct"]["holdout_f1_macro"]
    raw_f1 = results["models"]["baseline_cnn"]["holdout_f1_macro"]
    results["frozen_conv32_minus_baseline_f1"] = full_f1 - raw_f1
    results["semi_frozen_minus_semi_cnn_f1"] = semi_f1 - results["models"]["semi_cnn_10pct"]["holdout_f1_macro"]
    results["improvement_vs_baseline_percent_points"] = (full_f1 - raw_f1) * 100
    (OUTPUT / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote metrics", flush=True)


if __name__ == "__main__":
    main()
