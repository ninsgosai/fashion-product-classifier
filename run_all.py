"""Train Track C models one after another on CPU. Re-running resumes unfinished runs."""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from config import (
    AE_EPOCHS,
    BATCH_SIZE,
    CLASSIFIER_EPOCHS,
    CONTRACTIVE_EPOCHS,
    CONTRACTIVE_LAMBDA,
    FINETUNE_EPOCHS,
    GAUSSIAN_STD,
    LEARNING_RATE,
    PRIMARY_LATENT,
    SEED,
    VAE_BETA,
    WEIGHT_DECAY,
)
from data import PREPROCESSING, collect, make_loader, prepare
from engine import DEVICE, fit, limit_threads, set_seed
from models import BaselineCNN, ConvAE, ConvVAE, LatentHead, VanillaAE, assert_shapes

ROOT_OUT = __import__("pathlib").Path(__file__).resolve().parent / "outputs"


def plain_objective(model, inputs, targets):
    recon = model(inputs)
    mse = F.mse_loss(recon, targets)
    return {"mse": mse, "loss": mse}


def denoise_objective(model, inputs, targets):
    noisy = torch.clamp(inputs + torch.randn_like(inputs) * GAUSSIAN_STD, 0.0, 1.0)
    recon = model(noisy)
    mse = F.mse_loss(recon, targets)
    return {"mse": mse, "loss": mse}


def vae_objective(model, inputs, targets):
    recon, mu, logvar = model(inputs)
    mse = F.mse_loss(recon, targets)
    kl = -0.5 * torch.mean(1 + logvar - mu.square() - logvar.exp())
    return {"mse": mse, "kl": kl, "loss": mse + VAE_BETA * kl}


def vae_eval_objective(model, inputs, targets):
    mu, logvar = model.encode_distribution(inputs)
    recon = model.decode(mu)
    mse = F.mse_loss(recon, targets)
    kl = -0.5 * torch.mean(1 + logvar - mu.square() - logvar.exp())
    return {"mse": mse, "kl": kl, "loss": mse + VAE_BETA * kl}


def contractive_objective(model, inputs, targets):
    inputs_grad = inputs.detach().requires_grad_(True)
    latent = model.encode(inputs_grad)
    recon = model.decode(latent)
    mse = F.mse_loss(recon, targets)
    direction = torch.randn_like(latent)
    gradient = torch.autograd.grad((latent * direction).sum(), inputs_grad, create_graph=True)[0]
    penalty = gradient.square().mean()
    return {"mse": mse, "penalty": penalty, "loss": mse + CONTRACTIVE_LAMBDA * penalty}


def base_config(name, epochs, **extra):
    config = {
        "name": name,
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "lr": LEARNING_RATE,
        "seed": SEED,
        "device": "cpu",
        "threads": 2,
        "weight_decay": 0.0,
    }
    config.update(extra)
    return config


def train_ae(name, model, train_loader, val_loader, generator, epochs, objective, val_objective=None, extra=None):
    config = base_config(name, epochs, task="reconstruction")
    if extra:
        config.update(extra)
    fit(
        model,
        ROOT_OUT / name,
        train_loader,
        val_loader,
        generator,
        config,
        PREPROCESSING,
        "reconstruction",
        objective=objective,
        val_objective=val_objective,
    )


def train_clf(name, model, train_loader, val_loader, generator, epochs, lr, schedule=None, weight_decay=WEIGHT_DECAY):
    config = base_config(name, epochs, task="classification", lr=lr, weight_decay=weight_decay, schedule=schedule)
    criterion = torch.nn.CrossEntropyLoss()
    fit(
        model,
        ROOT_OUT / name,
        train_loader,
        val_loader,
        generator,
        config,
        PREPROCESSING,
        "classification",
        criterion=criterion,
    )


def load_encoder(factory, latent, run_name):
    model = factory(latent)
    checkpoint = torch.load(ROOT_OUT / run_name / "best.pt", map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    return model


def frozen_head(encoder, latent, dropout):
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    return LatentHead(encoder, latent, dropout=dropout)


def main():
    limit_threads()
    set_seed(SEED)
    assert_shapes()
    print("shape checks passed", flush=True)
    splits = prepare(SEED)
    ROOT_OUT.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "train_idx": splits["train_idx"],
            "val_idx": splits["val_idx"],
            "holdout_idx": splits["holdout_idx"],
            "labeled_idx": splits["labeled_idx"],
        },
        ROOT_OUT / "split_indices.pt",
    )
    print(
        "split",
        len(splits["train"]),
        len(splits["val"]),
        len(splits["holdout"]),
        "labeled",
        len(splits["labeled"]),
        "official_test",
        len(splits["official_test"]),
        flush=True,
    )
    train_loader, train_gen = make_loader(splits["train"], True, SEED, BATCH_SIZE)
    val_loader, _unused = make_loader(splits["val"], False, SEED, BATCH_SIZE)
    labeled_loader, labeled_gen = make_loader(splits["labeled"], True, SEED + 7, BATCH_SIZE)

    clean_val, _labels = collect(splits["val"])
    noise = torch.randn(clean_val.shape, generator=torch.Generator().manual_seed(4242))
    denoise_val = DataLoader(
        TensorDataset(torch.clamp(clean_val + noise * GAUSSIAN_STD, 0, 1), clean_val),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    set_seed(SEED)
    train_clf(
        "baseline_cnn",
        BaselineCNN(),
        train_loader,
        val_loader,
        train_gen,
        CLASSIFIER_EPOCHS,
        LEARNING_RATE,
        schedule=None,
    )
    train_loader, train_gen = make_loader(splits["train"], True, SEED, BATCH_SIZE)
    train_clf(
        "baseline_cnn_cosine",
        BaselineCNN(),
        train_loader,
        val_loader,
        train_gen,
        CLASSIFIER_EPOCHS,
        LEARNING_RATE,
        schedule="cosine",
    )

    for latent in (16, 32, 64):
        train_loader, train_gen = make_loader(splits["train"], True, SEED, BATCH_SIZE)
        set_seed(SEED)
        train_ae(
            f"conv_ae_{latent}",
            ConvAE(latent),
            train_loader,
            val_loader,
            train_gen,
            AE_EPOCHS,
            plain_objective,
            extra={"latent_dim": latent, "family": "conv"},
        )
    train_loader, train_gen = make_loader(splits["train"], True, SEED, BATCH_SIZE)
    set_seed(SEED)
    train_ae("vanilla_ae_32", VanillaAE(32), train_loader, val_loader, train_gen, AE_EPOCHS, plain_objective, extra={"latent_dim": 32, "family": "vanilla"})
    train_loader, train_gen = make_loader(splits["train"], True, SEED, BATCH_SIZE)
    set_seed(SEED)
    train_ae(
        "denoising_ae_32",
        ConvAE(32),
        train_loader,
        denoise_val,
        train_gen,
        AE_EPOCHS,
        denoise_objective,
        val_objective=plain_objective,
        extra={"latent_dim": 32, "family": "denoising", "gaussian_std": GAUSSIAN_STD},
    )
    train_loader, train_gen = make_loader(splits["train"], True, SEED, BATCH_SIZE)
    set_seed(SEED)
    train_ae(
        "vae_32",
        ConvVAE(32),
        train_loader,
        val_loader,
        train_gen,
        AE_EPOCHS,
        vae_objective,
        val_objective=vae_eval_objective,
        extra={"latent_dim": 32, "family": "vae", "beta": VAE_BETA, "kl": "mean over elements; features use mu"},
    )
    train_loader, train_gen = make_loader(splits["train"], True, SEED, BATCH_SIZE)
    set_seed(SEED)
    train_ae(
        "contractive_ae_32",
        VanillaAE(32),
        train_loader,
        val_loader,
        train_gen,
        CONTRACTIVE_EPOCHS,
        contractive_objective,
        val_objective=plain_objective,
        extra={"latent_dim": 32, "family": "contractive", "lambda": CONTRACTIVE_LAMBDA, "jacobian": "hutchinson"},
    )

    frozen_specs = [
        ("frozen_vanilla_32", VanillaAE, 32, "vanilla_ae_32", 0.5),
        ("frozen_conv_16", ConvAE, 16, "conv_ae_16", 0.5),
        ("frozen_conv_32", ConvAE, 32, "conv_ae_32", 0.5),
        ("frozen_conv_64", ConvAE, 64, "conv_ae_64", 0.5),
        ("frozen_conv_32_drop03", ConvAE, 32, "conv_ae_32", 0.3),
        ("frozen_denoising_32", ConvAE, 32, "denoising_ae_32", 0.5),
        ("frozen_vae_32", ConvVAE, 32, "vae_32", 0.5),
        ("frozen_contractive_32", VanillaAE, 32, "contractive_ae_32", 0.5),
    ]
    for name, factory, latent, source, dropout in frozen_specs:
        set_seed(SEED)
        encoder = load_encoder(factory, latent, source)
        model = frozen_head(encoder, latent, dropout)
        train_loader, train_gen = make_loader(splits["train"], True, SEED, BATCH_SIZE)
        train_clf(name, model, train_loader, val_loader, train_gen, CLASSIFIER_EPOCHS, LEARNING_RATE)

    import pandas as pd

    def best_f1(run_name):
        frame = pd.read_csv(ROOT_OUT / run_name / "history.csv")
        return float(frame["val_macro_f1"].max())

    winner = max((item[0] for item in frozen_specs), key=best_f1)
    spec = {item[0]: item for item in frozen_specs}[winner]
    _name, factory, latent, _source, dropout = spec
    set_seed(SEED)
    encoder = factory(latent)
    finetune = LatentHead(encoder, latent, dropout=dropout)
    checkpoint = torch.load(ROOT_OUT / winner / "best.pt", map_location=DEVICE, weights_only=False)
    finetune.load_state_dict(checkpoint["model_state"])
    for parameter in finetune.parameters():
        parameter.requires_grad = True
    train_loader, train_gen = make_loader(splits["train"], True, SEED, BATCH_SIZE)
    train_clf(
        f"finetune_{winner}",
        finetune,
        train_loader,
        val_loader,
        train_gen,
        FINETUNE_EPOCHS,
        LEARNING_RATE * 0.1,
    )

    set_seed(SEED)
    train_clf(
        "semi_cnn_10pct",
        BaselineCNN(),
        labeled_loader,
        val_loader,
        labeled_gen,
        CLASSIFIER_EPOCHS,
        LEARNING_RATE,
    )
    set_seed(SEED)
    semi_encoder = load_encoder(ConvAE, PRIMARY_LATENT, "conv_ae_32")
    labeled_loader, labeled_gen = make_loader(splits["labeled"], True, SEED + 7, BATCH_SIZE)
    train_clf(
        "semi_frozen_conv32_10pct",
        frozen_head(semi_encoder, PRIMARY_LATENT, 0.5),
        labeled_loader,
        val_loader,
        labeled_gen,
        CLASSIFIER_EPOCHS,
        LEARNING_RATE,
    )
    (ROOT_OUT / "TRAINING_DONE").write_text(winner, encoding="utf-8")
    print("ALL_TRAINING_DONE", winner, flush=True)


if __name__ == "__main__":
    main()
