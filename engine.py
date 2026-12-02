"""CPU training helpers. A finished run is not overwritten."""

import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

DEVICE = torch.device("cpu")


def limit_threads():
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(2)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _pid_alive(pid):
    if pid <= 0:
        return False
    import ctypes

    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return False
    ctypes.windll.kernel32.CloseHandle(handle)
    return True


def acquire(run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = run_dir / "RUNNING"
    if lock.exists():
        pid = int(lock.read_text(encoding="utf-8").strip() or "0")
        if _pid_alive(pid):
            raise SystemExit(f"{run_dir.name} is already training under pid {pid}")
        lock.unlink()
    lock.write_text(str(os.getpid()), encoding="utf-8")
    return lock


def release(lock):
    if lock.exists():
        lock.unlink()


def _rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _append(path, row):
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def _rng(generator):
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if generator is not None:
        state["loader"] = generator.get_state()
    return state


def _restore(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if generator is not None and "loader" in state:
        generator.set_state(state["loader"])


def _load_last(path, model, optimizer, generator, config):
    if not path.exists():
        return 1, None, None
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
    if checkpoint["config"] != config:
        raise SystemExit(f"Refusing to overwrite a different run in {path.parent}")
    rows = _rows(path.parent / "history.csv")
    if len(rows) != checkpoint["epoch"]:
        raise SystemExit("History and checkpoint disagree. Nothing was overwritten.")
    if checkpoint["epoch"] >= config["epochs"]:
        print(f"{path.parent.name} already has {config['epochs']} epochs.", flush=True)
        return None, None, None
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    _restore(checkpoint["rng"], generator)
    return checkpoint["epoch"] + 1, checkpoint["best_value"], checkpoint["best_epoch"]


def _save(path, model, optimizer, epoch, best_value, best_epoch, config, preprocessing, generator, improved, best_path):
    bundle = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "best_value": best_value,
        "best_epoch": best_epoch,
        "config": config,
        "preprocessing": preprocessing,
        "rng": _rng(generator),
    }
    torch.save(bundle, path)
    if improved:
        torch.save(
            {
                "model_state": model.state_dict(),
                "epoch": epoch,
                "best_value": best_value,
                "best_epoch": best_epoch,
                "config": config,
                "preprocessing": preprocessing,
            },
            best_path,
        )


def reconstruction_epoch(model, loader, optimizer, objective):
    training = optimizer is not None
    model.train(training)
    totals = {}
    pixels = 0
    for batch in loader:
        inputs = batch[0].to(DEVICE)
        target = batch[1].to(DEVICE) if batch[1].ndim == 4 else inputs
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            stats = objective(model, inputs, target)
            if training:
                stats["loss"].backward()
                optimizer.step()
        count = target.numel()
        pixels += count
        for key, value in stats.items():
            if torch.is_tensor(value):
                totals[key] = totals.get(key, 0.0) + float(value.detach()) * count
    return {key: value / pixels for key, value in totals.items()}


def classifier_epoch(model, loader, optimizer, criterion):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total = 0
    correct = 0
    labels_all = []
    preds_all = []
    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += float(loss.detach()) * labels.size(0)
        pred = logits.argmax(dim=1)
        correct += int((pred == labels).sum())
        total += int(labels.size(0))
        labels_all.append(labels.cpu())
        preds_all.append(pred.cpu())
    y_true = torch.cat(labels_all).numpy()
    y_pred = torch.cat(preds_all).numpy()
    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def fit(
    model,
    run_dir,
    train_loader,
    val_loader,
    generator,
    config,
    preprocessing,
    kind,
    objective=None,
    val_objective=None,
    criterion=None,
):
    limit_threads()
    run_dir = Path(run_dir)
    lock = acquire(run_dir)
    try:
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.Adam(
            trainable,
            lr=config["lr"],
            weight_decay=config.get("weight_decay", 0.0),
        )
        last_path = run_dir / "last.pt"
        best_path = run_dir / "best.pt"
        history_path = run_dir / "history.csv"
        start, best_value, best_epoch = _load_last(last_path, model, optimizer, generator, config)
        if start is None:
            return
        if best_value is None:
            best_value = float("inf") if kind == "reconstruction" else -1.0
            best_epoch = 0
        scheduler = None
        if config.get("schedule") == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
            for _completed in range(start - 1):
                scheduler.step()
        scored = val_objective or objective
        model.to(DEVICE)
        for epoch in range(start, config["epochs"] + 1):
            started = time.perf_counter()
            if kind == "reconstruction":
                train_stats = reconstruction_epoch(model, train_loader, optimizer, objective)
                val_stats = reconstruction_epoch(model, val_loader, None, scored)
                score = val_stats["mse"]
                improved = score < best_value
                row = {
                    "epoch": epoch,
                    "train_mse": f"{train_stats['mse']:.8f}",
                    "val_mse": f"{val_stats['mse']:.8f}",
                    "train_loss": f"{train_stats['loss']:.8f}",
                    "val_loss": f"{val_stats['loss']:.8f}",
                    "epoch_seconds": f"{time.perf_counter() - started:.3f}",
                }
            else:
                train_stats = classifier_epoch(model, train_loader, optimizer, criterion)
                val_stats = classifier_epoch(model, val_loader, None, criterion)
                score = val_stats["macro_f1"]
                improved = score > best_value
                row = {
                    "epoch": epoch,
                    "train_loss": f"{train_stats['loss']:.8f}",
                    "val_loss": f"{val_stats['loss']:.8f}",
                    "train_accuracy": f"{train_stats['accuracy']:.6f}",
                    "val_accuracy": f"{val_stats['accuracy']:.6f}",
                    "val_macro_f1": f"{val_stats['macro_f1']:.6f}",
                    "epoch_seconds": f"{time.perf_counter() - started:.3f}",
                }
            if scheduler is not None:
                scheduler.step()
            if improved:
                best_value = score
                best_epoch = epoch
            _append(history_path, row)
            _save(
                last_path,
                model,
                optimizer,
                epoch,
                best_value,
                best_epoch,
                config,
                preprocessing,
                generator,
                improved,
                best_path,
            )
            elapsed = float(row["epoch_seconds"])
            remaining = elapsed * (config["epochs"] - epoch)
            print(
                f"{run_dir.name} epoch {epoch}/{config['epochs']} {row} remaining_seconds {remaining:.0f}",
                flush=True,
            )
    finally:
        release(lock)
