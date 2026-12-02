"""
task3_breeds.py - Task 3: classifying the 37 breeds with MobileNetV2.
The last layer is replaced by a 37-class layer, then training has two phases:
  phase 1 - backbone frozen, only the new layer is trained
  phase 2 - the whole network is trained, smaller learning rate for the backbone
Two starting points, the rest is the same:
  binary   - weights after the cat/dog fine-tuning of task 2.2 (task2_full/best.pt)
  imagenet - ImageNet weights only (to check if the cat/dog training helped)
Results in OUT_ROOT/task3_binary, OUT_ROOT/task3_imagenet and OUT_ROOT/task3_compare.
"""

import csv
import json

import numpy as np
import torch
import torch.nn as nn

from utils import config
from utils.data import breed_names, get_split, make_loaders
from utils.metrics import multiclass_metrics, per_class
from utils.models import PretrainedMobileNet
from utils.plots import confusion_big, learning_curves, mistakes_grid
from utils.train import fit, predict, set_seed

PHASE1_EPOCHS = 5
PHASE2_EPOCHS = 15
BATCH = 64
LR_HEAD = 1e-3
LR_BACKBONE = 1e-4
WEIGHT_DECAY = 0.01
PRETRAINED = True
N_MISTAKES = 12


def build(start):
    model = PretrainedMobileNet(n_out=1, pretrained=PRETRAINED)
    if start == "binary":
        state = torch.load(config.OUT_ROOT / "task2_full" / "best.pt", map_location="cpu")
        model.load_state_dict(state)
    # new last layer: 37 breeds instead of one cat/dog logit
    model.net.classifier[1] = nn.Linear(model.net.last_channel, config.N_BREEDS)
    model.n_out = config.N_BREEDS
    return model


def set_frozen(model, frozen):
    model.frozen = frozen
    for p in model.net.features.parameters():
        p.requires_grad = not frozen


def train_two_phases(model, loaders, out):
    loss_fn = nn.CrossEntropyLoss()
    head = model.net.classifier.parameters

    # phase 1: only the new layer
    set_frozen(model, True)
    opt = torch.optim.AdamW(head(), lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    h1 = fit(model, loaders, loss_fn, opt, PHASE1_EPOCHS, out / "phase1")

    # phase 2: everything, starting from the end of phase 1
    set_frozen(model, False)
    opt = torch.optim.AdamW([{"params": head(), "lr": LR_HEAD},
                             {"params": model.net.features.parameters(), "lr": LR_BACKBONE}],
                            weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=PHASE2_EPOCHS)
    h2 = fit(model, loaders, loss_fn, opt, PHASE2_EPOCHS, out / "phase2", sched)

    # one history for both phases; best epoch = lowest val loss over both
    hist = {k: h1[k] + h2[k] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time")}
    best = int(np.argmin(hist["val_loss"])) + 1
    hist["best_epoch"] = best
    hist["train_time_s"] = h1["train_time_s"] + h2["train_time_s"]
    if "peak_gpu_mem_mb" in h2:
        hist["peak_gpu_mem_mb"] = max(h1["peak_gpu_mem_mb"], h2["peak_gpu_mem_mb"])
        hist["gpu"] = h2["gpu"]
    (out / "history.json").write_text(json.dumps(hist, indent=1))

    best_file = out / ("phase1" if best <= PHASE1_EPOCHS else "phase2") / "best.pt"
    model.load_state_dict(torch.load(best_file, map_location="cpu"))
    return hist


def evaluate(model, loaders, names, hist, out, title):
    probs, y = predict(model, loaders["test"])
    pred = probs.argmax(1)
    np.savez(out / "test_scores.npz", probs=probs, y=y)

    m = multiclass_metrics(probs, y, len(names))
    cm = np.zeros((len(names), len(names)), dtype=int)
    np.add.at(cm, (y, pred), 1)
    classes = per_class(probs, y, names)
    with open(out / "per_class.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=classes[0].keys())
        w.writeheader()
        w.writerows(classes)

    # most confused pairs (true -> predicted), off the diagonal
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = [(int(off[i, j]), names[i], names[j]) for i, j in zip(*np.unravel_index(
        np.argsort(off, axis=None)[::-1][:10], off.shape)) if off[i, j] > 0]

    m.update(lowest_f1=sorted(classes, key=lambda c: c["f1"])[:5],
             most_confused=[{"true": t, "pred": p, "count": c} for c, t, p in pairs],
             best_epoch=hist["best_epoch"], epochs=PHASE1_EPOCHS + PHASE2_EPOCHS,
             phase1_epochs=PHASE1_EPOCHS, train_time_s=hist["train_time_s"],
             peak_gpu_mem_mb=hist.get("peak_gpu_mem_mb"), gpu=hist.get("gpu"),
             val_acc_epoch1=hist["val_acc"][0], best_val_acc=max(hist["val_acc"]))
    (out / "metrics.json").write_text(json.dumps(m, indent=1, default=float))
    np.savetxt(out / "confusion.csv", cm, fmt="%d", delimiter=",")

    learning_curves(hist, out / "curves.png", title, phase_epoch=PHASE1_EPOCHS + 1)
    confusion_big(cm, names, out / "confusion.png", title + " - test")

    # the wrong answers the network was most sure about
    test_names = [r[0] for r in loaders["test"].dataset.records]
    wrong = np.where(pred != y)[0]
    wrong = wrong[np.argsort(-probs[wrong, pred[wrong]])][:N_MISTAKES]
    items = [(test_names[i], names[y[i]], names[pred[i]], float(probs[i, pred[i]])) for i in wrong]
    if items:
        mistakes_grid(items, config.DATA_ROOT / "oxford-iiit-pet" / "images", out / "mistakes.png")

    print(json.dumps({k: v for k, v in m.items() if not isinstance(v, list)}, indent=1, default=float))
    print("lowest F1:", [(c["class"], round(c["f1"], 3)) for c in m["lowest_f1"]])
    print("most confused:", pairs[:5])
    return m


def main():
    train, val = get_split()
    names = breed_names(train + val)
    loaders = make_loaders("breed", batch_size=BATCH, augment=True)
    results = {}
    for start in ("binary", "imagenet"):
        out = config.OUT_ROOT / f"task3_{start}"
        out.mkdir(parents=True, exist_ok=True)
        print(f"\n=== start from {start} weights")
        set_seed(0)
        model = build(start)
        hist = train_two_phases(model, loaders, out)
        results[start] = (evaluate(model, loaders, names, hist, out,
                                   f"MobileNetV2, 37 breeds, start: {start}"), hist)

    # compare the two starting points
    out = config.OUT_ROOT / "task3_compare"
    out.mkdir(parents=True, exist_ok=True)
    keys = ("accuracy", "f1_macro", "roc_auc_macro", "ap_macro", "val_acc_epoch1",
            "best_val_acc", "best_epoch", "train_time_s")
    (out / "compare.json").write_text(json.dumps(
        {s: {k: r[0][k] for k in keys} for s, r in results.items()}, indent=1, default=float))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for start, (_, h) in results.items():
        ep = np.arange(1, len(h["val_loss"]) + 1)
        axes[0].plot(ep, h["val_loss"], label=f"start: {start}")
        axes[1].plot(ep, h["val_acc"], label=f"start: {start}")
    for ax, name in zip(axes, ("val loss", "val accuracy")):
        ax.axvline(PHASE1_EPOCHS + 0.5, color="black", ls=":", lw=1)
        ax.set_xlabel("epoch")
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("37 breeds: start from cat/dog weights vs ImageNet weights")
    fig.tight_layout()
    fig.savefig(out / "start_compare.png", dpi=150)
    plt.close(fig)
    print("saved to", config.OUT_ROOT)


if __name__ == "__main__":
    main()
