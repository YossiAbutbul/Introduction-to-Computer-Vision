"""
task2_compare.py - Task 2.3: my CNN (task 1.1) against the fine-tuned MobileNetV2 (task 2.2).
Only reads saved results, nothing is trained here:
ROC and PR curves on the same plot, metrics, size, time, memory and
how fast each model converges. Results in OUT_ROOT/task2_compare.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils import config
from utils.plots import roc_pr

MODELS = {
    "my CNN": "task1_cnn",
    "MobileNetV2 fine-tuned": "task2_full",
    "MobileNetV2 head only": "task2_head",
}
ACC_LEVELS = (0.90, 0.94)


def result_dir(task):
    """Results of this run, or the ones saved in the repo (task 1.1 was run earlier)."""
    d = config.OUT_ROOT / task
    return d if (d / "metrics.json").exists() else config.MAMAN_DIR / "outputs" / task


def first_epoch(values, level):
    """First epoch where values >= level (None if never)."""
    return next((e + 1 for e, v in enumerate(values) if v >= level), None)


def main():
    out = config.OUT_ROOT / "task2_compare"
    out.mkdir(parents=True, exist_ok=True)

    curves, table, hists = {}, {}, {}
    for name, task in MODELS.items():
        d = result_dir(task)
        m = json.loads((d / "metrics.json").read_text())
        h = json.loads((d / "history.json").read_text())
        s = np.load(d / "test_scores.npz")
        curves[name] = (s["p_dog"], s["y"])
        hists[name] = h
        row = {k: m[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc",
                                 "average_precision", "confusion_matrix", "params", "flops",
                                 "epochs", "best_epoch", "train_time_s", "peak_gpu_mem_mb")}
        row["params_trained"] = m.get("params_trained", m["params"])
        row["mean_epoch_s"] = float(np.mean(h["epoch_time"]))
        row["val_acc_epoch1"] = h["val_acc"][0]
        row["best_val_acc"] = max(h["val_acc"])
        for lvl in ACC_LEVELS:
            row[f"first_epoch_val_acc_{int(lvl * 100)}"] = first_epoch(h["val_acc"], lvl)
        table[name] = row
    (out / "compare.json").write_text(json.dumps(table, indent=1))

    roc_pr(curves, out / "roc.png", out / "pr.png")

    # convergence: val (solid) and train (dashed) for every model
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (name, h), color in zip(hists.items(), ("C0", "C1", "C2")):
        ep = np.arange(1, len(h["val_loss"]) + 1)
        for ax, key in ((axes[0], "loss"), (axes[1], "acc")):
            ax.plot(ep, h[f"val_{key}"], color=color, label=f"{name} - val")
            ax.plot(ep, h[f"train_{key}"], color=color, ls="--", lw=1, label=f"{name} - train")
    axes[0].set_ylabel("loss")
    axes[1].set_ylabel("accuracy")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("convergence: my CNN vs MobileNetV2")
    fig.tight_layout()
    fig.savefig(out / "convergence.png", dpi=150)
    plt.close(fig)

    for name, r in table.items():
        print(f"{name:24s} acc {r['accuracy']:.4f}  P {r['precision']:.4f}  R {r['recall']:.4f}  "
              f"F1 {r['f1']:.4f}  AUC {r['roc_auc']:.4f}  AP {r['average_precision']:.4f}  "
              f"params {r['params']:,}  FLOPs {r['flops'] / 1e9:.2f}G  "
              f"time {r['train_time_s'] / 60:.1f} min  mem {r['peak_gpu_mem_mb']} MB  "
              f"val acc ep1 {r['val_acc_epoch1']:.3f}  >=94% at epoch {r['first_epoch_val_acc_94']}")
    print("saved to", out)


if __name__ == "__main__":
    main()
