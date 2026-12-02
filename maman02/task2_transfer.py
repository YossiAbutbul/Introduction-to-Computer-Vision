"""
task2_transfer.py - Task 2.2: fine-tuning MobileNetV2 (ImageNet weights) for cat vs dog.
Two runs with the same data, augmentation and batch size as task 1.1:
  head  - backbone frozen, only the new last layer is trained
  full  - the whole network is trained, smaller learning rate for the backbone
The epoch with the lowest val loss is evaluated on the test set.
Results in OUT_ROOT/task2_head and OUT_ROOT/task2_full.
"""

import json

import numpy as np
import torch
import torch.nn as nn

from utils import config
from utils.data import make_loaders
from utils.metrics import binary_metrics
from utils.models import PretrainedMobileNet
from utils.plots import confusion, learning_curves, roc_pr
from utils.train import count_flops, count_params, fit, predict, set_seed

EPOCHS = 15
BATCH = 64
LR_HEAD = 1e-3       # new last layer
LR_BACKBONE = 1e-4   # pretrained layers (full run only)
WEIGHT_DECAY = 0.01
PRETRAINED = True

RUNS = {
    "head": {"freeze": True, "title": "MobileNetV2, head only"},
    "full": {"freeze": False, "title": "MobileNetV2, full fine-tuning"},
}


def run(name, freeze, title, loaders):
    out = config.OUT_ROOT / f"task2_{name}"
    set_seed(0)
    model = PretrainedMobileNet(n_out=1, freeze_backbone=freeze, pretrained=PRETRAINED)
    n_params = count_params(model)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    flops = count_flops(model)
    print(f"\n=== {title}: parameters {n_params:,} (trained {n_train:,}), "
          f"FLOPs per image {flops / 1e9:.3f} G")

    head = list(model.net.classifier.parameters())
    groups = [{"params": head, "lr": LR_HEAD}]
    if not freeze:
        groups.append({"params": model.net.features.parameters(), "lr": LR_BACKBONE})
    opt = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    hist = fit(model, loaders, nn.BCEWithLogitsLoss(), opt, EPOCHS, out, sched)

    model.load_state_dict(torch.load(out / "best.pt", map_location="cpu"))
    p_dog, y = predict(model, loaders["test"])
    np.savez(out / "test_scores.npz", p_dog=p_dog, y=y)
    m = binary_metrics(p_dog, y)
    m.update(params=n_params, params_trained=n_train, flops=flops,
             best_epoch=hist["best_epoch"], epochs=EPOCHS,
             train_time_s=hist["train_time_s"], peak_gpu_mem_mb=hist.get("peak_gpu_mem_mb"),
             gpu=hist.get("gpu"))
    (out / "metrics.json").write_text(json.dumps(m, indent=1))

    learning_curves(hist, out / "curves.png", title)
    confusion(m["confusion_matrix"], ["cat", "dog"], out / "confusion.png", title + " - test")
    roc_pr({title: (p_dog, y)}, out / "roc.png", out / "pr.png")
    print(json.dumps({k: v for k, v in m.items() if k != "confusion_matrix"}, indent=1))
    print("confusion (rows true cat/dog):", m["confusion_matrix"])


def main():
    loaders = make_loaders("species", batch_size=BATCH, augment=True)
    for name, cfg in RUNS.items():
        run(name, cfg["freeze"], cfg["title"], loaders)


if __name__ == "__main__":
    main()
