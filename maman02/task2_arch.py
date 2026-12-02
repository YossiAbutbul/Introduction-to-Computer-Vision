"""
task2_arch.py - Task 2.1: looking at the MobileNetV2 architecture.
Runs one 224x224 image through the network and writes, for every block,
its type, expansion factor, stride, channels, output size and parameters.
Results in OUT_ROOT/task2_arch.
"""

import csv
import json

import torch
from torchvision.models import mobilenet_v2
from torchvision.models.mobilenetv2 import InvertedResidual

from utils import config
from utils.models import PetCNN, PretrainedMobileNet
from utils.train import count_flops, count_params


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def layer_outputs(model):
    """How many numbers all the layers output for one 224x224 image.
    In training these outputs are kept for backpropagation, so this is a
    rough measure of the activation memory."""
    total = 0

    def hook(m, x, y):
        nonlocal total
        total += y.numel()
    hooks = [m.register_forward_hook(hook) for m in model.modules() if not list(m.children())]
    model.train()
    model(torch.zeros(2, 3, 224, 224))   # 2 images, BatchNorm needs more than 1 in train mode
    for h in hooks:
        h.remove()
    return total // 2


def block_info(i, block, out_shape):
    """One row of the table for features[i]."""
    if isinstance(block, InvertedResidual):
        first = block.conv[0]
        c_in = first[0].in_channels
        # with expansion the first layer is a 1x1 conv to t * c_in channels
        t = first[0].out_channels // c_in if first[0].kernel_size == (1, 1) else 1
        kind, stride = "inverted residual", block.stride
        skip = block.use_res_connect
    else:
        conv = block[0]
        c_in, t = conv.in_channels, None
        kind = f"conv {conv.kernel_size[0]}x{conv.kernel_size[1]}"
        stride, skip = conv.stride[0], False
    return {"index": i, "type": kind, "t": t, "stride": stride, "skip": skip,
            "c_in": c_in, "c_out": out_shape[1], "out_h": out_shape[2],
            "out_w": out_shape[3], "params": n_params(block)}


def main():
    out = config.OUT_ROOT / "task2_arch"
    out.mkdir(parents=True, exist_ok=True)

    # the original network (1000 ImageNet classes); weights are not needed here
    net = mobilenet_v2(weights=None).eval()
    shapes = {}
    for i, block in enumerate(net.features):
        block.register_forward_hook(lambda m, x, y, i=i: shapes.__setitem__(i, tuple(y.shape)))
    with torch.no_grad():
        net(torch.zeros(1, 3, 224, 224))

    rows = [block_info(i, b, shapes[i]) for i, b in enumerate(net.features)]
    with open(out / "blocks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    # stages: consecutive inverted residual blocks with the same output channels
    stages = []
    for r in rows:
        if r["type"] == "inverted residual" and stages and stages[-1]["type"] == r["type"] \
                and stages[-1]["c_out"] == r["c_out"]:
            s = stages[-1]
            s["n"] += 1
            s["params"] += r["params"]
            s["blocks"] = f"{s['blocks'].split('-')[0]}-{r['index']}"
        else:
            stages.append({"blocks": str(r["index"]), "type": r["type"], "t": r["t"], "n": 1,
                           "stride": r["stride"], "c_out": r["c_out"],
                           "out": f"{r['out_h']}x{r['out_w']}x{r['c_out']}", "params": r["params"]})
    with open(out / "stages.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=stages[0].keys())
        w.writeheader()
        w.writerows(stages)

    last = shapes[len(net.features) - 1]
    summary = {
        "params_total": n_params(net),
        "params_features": n_params(net.features),
        "params_classifier": n_params(net.classifier),
        "classifier": str(net.classifier),
        "last_feature_map": f"{last[2]}x{last[3]}x{last[1]}",
        "downsampling_blocks": [r["index"] for r in rows if r["stride"] == 2],
        "flops_imagenet_head": count_flops(net),
        # the version used in tasks 2.2-2.3: one logit instead of 1000 classes
        "params_finetuned": count_params(PretrainedMobileNet(n_out=1, pretrained=False)),
        "flops_finetuned": count_flops(PretrainedMobileNet(n_out=1, pretrained=False)),
        "params_my_cnn": count_params(PetCNN(n_out=1)),
        "flops_my_cnn": count_flops(PetCNN(n_out=1)),
        "layer_outputs_finetuned": layer_outputs(PretrainedMobileNet(n_out=1, pretrained=False)),
        "layer_outputs_my_cnn": layer_outputs(PetCNN(n_out=1)),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "model.txt").write_text(str(net))

    for s in stages:
        print(f"{s['blocks']:>6}  {s['type']:18s} t={str(s['t']):4s} n={s['n']}  "
              f"stride {s['stride']}  -> {s['out']:12s} params {s['params']:,}")
    print(json.dumps(summary, indent=1))
    print("saved to", out)


if __name__ == "__main__":
    main()
