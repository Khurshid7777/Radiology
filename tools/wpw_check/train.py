"""D429: train and export the WPW network on median beats (cardiolens.ml.wpw_check.median_beats).

    python train.py train --data beats.0.npz ... --seed 11 --out n11.pt [--fold 0..4]
    python train.py export n11.pt n12.pt n13.pt n14.pt --out models/wpw_check/wpw_check_d429.onnx

A data file holds x (n, 12, 190) uV, k (n, 12) masks and i, a JSON list with "wpw" and "group" (the patient) per beat;
with --fold that fifth of the groups is left out and its probabilities are written beside the network. Needs torch, onnx.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "af_check"))
EPOCHS, BATCH_NEG, BATCH_POS = 26, 112, 16


class Net(nn.Module):
    def __init__(self, c: int = 48, d: float = 0.3):
        super().__init__()

        def f(a, b, k, st):
            return nn.Sequential(nn.Conv1d(a, b, k, st, k // 2, bias=False), nn.BatchNorm1d(b), nn.ReLU())
        self.b = nn.Sequential(f(24, c, 7, 1), f(c, c, 7, 2), f(c, c, 5, 2), nn.Dropout(d), f(c, 2 * c, 5, 2),
                               f(2 * c, 2 * c, 3, 1))
        self.h = nn.Sequential(nn.Dropout(d), nn.Linear(2 * c * 24, 32), nn.ReLU(), nn.Dropout(d), nn.Linear(32, 1))

    def forward(self, x):
        return self.h(self.b(x).flatten(1))[:, 0]


class Ensemble(nn.Module):
    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        return torch.stack([n(x) for n in self.nets]).mean(0)


def load(files):
    x, k, i = [], [], []
    for f in sorted(files):
        z = np.load(f)
        x.append(z["x"])
        k.append(z["k"])
        i += json.loads(str(z["i"]))
    y = np.array([q["wpw"] for q in i], np.float32)
    groups = [q["group"] for q in i]
    with_wpw = {g for g, v in zip(groups, y, strict=True) if v}
    r, fold = np.random.default_rng(7), {}
    for part in (sorted(with_wpw), [g for g in sorted(set(groups)) if g not in with_wpw]):
        r.shuffle(part)
        fold.update({g: n % 5 for n, g in enumerate(part)})
    return np.concatenate(x), np.concatenate(k), y, np.array([fold[g] for g in groups])


def scaled(x, k):
    return np.concatenate([np.clip(x / 500, -8, 8) * k[:, :, None], np.repeat(k[:, :, None], x.shape[2], 2)],
                          1).astype(np.float32)


def augmented(x, k, r):
    """Time stretch and shift, gain, noise, baseline, dropped leads; and the columns and rows of a page out of step: they
    are printed at different times, so their R peaks are lined up to ~0.1 s only, which read as an early start of the QRS."""
    x, k = x.copy(), k.copy()
    n, _, length = x.shape
    t = np.arange(length)
    kind = r.random(n)
    for i in range(n):
        if kind[i] < 0.5:                                        # columns of 3 leads, or single rows
            by = np.repeat(r.normal(0, 10, 4), 3) if kind[i] < 0.3 else r.normal(0, 7, 12) * (r.random(12) < 0.4)
            for j, d in enumerate(np.clip(by, -25, 25).round().astype(int)):
                x[i, j] = x[i, j][np.clip(t - d, 0, length - 1)]
        q = np.clip((t - 80) * r.uniform(0.93, 1.07) + 80 + r.uniform(-3, 3), 0, length - 1)
        a = q.astype(int)
        w, b = q - a, np.minimum(a + 1, length - 1)
        x[i] = x[i][:, a] * (1 - w) + x[i][:, b] * w
    x *= r.uniform(0.75, 1.3, (n, 1, 1)) * r.uniform(0.9, 1.1, (n, 12, 1))
    x += r.normal(0, 1, x.shape) * r.uniform(0, 25, (n, 1, 1))
    x += r.normal(0, 30, (n, 12, 1))
    k[r.random((n, 12)) < r.choice([0, 0, 0.1, 0.3], (n, 1))] = 0
    return x, k


def train(a) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    r = np.random.default_rng(a.seed)
    x, k, y, fold = load(a.data)
    seen, held = np.where(fold != a.fold)[0], np.where(fold == a.fold)[0]
    pos, neg = seen[y[seen] == 1], seen[y[seen] == 0]
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=2e-2)
    steps = len(neg) // BATCH_NEG
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, EPOCHS * steps)
    for _ in range(EPOCHS):
        net.train()
        r.shuffle(neg)
        for i in range(steps):
            b = np.r_[neg[i * BATCH_NEG:(i + 1) * BATCH_NEG], r.choice(pos, BATCH_POS)]
            xb, kb = augmented(x[b], k[b], r)
            loss = nn.functional.binary_cross_entropy_with_logits(net(torch.tensor(scaled(xb, kb))),
                                                                  torch.tensor(y[b] * 0.97 + 0.01))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    torch.save(net.state_dict(), a.out)
    if len(held):
        with torch.no_grad():
            p = torch.sigmoid(net(torch.tensor(scaled(x[held], k[held])))).numpy()
        np.savez(a.out.with_suffix(".held.npz"), index=held, p=p)


def export(a) -> None:
    import onnxruntime as ort
    from half import half_weights

    nets = []
    for f in a.nets:
        n = Net()
        n.load_state_dict(torch.load(f, weights_only=True))
        nets.append(n.eval())
    e = Ensemble(nets).eval()
    torch.onnx.export(e, torch.randn(2, 24, 190), str(a.out), input_names=["x"], output_names=["z"], opset_version=17,
                      dynamic_axes={"x": {0: "n"}, "z": {0: "n"}}, dynamo=False)
    half_weights(a.out)
    x = torch.randn(4, 24, 190)
    got = ort.InferenceSession(str(a.out)).run(None, {"x": x.numpy()})[0]
    print("bytes", a.out.stat().st_size, "largest difference", np.abs(got - e(x).detach().numpy()).max())


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, nargs="+", required=True)
    t.add_argument("--seed", type=int, default=11)
    t.add_argument("--fold", type=int, default=-1)
    t.add_argument("--out", type=Path, required=True)
    t.set_defaults(run=train)
    e = sub.add_parser("export")
    e.add_argument("nets", type=Path, nargs="+")
    e.add_argument("--out", type=Path, required=True)
    e.set_defaults(run=export)
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
