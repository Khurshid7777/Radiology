"""D433: train one network that tells a junctional rhythm (no P before the QRS, or a retrograde one) from everything else.

    python tools/junction_check/train.py train --data site.*.npz --seed 71 --fold 0 --out n71.0.pt     (--fold -1: on all)
    python tools/junction_check/train.py export n71.pt n72.pt ... --out models/junction_check/junction_check_d433.onnx

``--data``: .npz with x (n, 12, 230) the median beats of cardiolens.ml.junction_check, k (n, 12) their masks and i, a
json list of {name, sex, age, dx, rr, cv}: the site's own beats of Chapman / Ningbo records whose number does not divide by 4
(those are the acceptance). Records of one patient are not marked in that database and junctional ones stand in a row, so the
same sex and age within 20 numbers counts as one patient and stays in one fold. Needs torch, which the site does not.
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
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from cardiolens.ml.junction_check import BEFORE_S, N, network_input

JUNCTIONAL, ESCAPE = {"29320008", "426664006", "426648003"}, {"426995002"}
NO_P_EITHER = {"5609005", "81898007"}        # sinus arrest, ventricular escape rhythm: not trained on, counted as false
R_AT = round(BEFORE_S * 250)
AF, SINUS = {"164889003", "164890007"}, {"426783006", "426177001", "427084000", "427393009"}
NEAR, FOLDS, EPOCHS, STEPS, BATCH, POS = 20, 5, 10, 220, 96, 12
CHANNELS = 38


class Net(nn.Module):
    def __init__(self, c: int = 40):
        super().__init__()

        def block(i, o, k, s=1):
            return [nn.Conv1d(i, o, k, stride=s, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU()]
        self.a = nn.Sequential(*block(CHANNELS, c, 9, 2), *block(c, c, 7), nn.MaxPool1d(2),
                               *block(c, c, 5), nn.MaxPool1d(2), *block(c, c, 3))
        self.h = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(c * 28, 48), nn.ReLU(), nn.Dropout(0.3),
                               nn.Linear(48, 1))

    def forward(self, x):
        return self.h(self.a(x))[:, 0]


class Ensemble(nn.Module):
    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        p = torch.stack([torch.sigmoid(n(x)) for n in self.nets]).mean(0)
        return torch.log(p / (1 - p))


def kind(dx: set) -> str:
    """target / unsure (with a sinus or AF label as well, or single escape beats: neither trained on nor counted) / other"""
    if dx & (JUNCTIONAL | ESCAPE):
        return "target" if dx & JUNCTIONAL and not dx & (AF | SINUS) else "unsure"
    return "other"


def patients(rows: list[dict]) -> list[int]:
    """A group number for each record: junctional ones of the same sex and age within NEAR numbers are one patient."""
    group = list(range(len(rows)))
    jr = sorted((int(q["name"][2:]), k) for k, q in enumerate(rows) if kind(set(q["dx"])) != "other")
    for a, (na, ka) in enumerate(jr):
        for nb, kb in jr[a + 1:]:
            if nb - na > NEAR:
                break
            if (rows[ka]["sex"], rows[ka]["age"]) == (rows[kb]["sex"], rows[kb]["age"]):
                old, new = group[kb], group[ka]
                group = [new if g == old else g for g in group]
    return group


def load(files):
    x, k, rows = [], [], []
    for f in sorted(files):
        z = np.load(f)
        x.append(z["x"])
        k.append(z["k"])
        rows += json.loads(str(z["i"]))
    group = np.array(patients(rows))
    kinds = np.array([kind(set(q["dx"])) for q in rows])
    r, fold = np.random.default_rng(433), {}
    for part in (sorted(set(group[kinds == "target"])), sorted(set(group) - set(group[kinds == "target"]))):
        part = list(part)
        r.shuffle(part)
        fold.update({g: n % FOLDS for n, g in enumerate(part)})
    return np.concatenate(x), np.concatenate(k), rows, kinds, np.array([fold[g] for g in group])


def augmented(x, k, rr, cv, r):
    """Gain, noise, stretch and shift, dropped leads, and the columns of a page out of step (as in tools/wpw_check)."""
    x, k = x.copy(), k.copy()
    n, _, length = x.shape
    t = np.arange(length)
    kinds = r.random(n)
    for i in range(n):
        if kinds[i] < 0.4:
            by = np.repeat(r.normal(0, 6, 4), 3) if kinds[i] < 0.25 else r.normal(0, 5, 12) * (r.random(12) < 0.4)
            for j, d in enumerate(np.clip(by, -15, 15).round().astype(int)):
                x[i, j] = x[i, j][np.clip(t - d, 0, length - 1)]
        q = np.clip((t - R_AT) * r.uniform(0.95, 1.05) + R_AT + r.uniform(-3, 3), 0, length - 1)
        a = q.astype(int)
        w, b = q - a, np.minimum(a + 1, length - 1)
        x[i] = x[i][:, a] * (1 - w) + x[i][:, b] * w
    x *= r.uniform(0.7, 1.4, (n, 1, 1)) * r.uniform(0.9, 1.1, (n, 12, 1))
    x += r.normal(0, 1, x.shape) * r.uniform(0, 12, (n, 1, 1))
    k[r.random((n, 12)) < r.choice([0, 0, 0.1, 0.3], (n, 1))] = 0
    return x, k, rr * r.uniform(0.93, 1.07, n), cv


def tensor(x, k, rr, cv):
    return torch.from_numpy(np.concatenate([network_input(*q) for q in zip(x, k, rr, cv, strict=True)]))


def train(a) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    r = np.random.default_rng(a.seed)
    x, k, rows, kinds, fold = load(a.data)
    rr, cv = (np.array([q[c] for q in rows], np.float32) for c in ("rr", "cv"))
    y = (kinds == "target").astype(np.float32)
    skip = (kinds == "unsure") | np.array([bool(NO_P_EITHER & set(q["dx"])) for q in rows])
    seen, held = np.where((fold != a.fold) & ~skip)[0], np.where(fold == a.fold)[0]
    pos, neg = seen[y[seen] == 1], seen[y[seen] == 0]
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=EPOCHS * STEPS)
    for _ in range(EPOCHS):
        net.train()
        for _ in range(STEPS):
            b = np.r_[r.choice(neg, BATCH - POS), r.choice(pos, POS)]
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(tensor(*augmented(x[b], k[b], rr[b], cv[b], r))), torch.from_numpy(y[b] * 0.96 + 0.01))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    torch.save(net.state_dict(), a.out)
    if len(held):
        with torch.no_grad():
            p = np.concatenate([torch.sigmoid(net(tensor(x[q], k[q], rr[q], cv[q]))).numpy()
                                for q in np.array_split(held, 20)])
        np.savez(a.out.with_suffix(".held.npz"), index=held, p=p)
    print("seed", a.seed, "fold", a.fold, "targets", len(pos), "others", len(neg), "loss", round(loss.item(), 4), flush=True)


def export(a) -> None:
    import onnxruntime as ort
    from half import half_weights

    nets = []
    for f in a.nets:
        n = Net()
        n.load_state_dict(torch.load(f, weights_only=True))
        nets.append(n.eval())
    e = Ensemble(nets).eval()
    torch.onnx.export(e, torch.randn(2, CHANNELS, N), str(a.out), input_names=["x"], output_names=["z"], opset_version=17,
                      dynamic_axes={"x": {0: "n"}, "z": {0: "n"}}, dynamo=False)
    half_weights(a.out)
    x = torch.randn(4, CHANNELS, N)
    got = ort.InferenceSession(str(a.out)).run(None, {"x": x.numpy()})[0]
    print("bytes", a.out.stat().st_size, "largest difference", np.abs(got - e(x).detach().numpy()).max())


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, nargs="+", required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--fold", type=int, default=-1)
    t.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("export")
    e.add_argument("nets", type=Path, nargs="+")
    e.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    train(a) if a.what == "train" else export(a)


if __name__ == "__main__":
    main()
