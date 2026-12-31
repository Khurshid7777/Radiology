"""D441: the two networks of cardiolens.ml.child_svt_check, trained on children further from networks trained on adults.

    python tools/child_svt_check/train.py long  --data <dir> --start a31.pt --seed 31 --fold 0 --out l31.0.pt    (--fold -1: on all)
    python tools/child_svt_check/train.py adult --adults <d433 beats.npz> --seed 81 --out b81.pt
    python tools/child_svt_check/train.py beat  --data <dir> --start b81.pt --seed 81 --fold 0 --out c81.0.pt
    python tools/child_svt_check/train.py export --long l31.pt ... --beat c81.pt ... --out models/child_svt_check

``--data``: long.npz (x: n, 24, 1000 of ml.af_check.network_input) + long.json, beat.npz (x: n, 12, 230 median beats of
ml.junction_check, k their masks) + beat.json; the json rows hold file, pt (patient), g (group), age, hr / rr, cv. Groups: SVT,
JT, EAT (junctional and ectopic atrial tachycardia), AFL, VT, AF, ST (sinus tachycardia), N, other of ZZU-pECG and L:<label> of
the Leipzig database. Patients of odd numbers only: the even ones are the acceptance. ``long`` starts from the networks of D431
(tools/svt_check), ``adult`` from nothing on the beats of tools/junction_check. Needs torch, which the site does not.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / "junction_check"), str(ROOT / "tools" / "af_check"), str(ROOT / "src")]

import train as beats  # tools/junction_check/train.py
from net import Net as LongNet
from net import tremor

from cardiolens.ml.child_svt_check import fastest_sinus, with_rate_for_age

POSITIVE = {"SVT", "JT", "EAT", "L:AVRT", "L:AVNRT", "L:AVNRT+BII"}
ADULT_SVT = {"713422000", "426761007", "67198005", "233896004", "233897008", "426648003"}
WEIGHT = {"SVT": 8, "JT": 5, "EAT": 2, "L:AVRT": 3, "L:AVNRT": 6, "L:AVNRT+BII": 2, "ST": 1.2, "AFL": 0, "VT": 0.5}
STEPS, ADULT_STEPS = 350, 1400


def fold_of(rows) -> np.ndarray:
    return np.array([(int(q["pt"][1:]) // 2) % 5 for q in rows])


def long_batch(x16, i, r):
    x = x16[i].astype(np.float32)
    for k in range(len(i)):
        s = r.uniform(0.88, 1.14)
        t = np.clip((np.arange(1000) - 500) * s + 500, 0, 999)
        a = t.astype(int)
        w = (t - a).astype(np.float32)
        x[k] = x[k][:, a] * (1 - w) + x[k][:, np.minimum(a + 1, 999)] * w
        x[k, :12] = np.clip(x[k, :12] * r.uniform(0.6, 1.4) + np.asarray(tremor(r)) / 250 * x[k, 12:], -8, 8)
        if r.random() < 0.3:
            off = r.choice(12, r.integers(1, 4), replace=False)
            off = off[off != 1]
            x[k, off], x[k, 12 + off] = 0, 0
    x[:, 12:] = x[:, 12:] > 0.5
    return torch.from_numpy(x)


def long(a) -> None:
    x, rows = np.load(a.data / "long.npz")["x"], json.loads((a.data / "long.json").read_text())
    y = np.array([q["g"] in POSITIVE and (q["hr"] or 200) >= 110 for q in rows], np.float32)
    w = np.array([{**WEIGHT, "L:N": 1.5, "N": 0.4}.get(q["g"], 0.6) * (2 if q["g"] == "ST" and q["hr"] >= 150 else 1) for q in rows])
    files = [q["file"] for q in rows]
    w = w / np.array([files.count(f) for f in files])
    w[[q["g"] == "EAT" and (q["hr"] or 0) < 110 for q in rows]] = 0
    seen = np.where((fold_of(rows) != a.fold) & (w > 0))[0]
    r = np.random.default_rng(a.seed * 10 + a.fold)
    torch.manual_seed(a.seed * 10 + a.fold)
    net = LongNet()
    net.load_state_dict(torch.load(a.start, map_location="cpu", weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), 6e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 8e-4, total_steps=STEPS)
    net.train()
    for _ in range(STEPS):
        i = r.choice(seen, 48, p=w[seen] / w[seen].sum())
        loss = nn.functional.binary_cross_entropy_with_logits(net(long_batch(x, i, r)), torch.from_numpy(y[i] * 0.94 + 0.03))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()
    torch.save(net.state_dict(), a.out)


def beat_step(net, opt, sched, x, k, rr, cv, rel, y, r) -> None:
    t = beats.tensor(*beats.augmented(x, k, rr, cv, r)).numpy()
    t = with_rate_for_age(t, rel * r.uniform(0.96, 1.04, len(rel)))
    loss = nn.functional.binary_cross_entropy_with_logits(net(torch.from_numpy(t)), torch.from_numpy(y * 0.94 + 0.03))
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()


def adult(a) -> None:
    z = np.load(a.adults)
    rows = json.loads(str(z["i"]))
    dx = [set(q["dx"]) for q in rows]
    age = np.array([float(q["age"]) if str(q["age"]).replace(".", "").isdigit() and float(q["age"]) else 50.0 for q in rows])
    hr = np.array([60 / max(q["rr"], 0.2) for q in rows])
    ok = (hr >= 90) & ~np.array(["164890007" in d and not d & ADULT_SVT for d in dx])
    x, k = z["x"][ok], z["k"][ok]
    rr, cv = (np.array([q[c] for q in rows])[ok] for c in ("rr", "cv"))
    rel, y = (hr / (210 - 0.65 * age))[ok], np.array([bool(d & ADULT_SVT) for d in dx], np.float32)[ok]
    w = np.where(np.array(["427084000" in d for d in dx])[ok], 2.0, 0.7) * (y == 0)
    torch.manual_seed(a.seed)
    r = np.random.default_rng(a.seed)
    net = beats.Net()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=ADULT_STEPS)
    net.train()
    for _ in range(ADULT_STEPS):
        i = np.r_[r.choice(len(y), 72, p=w / w.sum()), r.choice(np.where(y == 1)[0], 24)]
        beat_step(net, opt, sched, x[i], k[i], rr[i], cv[i], rel[i], y[i], r)
    torch.save(net.state_dict(), a.out)


def beat(a) -> None:
    z, rows = np.load(a.data / "beat.npz"), json.loads((a.data / "beat.json").read_text())
    rr, cv = (np.array([q[c] for q in rows]) for c in ("rr", "cv"))
    rel = np.array([60 / q["rr"] / fastest_sinus(q["age"]) for q in rows])
    y = np.array([q["g"] in POSITIVE for q in rows], np.float32)
    w = np.array([WEIGHT.get(q["g"], 0.6) for q in rows])
    seen = np.where((fold_of(rows) != a.fold) & (w > 0))[0]
    r = np.random.default_rng(a.seed * 10 + a.fold)
    torch.manual_seed(a.seed * 10 + a.fold)
    net = beats.Net()
    net.load_state_dict(torch.load(a.start, map_location="cpu", weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 8e-4, total_steps=STEPS)
    net.train()
    for _ in range(STEPS):
        i = r.choice(seen, 64, p=w[seen] / w[seen].sum())
        beat_step(net, opt, sched, z["x"][i], z["k"][i], rr[i], cv[i], rel[i], y[i], r)
    torch.save(net.state_dict(), a.out)


class Mean(nn.Module):
    """Mean logit of several networks."""

    def __init__(self, nets):
        super().__init__()
        self.m = nn.ModuleList(nets)

    def forward(self, x):
        return torch.stack([m(x) for m in self.m]).mean(0)


def export(a) -> None:
    import onnxruntime as ort
    from half import half_weights

    for files, kind, shape, name in ((a.long, LongNet, (24, 1000), "child_svt_long_d441"), (a.beat, beats.Net, (beats.CHANNELS, 230), "child_svt_beat_d441")):
        nets = []
        for f in files:
            n = kind()
            n.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
            nets.append(n.eval())
        e, out = Mean(nets).eval(), a.out / f"{name}.onnx"
        torch.onnx.export(e, torch.randn(2, *shape), str(out), input_names=["x"], output_names=["z"], opset_version=17,
                          dynamic_axes={"x": {0: "n"}, "z": {0: "n"}}, dynamo=False)
        half_weights(out)
        x = torch.randn(4, *shape)
        got = ort.InferenceSession(str(out)).run(None, {"x": x.numpy()})[0]
        print(out.name, "bytes", out.stat().st_size, "largest difference", np.abs(got - e(x).detach().numpy()).max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("long", "adult", "beat", "export"))
    ap.add_argument("--data", type=Path)
    ap.add_argument("--adults", type=Path)
    ap.add_argument("--start", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--long", type=Path, nargs="*", default=[])
    ap.add_argument("--beat", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    {"long": long, "adult": adult, "beat": beat, "export": export}[a.what](a)


if __name__ == "__main__":
    main()
