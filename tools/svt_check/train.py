"""D431: train one network that tells a supraventricular tachycardia (atrial included) from everything else.

    python tools/svt_check/train.py --data <dir> --seed 31 --weight-at 6 --out <dir>/a31.pt
    python tools/af_check/train.py export <dir>/a31.pt ... --out models/svt_check/svt_check_d431.onnx

``--data``: .npz shards as in tools/af_check/train.py (chap_* / cpsc_2018_* / ptbe_* / extra_*). Never used: Chapman / Ningbo
numbers divisible by 4 (the acceptance) and atrial flutter (its border with atrial tachycardia is unsure in the labels). The
site's file joins seeds 31-34 with the atrial tachycardias weighted 6, 12, 6, 12. Needs torch, which the site does not.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "af_check"))
from net import Net, scale, sheet, tremor

AT = "713422000"
SVT = {AT, "426761007", "67198005", "233896004", "233897008", "426648003", "251166008", "PSVT", "SVTAC"}
FLUTTER, SINUS_TACHY, AF = {"164890007", "AFLT"}, {"427084000", "STACH"}, {"164889003", "AFIB"}
HARD = {"284470004", "63593006", "17338001", "427393009", "251173003", "11157007", "PAC", "PVC", "SVARR", "SARRH", "BIGU",
        "TRIGU", "270492004", "195042002", "54016002", "27885002", "1AVB", "2AVB", "3AVB"}
BATCH, EPOCHS, STEPS = 64, 10, 200


def load(data: Path):
    xs, names, dx = [], [], []
    for f in [f for p in ("chap", "cpsc_2018", "ptbe", "extra") for f in sorted(data.glob(f"{p}_*.npz"))]:
        z = np.load(f)
        xs.append(z["x"])
        names += z["name"].tolist()
        dx += [set(s.split(",")) for s in z["dx"]]
    return np.concatenate(xs), names, dx


def weight(d: set, w_at: float) -> float:
    if AT in d:
        return w_at
    if d & SVT:
        return 6.0
    if d & SINUS_TACHY:
        return 2.5
    return 1.5 if d & (AF | HARD) else 0.5


def batch(x16, i, r):
    x = x16[i].astype(np.float32)
    m = np.ones_like(x)
    for k in range(len(i)):
        x[k] = x[k] * r.uniform(0.6, 1.3) + tremor(r)
        if r.random() < 0.5:
            x[k], m[k] = sheet(x[k], r)
    return torch.from_numpy(np.concatenate([scale(x), m], 1).astype(np.float32))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weight-at", type=float, default=6.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    r = np.random.default_rng(a.seed)
    x, names, dx = load(a.data)
    y = np.array([bool(d & SVT) for d in dx], np.float32)
    held = np.array([n.startswith("JS") and int(n[2:]) % 4 == 0 for n in names])
    flutter = np.array([bool(d & FLUTTER) and not d & SVT for d in dx])
    tr = np.where(~held & ~flutter)[0]
    w = np.array([weight(dx[k], a.weight_at) for k in tr])
    w /= w.sum()
    net, loss = Net(), nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=EPOCHS * STEPS)
    for e in range(EPOCHS):
        order, total = r.choice(tr, STEPS * BATCH, p=w), 0.0
        net.train()
        for k in range(STEPS):
            i = order[k * BATCH:(k + 1) * BATCH]
            v = loss(net(batch(x, i, r)), torch.from_numpy(y[i] * 0.97 + 0.01))
            opt.zero_grad()
            v.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sch.step()
            total += v.item()
        print(e, round(total / STEPS, 4), flush=True)
    torch.save(net.state_dict(), a.out)


if __name__ == "__main__":
    main()
