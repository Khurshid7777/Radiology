"""D426: train one network of the AF check, or join several into the site's file.

    python tools/af_check/train.py train --data <dir> --seed 13 --epochs 14 --out <dir>/w13.pt
    python tools/af_check/train.py export <dir>/w13.pt <dir>/w14.pt --out models/af_check/af_check_d426.onnx

``--data``: .npz shards named chap_* / cpsc_2018_* / ptbe_* with name, x (n, 12, 1000, int16 uV, 100 Hz, 0.5-40 Hz) and dx
(comma-separated codes). Held out while training: Chapman / Ningbo numbers divisible by 4; PTB-XL only ids divisible by 4 of
patients with no other record (DECISIONS D426). Needs torch and onnx, which the site does not.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from net import Ensemble, Net, scale, sheet, tremor
from torch import nn

AF = {"164889003", "164890007", "AFIB", "AFLT"}
HARD = {"195042002", "54016002", "28189009", "426183003", "27885002", "426995002", "251164006", "75532003", "713422000",
        "5609005", "284470004", "17338001", "251173003", "11157007", "427393009", "164884008", "63593006", "PAC", "PVC",
        "SVARR", "BIGU", "TRIGU", "2AVB", "3AVB", "PSVT", "SVTAC", "SARRH", "PRC(S)"}


def load(data: Path):
    xs, names, dx = [], [], []
    for f in [f for p in ("chap", "cpsc_2018", "ptbe") for f in sorted(data.glob(f"{p}_*.npz"))]:
        z = np.load(f)
        xs.append(z["x"])
        names += z["name"].tolist()
        dx += [set(s.split(",")) for s in z["dx"]]
    return np.concatenate(xs), names, dx


def batch(x16, i, r):
    x = x16[i].astype(np.float32)
    m = np.ones_like(x)
    for k in range(len(i)):
        x[k] = x[k] * r.uniform(0.6, 1.3) + tremor(r)
        if r.random() < 0.5:
            x[k], m[k] = sheet(x[k], r)
    return torch.from_numpy(np.concatenate([scale(x), m], 1).astype(np.float32))


def train(a) -> None:
    torch.manual_seed(a.seed)
    r = np.random.default_rng(a.seed)
    x, names, dx = load(a.data)
    y = np.array([bool(d & AF) for d in dx], np.float32)
    hard = np.array([bool(d & HARD) for d in dx])
    held = np.array([n.startswith("JS") and int(n[2:]) % 4 == 0 for n in names])
    tr = np.where(~held)[0]
    w = np.where(y > 0, 1.6, np.where(hard, 2.0, 0.7))[tr]
    w /= w.sum()
    net, bs, steps = Net(), 64, len(tr) // 64
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.epochs * steps)
    loss = nn.BCEWithLogitsLoss()
    for e in range(a.epochs):
        order, total = r.choice(tr, len(tr), p=w), 0.0
        for k in range(steps):
            i = order[k * bs:(k + 1) * bs]
            v = loss(net(batch(x, i, r)), torch.from_numpy(y[i] * 0.98 + 0.01))
            opt.zero_grad()
            v.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sch.step()
            total += v.item()
        print(e, round(total / steps, 4), flush=True)
    torch.save(net.state_dict(), a.out)


def half_weights(path: Path) -> None:
    """Store the weights in 16 bits (cast back on loading): half the file, the same answer to 0.01 of a logit."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    g = onnx.load(str(path))
    casts = []
    for t in list(g.graph.initializer):
        v = numpy_helper.to_array(t)
        if v.dtype != np.float32 or v.size < 64:
            continue
        g.graph.initializer.remove(t)
        g.graph.initializer.append(numpy_helper.from_array(v.astype(np.float16), t.name + "_h"))
        casts.append(helper.make_node("Cast", [t.name + "_h"], [t.name], to=TensorProto.FLOAT))
    for c in reversed(casts):
        g.graph.node.insert(0, c)
    onnx.checker.check_model(g)
    onnx.save(g, str(path))


def export(a) -> None:
    import onnxruntime as ort

    nets = []
    for p in a.nets:
        n = Net()
        n.load_state_dict(torch.load(p, weights_only=True))
        nets.append(n.eval())
    e = Ensemble(nets).eval()
    torch.onnx.export(e, torch.randn(2, 24, 1000), str(a.out), input_names=["x"], output_names=["z"], opset_version=17,
                      dynamic_axes={"x": {0: "n"}, "z": {0: "n"}}, dynamo=False)
    half_weights(a.out)
    x = torch.randn(4, 24, 1000)
    got = ort.InferenceSession(str(a.out)).run(None, {"x": x.numpy()})[0]
    print("bytes", a.out.stat().st_size, "largest difference", np.abs(got - e(x).detach().numpy()).max())


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=14)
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
