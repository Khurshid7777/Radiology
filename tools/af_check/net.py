"""D426: the AF / flutter network and what a printed page hides from it (training only; the site runs the ONNX file)."""
import numpy as np
import torch
from torch import nn

COLUMNS = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11))      # leads of a 3x4 page, 2.5 s each


class Block(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.a = nn.Conv1d(i, o, 9, stride, 4, bias=False)
        self.n = nn.BatchNorm1d(o)
        self.b = nn.Conv1d(o, o, 9, 1, 4, bias=False, groups=4)
        self.m = nn.BatchNorm1d(o)
        self.k = nn.Conv1d(i, o, 1, stride, bias=False) if i != o or stride > 1 else nn.Identity()
        self.r = nn.ReLU()

    def forward(self, x):
        return self.r(self.m(self.b(self.r(self.n(self.a(x))))) + self.k(x))


class Net(nn.Module):
    """12 leads + 12 masks x 1000 samples (100 Hz) -> logit; the GRU reads the order of the beats."""

    def __init__(self, w=40):
        super().__init__()
        self.c = nn.Sequential(nn.Conv1d(24, w, 11, 2, 5, bias=False), nn.BatchNorm1d(w), nn.ReLU(), Block(w, w, 2),
                               Block(w, w + 24, 2), Block(w + 24, w + 24, 1), Block(w + 24, 96, 2), nn.Dropout(0.2))
        self.g = nn.GRU(96, 48, batch_first=True, bidirectional=True)
        self.f = nn.Sequential(nn.Dropout(0.3), nn.Linear(192, 1))

    def forward(self, x):
        h, _ = self.g(self.c(x).transpose(1, 2))
        return self.f(torch.cat([h.mean(1), h.amax(1)], 1))[:, 0]


class Ensemble(nn.Module):
    """Mean logit of several networks."""

    def __init__(self, nets):
        super().__init__()
        self.m = nn.ModuleList(nets)

    def forward(self, x):
        return torch.stack([m(x) for m in self.m]).mean(0)


def scale(x):
    return np.clip(x / 250.0, -8, 8)


def sheet(x, r):
    """One record as a page shows it: 3x4 + II, 6x2, 3x4 + V1 or lead II alone; gain, noise, drift, lost detail."""
    m = np.zeros_like(x)
    k = r.choice(4, p=[0.5, 0.25, 0.1, 0.15])
    if k in (0, 2):
        for c, leads in enumerate(COLUMNS):
            m[list(leads), c * 250:(c + 1) * 250] = 1
        m[1 if k == 0 else 6] = 1
    elif k == 1:
        m[:6, :500] = 1
        m[6:, 500:] = 1
        if r.random() < 0.5:
            m[1] = 1
    else:
        m[1] = 1
    t = np.arange(1000) / 100
    x = (x * r.uniform(0.8, 1.25) + r.normal(0, r.uniform(2, 18), x.shape)
         + r.uniform(0, 40) * np.sin(2 * np.pi * r.uniform(0.1, 0.5) * t + r.uniform(0, 6)))
    if r.random() < 0.5:
        q = r.integers(2, 4)
        x = np.stack([np.convolve(v, np.ones(q) / q, "same") for v in x])
    return x * m, m


def tremor(r):
    """Muscle noise 8-40 Hz, steady or in bursts, on a third of the records."""
    if r.random() > 0.35:
        return 0
    f = np.fft.rfft(r.normal(size=(12, 1000)))
    h = np.fft.rfftfreq(1000, 0.01)
    f[:, (h < 8) | (h > r.uniform(18, 40))] = 0
    z = np.fft.irfft(f, 1000)
    z /= z.std(1, keepdims=True) + 1e-6
    env = 1 if r.random() < 0.5 else np.clip(np.convolve(r.normal(size=1000), np.ones(150) / 12, "same"), 0, 2)
    return z * env * r.uniform(4, 45) * r.uniform(0.3, 1.2, (12, 1))
