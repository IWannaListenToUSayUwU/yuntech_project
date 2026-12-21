"""Optional second bib reader: a race-specific digit model (Loc + Rec) trained on this race's bibs.

Ported from the R24/R25 reader (bibreader.py): the same networks, crop geometry and per-person merge.
It logs, for every tracked person, 5x10 digit log-probabilities merged over up to 30 upper-body crops.
The decision whether to use it is made later (reader_fusion.py), so a run never depends on it.

Enable with MARATHON_READER=<folder with reader.json and *.pt>. Weights are not in git.
"""
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

LH, LW = 192, 144            # Loc input (height, width)
RH, RW = 48, 176             # Rec input
SCALES = (1.0, 1.2)
MEAN, STD = (.406, .456, .485), (.225, .224, .229)   # BGR
MIN_HEIGHT = 85              # person box height before crops are kept
KEEP_CAP = 64                # crops kept per person; halves evenly when full
READ_MAX = 30                # crops read per person
GONE_SECONDS = 2.0           # read a person once unseen this long


def _nets():
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision

    class Loc(nn.Module):
        def __init__(s):
            super().__init__(); b = torchvision.models.resnet34(weights=None)
            s.a = nn.Sequential(b.conv1, b.bn1, b.relu, b.maxpool, b.layer1, b.layer2); s.b = b.layer3
            s.c = nn.Conv2d(128, 128, 1); s.d = nn.Conv2d(256, 128, 1)
            s.o = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.Conv2d(128, 5, 1))

        def forward(s, x):
            a = s.a(x)
            return s.o(s.c(a) + F.interpolate(s.d(s.b(a)), size=a.shape[-2:], mode='bilinear', align_corners=False)).float()

    class Rec(nn.Module):
        def __init__(s):
            super().__init__(); b = torchvision.models.resnet34(weights=None); d = 256
            b.layer3[0].conv1.stride = (2, 1); b.layer3[0].downsample[0].stride = (2, 1)
            s.f = nn.Sequential(b.conv1, b.bn1, b.relu, b.layer1, b.layer2, b.layer3)
            import torch
            s.pos = nn.Parameter(torch.zeros(1, d, RH // 8, RW // 4)); s.q = nn.Parameter(torch.zeros(6, d))
            s.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, 8, 512, .1, batch_first=True, norm_first=True), 2)
            s.n = nn.LayerNorm(d); s.out = nn.Linear(d, 10); s.w = nn.Linear(d, 1)

        def forward(s, x):
            f = (s.f(x) + s.pos).flatten(2).transpose(1, 2); h = s.n(s.dec(s.q[None].expand(len(x), -1, -1), f))
            return s.out(h[:, :5]).float(), s.w(h[:, 5]).float().squeeze(-1)

    return Loc, Rec


def strip(im, b, k):
    cx, cy, hw, hh = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) / 2 * k, (b[3] - b[1]) / 2 * k
    b = (cx - hw, cy - hh, cx + hw, cy + hh)
    h, w = im.shape[:2]; cx, cy = (b[0] + b[2]) / 2 * w, (b[1] + b[3]) / 2 * h
    bw = max((b[2] - b[0]) * w, 10) * 1.5; bh = max((b[3] - b[1]) * h, 5) * 2.2
    A = np.array([[RW / bw, 0, RW / 2 - cx * RW / bw], [0, RH / bh, RH / 2 - cy * RH / bh]], dtype=np.float64)
    return cv2.warpAffine(im, A, (RW, RH), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


class Reader:
    def __init__(self, folder, clip=None):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Bib reader requires CUDA")
        self.torch = torch
        self.dir = Path(folder)
        meta = json.loads((self.dir / "reader.json").read_text(encoding="utf-8"))
        fold = meta.get("held_out", {}).get(clip)
        self.folds = list(meta["folds"]) if fold is None else [fold]   # never read a clip with a model trained on it
        Loc, Rec = _nets()
        self.mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1) * 255
        self.std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1) * 255

        def load(cls, name):
            path = self.dir / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != meta["files"][name]:
                raise RuntimeError(f"Bib reader weights do not match reader.json: {name}")
            net = cls(); net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            return net.cuda().eval()

        self.nets = [(load(Loc, f"loc_{k}.pt"), [load(Rec, f"rec{r}_{k}.pt") for r in meta["rounds"]]) for k in self.folds]
        self.name = meta.get("name", self.dir.name)

    def _tensor(self, ims):
        return (self.torch.from_numpy(np.stack(ims)).cuda().permute(0, 3, 1, 2).float() - self.mean) / self.std

    def _locate(self, net, x):
        gw, gh = LW // 8, LH // 8
        with self.torch.autocast("cuda"):
            z = net(x)
        ix = z[:, 0].flatten(1).softmax(1).max(1)[1]; b = z[:, 1:].flatten(2)[self.torch.arange(len(x)), :, ix]
        cx = ((ix % gw) + b[:, 0]) / gw; cy = ((ix // gw) + b[:, 1]) / gh; w = b[:, 2].exp(); h = b[:, 3].exp()
        return self.torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1).cpu().numpy()

    def read(self, crops):
        """Upper-body BGR crops -> one (n x 5 x 10 log-probs, n weights) per Rec network."""
        import torch.nn.functional as F
        with self.torch.no_grad():
            small = self._tensor([cv2.resize(c, (LW, LH), interpolation=cv2.INTER_LINEAR) for c in crops]); out = []
            for loc, recs in self.nets:
                box = self._locate(loc, small)
                X = [self._tensor([strip(c, b, k) for c, b in zip(crops, box)]) for k in SCALES]
                for rec in recs:
                    with self.torch.autocast("cuda"):
                        Z = [rec(x) for x in X]
                    lg = self.torch.stack([z[0] for z in Z]).mean(0); w = self.torch.stack([z[1] for z in Z]).mean(0)
                    out.append((F.log_softmax(lg, -1).cpu().numpy(), F.softplus(w).cpu().numpy()))
        return out


class ReaderLog:
    """Keeps upper-body crops per person, reads people who left, and writes merged digit probabilities."""

    def __init__(self, folder, clip, fps):
        self.reader = Reader(folder, clip)
        self.gone = GONE_SECONDS * fps
        self.keep = {}      # pid -> dict(items, step, n)
        self.sums = {}      # pid -> dict(S=[5x10 per Rec], W=[per Rec], n, t0, t1)
        self.seconds = 0.0

    def add(self, pid, t, frame, box):
        x1, y1, x2, y2 = box; h = y2 - y1; w = x2 - x1
        if h < MIN_HEIGHT:
            return
        up = frame[max(0, y1):min(frame.shape[0], int(y1 + .8 * h)), max(0, int(x1 - .1 * w)):min(frame.shape[1], int(x2 + .1 * w))]
        if not up.size:
            return
        k = self.keep.setdefault(pid, dict(items=[], step=1, n=0))
        if k["n"] % k["step"] == 0:
            k["items"].append((t, up.copy()))
            if len(k["items"]) > KEEP_CAP:
                k["items"] = k["items"][::2]; k["step"] *= 2
        k["n"] += 1

    def _read(self, pid):
        import time
        items = self.keep.pop(pid)["items"]
        if not items:
            return
        pick = [items[int(i)] for i in np.linspace(0, len(items) - 1, min(READ_MAX, len(items)))]
        started = time.time()
        out = self.reader.read([c for _, c in pick])
        self.seconds += time.time() - started
        s = self.sums.setdefault(pid, dict(S=[np.zeros((5, 10)) for _ in out], W=[0.0] * len(out), n=0, t0=pick[0][0], t1=pick[-1][0]))
        for i, (lp, w) in enumerate(out):
            s["S"][i] += (lp.astype(np.float64) * w[:, None, None]).sum(0); s["W"][i] += float(w.sum())
        s["n"] += len(pick); s["t0"] = min(s["t0"], pick[0][0]); s["t1"] = max(s["t1"], pick[-1][0])

    def flush(self, frame_idx, last_frame):
        for pid in [p for p in self.keep if frame_idx - last_frame(p) > self.gone]:
            self._read(pid)

    def finish(self, aliases, path):
        for pid in list(self.keep):
            self._read(pid)
        merged = {}
        for pid, s in self.sums.items():
            target = pid
            while target in aliases:
                target = aliases[target]
            m = merged.setdefault(target, dict(S=[np.zeros((5, 10)) for _ in s["S"]], W=[0.0] * len(s["W"]), n=0, t0=s["t0"], t1=s["t1"]))
            for i in range(len(s["S"])):
                m["S"][i] += s["S"][i]; m["W"][i] += s["W"][i]
            m["n"] += s["n"]; m["t0"] = min(m["t0"], s["t0"]); m["t1"] = max(m["t1"], s["t1"])
        with open(path, "w", encoding="utf-8") as f:
            for pid, m in merged.items():
                norm = []
                for S in m["S"]:
                    z = S - S.max(-1, keepdims=True)
                    norm.append(z - np.log(np.exp(z).sum(-1, keepdims=True)))
                f.write(json.dumps(dict(track_id=f"P{pid}", n=m["n"], w=round(float(np.mean(m["W"])), 3),
                                        t0=round(m["t0"], 3), t1=round(m["t1"], 3),
                                        lp=np.round(np.mean(norm, 0), 4).tolist(), reader=self.reader.name,
                                        folds=self.reader.folds)) + "\n")
        return dict(reader_people=len(merged), reader_seconds=round(self.seconds, 1))
