"""Average several trained gesture models into one ONNX model named "ensemble".

Why: with 3 recorded people, one recipe trained with two random seeds scored -0.43 and -0.82 on the
same strangers (16 Dec). Averaging the calibrated probabilities of models from different seeds (and
recipes) cancels much of that luck; it is the standard fix for high-variance small-data models.
Each member is tiny (cnn: ~0.2 ms on the CPU), so 5 members still cost about 1 ms per window.

Output: <out>/ensemble.onnx + ensemble.json, the same interface as one model (inputs x (B,32,21,5);
outputs logits = log of the mean member probability, so temperature 1.0; embedding = the members'
L2-normalised embeddings side by side, normalised again, for personal prototypes). The runtime
prefers a model named "ensemble" (server/runtime.py); `models/gesture/active.json` can name it too.

    python -m canvas_app.learning.ensemble models/candidates/a_s0 models/candidates/a_s1 ... \
        --out models/candidates/a_ens [--tau 0.98]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from canvas_app.common.vocabulary import ALL_CLASSES
from canvas_app.learning.features import N_CHANNELS, N_JOINTS, T_FRAMES
from canvas_app.learning.models import GestureModel, build_model

NAME = "ensemble"


class Ensemble(nn.Module):
    def __init__(self, members: Sequence[GestureModel], temperatures: Sequence[float]) -> None:
        super().__init__()
        self.members = nn.ModuleList(members)
        self.register_buffer("temps", torch.tensor(list(temperatures), dtype=torch.float32))

    def forward(self, x: torch.Tensor):
        probs, embs = [], []
        for i, m in enumerate(self.members):
            feats = m.backbone(x)
            probs.append(torch.softmax(m.head(feats) / self.temps[i], dim=1))
            embs.append(nn.functional.normalize(feats, dim=1))
        p = torch.stack(probs).mean(0)
        return torch.log(p.clamp_min(1e-9)), nn.functional.normalize(torch.cat(embs, dim=1), dim=1)


def load_member(folder: Path) -> tuple:
    """(model, meta) of the single model in a folder (active.json's, else the first <name>.json with a .pt)."""
    active = folder / "active.json"
    names = [json.loads(active.read_text(encoding="utf-8"))["name"]] if active.is_file() else \
        [p.stem for p in sorted(folder.glob("*.pt"))]
    name = next(n for n in names if (folder / f"{n}.pt").is_file() and n != NAME)
    meta = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    if meta["classes"] != ALL_CLASSES:
        raise ValueError(f"{folder}: classes differ from the frozen vocabulary")
    model = build_model(meta.get("model", name), len(ALL_CLASSES))
    model.load_state_dict(torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True))
    return model.eval(), meta


def build(folders: Sequence[Path], out: Path, tau: Optional[float] = None) -> dict:
    models, metas = zip(*(load_member(Path(f)) for f in folders))
    ens = Ensemble(models, [float(m["temperature"]) for m in metas]).eval()
    out.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, T_FRAMES, N_JOINTS, N_CHANNELS)
    torch.onnx.export(ens, (dummy,), str(out / f"{NAME}.onnx"), input_names=["x"],
                      output_names=["logits", "embedding"],
                      dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}},
                      opset_version=17, dynamo=False)
    tau = float(np.median([float(m["tau"]) for m in metas])) if tau is None else float(tau)
    meta = {"model": NAME, "classes": ALL_CLASSES, "temperature": 1.0, "tau": tau,
            "input_shape": [T_FRAMES, N_JOINTS, N_CHANNELS],
            "members": [{"folder": str(f), "model": m.get("model"), "temperature": m["temperature"],
                         "tau": m["tau"], "trained_users": m.get("trained_users")} for f, m in zip(folders, metas)],
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / f"{NAME}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  saved {out / (NAME + '.onnx')}: {len(models)} members, tau {tau:.3f}")
    return meta


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Average trained gesture models into one ONNX ensemble")
    p.add_argument("members", nargs="+", type=Path, help="folders of trained models (<name>.pt + .json)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tau", type=float, default=None, help="confidence threshold (default: median of members)")
    a = p.parse_args(argv)
    build(a.members, a.out, a.tau)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
