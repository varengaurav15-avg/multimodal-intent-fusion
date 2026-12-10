"""Personal gesture enrollment: the model adapts to a new user in about 30 seconds.

The user performs each gesture twice (guided by an animation). For every gesture we store
the average backbone embedding of their clips (a 'prototype'). At run time the model's
probabilities are blended with how similar the current movement is to the user's own
prototypes. No retraining, works instantly, and is per user (saved in their profile).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from canvas_app.common.vocabulary import NON_COMMAND


@dataclass
class Prototypes:
    classes: List[str]            # gesture classes that have prototypes
    vectors: np.ndarray           # (len(classes), D), unit length
    counts: List[int]
    blend: float = 0.5            # how much the user's own examples count
    sharpness: float = 12.0       # softmax temperature on cosine similarity

    def adjust(self, probs: np.ndarray, embedding: np.ndarray, all_classes: Sequence[str]) -> np.ndarray:
        """Blend model probabilities with prototype similarity, keeping 'none' untouched."""
        idx = [all_classes.index(c) for c in self.classes if c in all_classes]
        if not idx:
            return probs
        emb = embedding / (np.linalg.norm(embedding) + 1e-9)
        sims = self.vectors @ emb
        proto_p = np.exp(self.sharpness * (sims - sims.max()))
        proto_p /= proto_p.sum()
        out = probs.copy()
        mass = probs[idx].sum()                   # probability the model gives to enrolled gestures
        out[idx] = (1 - self.blend) * probs[idx] + self.blend * mass * proto_p
        return out / out.sum()

    def save(self, path: Path) -> None:
        np.savez(path, classes=np.array(self.classes), vectors=self.vectors, counts=np.array(self.counts),
                 blend=self.blend, sharpness=self.sharpness)

    @classmethod
    def load(cls, path: Path) -> "Prototypes":
        z = np.load(path, allow_pickle=False)
        return cls([str(c) for c in z["classes"]], z["vectors"], [int(c) for c in z["counts"]],
                   float(z["blend"]), float(z["sharpness"]))


def build_prototypes(embeddings: Dict[str, List[np.ndarray]]) -> Prototypes:
    classes, vecs, counts = [], [], []
    for label, embs in sorted(embeddings.items()):
        if label == NON_COMMAND or not embs:
            continue
        e = np.stack([x / (np.linalg.norm(x) + 1e-9) for x in embs])
        m = e.mean(0)
        classes.append(label)
        vecs.append(m / (np.linalg.norm(m) + 1e-9))
        counts.append(len(embs))
    return Prototypes(classes, np.stack(vecs) if vecs else np.zeros((0, 1)), counts)


def enroll_from_clips(recognizer, user: str, out_path: Path, clip_root: Path = None,
                      min_per_class: int = 2) -> Dict[str, object]:
    """Build and save a user's prototypes from their recorded clips (data/clips/<user>/...).

    `recognizer` is a live GestureRecognizer (its ONNX model gives the embeddings).
    """
    from canvas_app.common.vocabulary import ALL_CLASSES
    from canvas_app.learning.dataset import load_clips
    from canvas_app.recording.recorder import CLIP_DIR
    # whole takes + their live-length windows: the prototype should look like what the live
    # recogniser sees (a 1.0 s window), not only the 1.2-2.0 s recording
    clips, _ = load_clips(Path(clip_root or CLIP_DIR) / user, crops=True)
    embs: Dict[str, List[np.ndarray]] = {}
    takes: Dict[str, int] = {}
    for c in clips:
        _, emb = recognizer._run(c.features)            # noqa: SLF001 - same model as at run time
        if emb is not None:
            embs.setdefault(ALL_CLASSES[c.label], []).append(np.asarray(emb, np.float32))
            if not c.crop:
                takes[ALL_CLASSES[c.label]] = takes.get(ALL_CLASSES[c.label], 0) + 1
    embs = {k: v for k, v in embs.items() if takes.get(k, 0) >= min_per_class}
    if not any(k != NON_COMMAND for k in embs):
        raise ValueError(f"Record at least {min_per_class} takes of each gesture first.")
    protos = build_prototypes(embs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    protos.save(out_path)
    return {"classes": protos.classes, "counts": protos.counts, "path": str(out_path)}
