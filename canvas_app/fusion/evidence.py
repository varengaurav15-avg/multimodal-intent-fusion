"""Turn raw inputs into ModalityEvidence for the scoring engine.

gesture : command from the recognised gesture (if any) + target from where the hand
          pointed at the reference moment (the time "this"/"that" was said, or now).
gaze    : target only, from the calibrated head-direction point and its uncertainty.
voice   : command and target from speech understanding (LLM or grammar fallback).
"""
from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence, Tuple

from canvas_app.fusion.types import ModalityEvidence, Target


def point_to_target_probs(point: Optional[Tuple[float, float]], sigma: float,
                          targets: Sequence[Target], max_dist_sigmas: float = 4.0
                          ) -> Optional[Dict[str, float]]:
    """P(target) from a screen point: Gaussian over distance, widened by each target's size.

    Returns None (no opinion) when there is no point or it is far from every target.
    """
    if point is None or not targets:
        return None
    px, py = point
    logits: Dict[str, float] = {}
    nearest = math.inf
    for t in targets:
        if not t.selectable:
            continue
        s2 = sigma * sigma + (0.5 * t.r) ** 2
        d2 = (t.x - px) ** 2 + (t.y - py) ** 2
        nearest = min(nearest, math.sqrt(d2 / s2))
        logits[t.id] = -0.5 * d2 / s2
    if not logits or nearest > max_dist_sigmas:
        return None
    m = max(logits.values())
    w = {k: math.exp(v - m) for k, v in logits.items()}
    total = sum(w.values())
    return {k: v / total for k, v in w.items()}


def gesture_evidence(gesture_label: Optional[str], gesture_conf: float,
                     gesture_to_command: Mapping[str, str], pointer: Optional[Tuple[float, float]],
                     pointer_sigma: float, tracking_quality: float, targets: Sequence[Target]
                     ) -> ModalityEvidence:
    cmd_probs = None
    command = gesture_to_command.get(gesture_label or "")
    if command:
        cmd_probs = {command: 1.0}
    tgt_probs = point_to_target_probs(pointer, pointer_sigma, targets)
    present = pointer is not None or command is not None
    # How sure the recogniser was lowers or raises how much the gesture counts (its weight).
    quality = tracking_quality * ((0.5 + 0.5 * gesture_conf) if command else 1.0) if present else 0.0
    return ModalityEvidence("gesture", cmd_probs, tgt_probs, quality, present,
                            {"gesture": gesture_label, "conf": round(gesture_conf, 3), "pointer": pointer})


def gaze_evidence(gaze_point: Optional[Tuple[float, float]], sigma: Tuple[float, float],
                  targets: Sequence[Target], face_quality: float = 1.0) -> ModalityEvidence:
    s = max(0.5 * (sigma[0] + sigma[1]), 1e-3)
    tgt = point_to_target_probs(gaze_point, s, targets)
    present = gaze_point is not None
    # Wider sigma = less precise user = weaker evidence.
    quality = face_quality * (1.0 / (1.0 + 4.0 * s)) if present else 0.0
    return ModalityEvidence("gaze", None, tgt, quality, present, {"point": gaze_point, "sigma": round(s, 3)})


def voice_evidence(command_probs: Optional[Dict[str, float]], target_probs: Optional[Dict[str, float]],
                   quality: float, detail: Optional[Dict[str, object]] = None) -> ModalityEvidence:
    present = command_probs is not None or target_probs is not None
    return ModalityEvidence("voice", command_probs, target_probs, quality if present else 0.0,
                            present, detail or {})


def speech_quality(snr_db: Optional[float], asr_confidence: float, understanding_confidence: float
                   ) -> float:
    """0..1 trust in speech right now. Low SNR (noisy room), unsure ASR or unsure LLM lower it."""
    snr_term = 1.0 if snr_db is None else 1.0 / (1.0 + math.exp(-(snr_db - 10.0) / 3.0))
    return max(0.0, min(1.0, snr_term * (0.3 + 0.7 * asr_confidence) * (0.3 + 0.7 * understanding_confidence)))
