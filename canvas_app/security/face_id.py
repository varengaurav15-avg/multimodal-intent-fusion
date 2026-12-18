"""Face ID-style recognition with liveness checks, on a plain webcam.

Pipeline: MediaPipe face landmarks -> 5 key points (eyes, nose tip, mouth corners) ->
align the face to the standard 112x112 ArcFace layout -> ArcFace (InsightFace w600k_r50,
ONNX) -> 512-number "face fingerprint" (unit length). Two faces match when their cosine
similarity is high.

Liveness (stops a printed photo): the user must blink and turn their head on request while
the same face keeps matching. Honest limit: a webcam has no depth sensor like real Face ID,
so a video replayed on a phone could still pass. Present it as "Face ID-style".

The ArcFace model is licensed for non-commercial research use (InsightFace).
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
# MediaPipe Face Landmarker indices: iris centres, nose tip, mouth corners.
IRIS_A, IRIS_B, NOSE_TIP, MOUTH_A, MOUTH_B = 468, 473, 1, 61, 291
EYE_FALLBACK = ((33, 133), (362, 263))

MATCH_THRESHOLD = 0.45      # cosine similarity needed to accept a match
MARGIN_OVER_OTHERS = 0.05   # best user must beat the next user by this much


def five_points(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """5 key points in pixels, ordered left-to-right as they appear in the image."""
    pts = landmarks[:, :2] * np.array([width, height], dtype=np.float32)
    if len(landmarks) > max(IRIS_A, IRIS_B):
        eyes = [pts[IRIS_A], pts[IRIS_B]]
    else:
        eyes = [pts[list(EYE_FALLBACK[0])].mean(0), pts[list(EYE_FALLBACK[1])].mean(0)]
    eyes.sort(key=lambda p: p[0])
    mouth = sorted([pts[MOUTH_A], pts[MOUTH_B]], key=lambda p: p[0])
    return np.array([eyes[0], eyes[1], pts[NOSE_TIP], mouth[0], mouth[1]], dtype=np.float32)


def align_face(frame_bgr: np.ndarray, pts5: np.ndarray, size: int = 112) -> Optional[np.ndarray]:
    m, _ = cv2.estimateAffinePartial2D(pts5, ARCFACE_DST * (size / 112.0), method=cv2.LMEDS)
    if m is None:
        return None
    return cv2.warpAffine(frame_bgr, m, (size, size), borderValue=0)


def face_quality(frame_bgr: np.ndarray, pts5: np.ndarray, crop: Optional[np.ndarray]) -> Tuple[float, str]:
    """0..1 quality and a reason. Rejects tiny, blurry or very dark faces."""
    eye_dist = float(np.linalg.norm(pts5[1] - pts5[0]))
    if eye_dist < 28:
        return 0.0, "move closer"
    if crop is None:
        return 0.0, "face not aligned"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    bright = float(gray.mean())
    if bright < 45:
        return 0.2, "more light please"
    if bright > 225:
        return 0.3, "too bright"
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if sharp < 25:
        return 0.3, "hold still"
    return min(1.0, 0.5 + eye_dist / 160.0), "ok"


class ArcFace:
    def __init__(self, model_path: Optional[Path] = None) -> None:
        import onnxruntime as ort
        path = Path(model_path or PROJECT_ROOT / "models" / "face" / "w600k_r50.onnx")
        if not path.is_file():
            raise FileNotFoundError(f"Face recognition model not found: {path} (run tools/download_all.bat)")
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, crop_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        x = ((rgb - 127.5) / 127.5).transpose(2, 0, 1)[None]
        v = self.session.run(None, {self.input_name: x})[0][0].astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-9)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9))


@dataclass
class MatchResult:
    user: Optional[str]
    score: float
    second: float
    scores: Dict[str, float] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.user is not None


def identify(embedding: np.ndarray, gallery: Dict[str, np.ndarray], threshold: float = MATCH_THRESHOLD,
             margin: float = MARGIN_OVER_OTHERS) -> MatchResult:
    """gallery: user -> (N, 512) enrolled embeddings. Score = mean of the 3 best matches."""
    scores: Dict[str, float] = {}
    for user, embs in gallery.items():
        if len(embs) == 0:
            continue
        sims = np.sort(embs @ embedding)[::-1]
        scores[user] = float(sims[: min(3, len(sims))].mean())
    if not scores:
        return MatchResult(None, 0.0, 0.0, scores)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_user, best = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    ok = best >= threshold and best - second >= margin
    return MatchResult(best_user if ok else None, best, second, scores)


# ------------------------------------------------------------------ slow adaptation (beard, haircut, glasses)
ADAPT_MIN_SCORE = 0.55        # clearly this person (the accept threshold is 0.45)
ADAPT_MIN_ANCHOR = 0.40       # still resembles the ORIGINAL enrolment: stops drifting to someone else
ADAPT_MIN_LEAD = 0.10         # nobody else enrolled is close
ADAPT_MIN_QUALITY = 0.6
ADAPT_MAX_REDUNDANT = 0.92    # skip a sample almost identical to one already kept
ADAPT_EVERY_S = 60.0
ADAPT_MAX_SAMPLES = 10


@dataclass
class FaceAdapter:
    """Keeps up to ADAPT_MAX_SAMPLES recent face samples per person, next to the enrolment.

    The enrolment samples (anchors) are never changed. A new sample is added only when the
    person is the verified, live user right now (liveness passed this session), the match is
    clearly theirs, nobody else is close, the face still resembles the original enrolment,
    the frame is good, and it adds something new. At most one per minute. So appearance can
    change gradually (beard growing, new haircut) without re-enrolling, but a different person
    can't be learned in: they would fail the anchor check and the liveness/verification gate.
    """
    last_add: Dict[str, float] = field(default_factory=dict)

    def consider(self, user: str, emb: np.ndarray, anchors: np.ndarray, adaptive: np.ndarray,
                 others: Dict[str, np.ndarray], quality: float, live: bool, t: float) -> bool:
        if not live or quality < ADAPT_MIN_QUALITY or t - self.last_add.get(user, -1e9) < ADAPT_EVERY_S:
            return False
        gallery = np.concatenate([anchors, adaptive]) if len(adaptive) else anchors
        res = identify(emb, {user: gallery, **{k: v for k, v in others.items() if k != user}})
        if res.user != user or res.score < ADAPT_MIN_SCORE or res.score - res.second < ADAPT_MIN_LEAD:
            return False
        anchor_score = float(np.sort(anchors @ emb)[::-1][:3].mean()) if len(anchors) else 0.0
        if anchor_score < ADAPT_MIN_ANCHOR:
            return False
        if len(adaptive) and float((adaptive @ emb).max()) > ADAPT_MAX_REDUNDANT:
            return False
        if float((anchors @ emb).max()) > ADAPT_MAX_REDUNDANT:
            return False                          # looks exactly like enrolment: nothing to learn
        self.last_add[user] = t
        return True


# ------------------------------------------------------------------ guided enrollment
POSE_BINS = {               # (yaw offset, pitch offset) in degrees from the first, front-facing pose
    "front": (0, 0), "left": (-15, 0), "right": (15, 0), "up": (0, -12), "down": (0, 12),
}


class EnrollmentSession:
    """Face ID-style setup: fill a ring by slowly moving the head; 4 good samples per pose."""

    def __init__(self, per_pose: int = 4, tolerance: float = 7.0) -> None:
        self.per_pose = per_pose
        self.tol = tolerance
        self.samples: Dict[str, List[np.ndarray]] = {k: [] for k in POSE_BINS}
        self.ref: Optional[Tuple[float, float]] = None
        self.last_add = 0.0
        self.hint = "Look straight at the camera"

    def add(self, embedding: np.ndarray, yaw: float, pitch: float, quality: float, reason: str,
            t: float) -> Optional[str]:
        if quality < 0.5:
            self.hint = reason
            return None
        if self.ref is None:
            self.ref = (yaw, pitch)
        dy, dp = yaw - self.ref[0], pitch - self.ref[1]
        for name, (oy, op) in POSE_BINS.items():
            # yaw sign depends on mirroring, so left/right bins accept either side
            yaw_ok = abs(abs(dy) - abs(oy)) <= self.tol if oy else abs(dy) <= self.tol
            pitch_ok = abs(dp - op) <= self.tol
            side_ok = name not in ("left", "right") or (np.sign(dy) == (-1 if name == "left" else 1))
            if yaw_ok and pitch_ok and side_ok and len(self.samples[name]) < self.per_pose and t - self.last_add > 0.15:
                self.samples[name].append(embedding)
                self.last_add = t
                self.hint = "Keep moving your head slowly in a circle" if not self.done else "Done"
                return name
        self.hint = "Keep moving your head slowly in a circle"
        return None

    @property
    def progress(self) -> Dict[str, float]:
        return {k: len(v) / self.per_pose for k, v in self.samples.items()}

    @property
    def done(self) -> bool:
        return all(len(v) >= self.per_pose for v in self.samples.values())

    def embeddings(self) -> np.ndarray:
        all_e = [e for v in self.samples.values() for e in v]
        return np.stack(all_e) if all_e else np.zeros((0, 512), np.float32)

    def self_consistency(self) -> float:
        e = self.embeddings()
        if len(e) < 2:
            return 0.0
        sims = e @ e.T
        return float((sims.sum() - len(e)) / (len(e) * (len(e) - 1)))


# ------------------------------------------------------------------ liveness
@dataclass
class LivenessChallenge:
    steps: List[str]
    started: float
    # per step (18 Dec live: 12 s for both steps together ran out twice: the blink took 9 s, then the
    # turn had to come back within 6 deg of where it started)
    timeout_s: float = 8.0
    index: int = 0
    passed: bool = False
    failed: bool = False
    _blink_state: str = "open"
    _yaw0: Optional[float] = None
    _turned: bool = False
    _step_started: Optional[float] = None

    TURN_DEG = 12.0          # turned far enough
    BACK_DEG = 9.0           # ... and back near the start

    @classmethod
    def random(cls, t: float) -> "LivenessChallenge":
        steps = ["blink", "turn"]
        random.shuffle(steps)
        return cls(steps, t)

    @property
    def prompt(self) -> str:
        if self.passed:
            return "Verified"
        if self.failed:
            return "Try again"
        return {"blink": "Blink slowly", "turn": "Turn your head to one side, then back"}[self.steps[self.index]]

    def update(self, t: float, blendshapes: Dict[str, float], yaw: Optional[float], same_face: bool) -> None:
        if self.passed or self.failed:
            return
        if self._step_started is None:
            self._step_started = self.started
        if t - self._step_started > self.timeout_s or not same_face:
            self.failed = True
            return
        step = self.steps[self.index]
        done = False
        if step == "blink":
            closed = min(blendshapes.get("eyeBlinkLeft", 0.0), blendshapes.get("eyeBlinkRight", 0.0)) > 0.45
            opened = max(blendshapes.get("eyeBlinkLeft", 0.0), blendshapes.get("eyeBlinkRight", 0.0)) < 0.3
            if self._blink_state == "open" and closed:
                self._blink_state = "closed"
            elif self._blink_state == "closed" and opened:
                done = True
        elif step == "turn" and yaw is not None:
            if self._yaw0 is None:
                self._yaw0 = yaw
            if abs(yaw - self._yaw0) > self.TURN_DEG:
                self._turned = True
            elif self._turned and abs(yaw - self._yaw0) < self.BACK_DEG:
                done = True
        if done:
            self.index += 1
            self._blink_state, self._yaw0, self._turned = "open", None, False
            self._step_started = t
            if self.index >= len(self.steps):
                self.passed = True


class FaceID:
    """Ties it together for the runtime: per-frame embedding (throttled), identify, enroll, verify."""

    def __init__(self, arcface: Optional[ArcFace] = None, every_s: float = 0.25) -> None:
        self.arc = arcface or ArcFace()
        self.every_s = every_s
        self._last = 0.0
        self.last_embedding: Optional[np.ndarray] = None
        self.last_quality: Tuple[float, str] = (0.0, "no face")
        self.last_crop: Optional[np.ndarray] = None

    def observe(self, frame_bgr: np.ndarray, landmarks: Optional[np.ndarray], t: float, force: bool = False
                ) -> Optional[np.ndarray]:
        if landmarks is None:
            self.last_embedding, self.last_quality = None, (0.0, "no face")
            return None
        if not force and t - self._last < self.every_s:
            return self.last_embedding
        self._last = t
        h, w = frame_bgr.shape[:2]
        pts = five_points(landmarks, w, h)
        crop = align_face(frame_bgr, pts)
        q = face_quality(frame_bgr, pts, crop)
        self.last_quality, self.last_crop = q, crop
        self.last_embedding = self.arc.embed(crop) if crop is not None and q[0] >= 0.3 else None
        return self.last_embedding
