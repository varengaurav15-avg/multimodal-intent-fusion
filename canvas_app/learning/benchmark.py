"""Size and CPU speed of the four gesture models (PyTorch vs ONNX Runtime).

    python -m canvas_app.learning.benchmark

Latency is for ONE clip (one hand, one frame's decision), which is what runs live.
Untrained weights are used: speed does not depend on what the model has learned.
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from canvas_app.common.vocabulary import ALL_CLASSES
from canvas_app.learning.features import N_CHANNELS, N_JOINTS, T_FRAMES
from canvas_app.learning.models import MODELS, build_model, count_parameters
from canvas_app.learning.train import export_onnx


def time_it(fn, runs: int = 300) -> float:
    for _ in range(20):
        fn()
    t0 = time.perf_counter()
    for _ in range(runs):
        fn()
    return (time.perf_counter() - t0) / runs * 1000.0


def main() -> None:
    torch.set_num_threads(1)
    x = torch.randn(1, T_FRAMES, N_JOINTS, N_CHANNELS)
    xn = x.numpy()
    print(f"{'model':<12}{'params':>9}{'torch ms':>10}{'onnx ms':>10}")
    with tempfile.TemporaryDirectory() as d:
        for name in sorted(MODELS):
            model = build_model(name, len(ALL_CLASSES)).eval()
            with torch.no_grad():
                t_torch = time_it(lambda: model(x))
            path = Path(d) / f"{name}.onnx"
            export_onnx(model, path)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            with torch.no_grad():
                ref = model(x).numpy()
            out = sess.run(None, {"x": xn})[0]
            assert np.allclose(ref, out, atol=1e-4), f"{name}: ONNX output differs from PyTorch"
            t_onnx = time_it(lambda: sess.run(None, {"x": xn}))
            print(f"{name:<12}{count_parameters(model):>9}{t_torch:>10.2f}{t_onnx:>10.2f}")


if __name__ == "__main__":
    main()
