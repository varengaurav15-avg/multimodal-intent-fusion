"""Process helpers for the command-line training scripts."""
from __future__ import annotations

import os
import sys


def exit_after_gpu_run(code: int = 0) -> None:
    """End a finished GPU training run without Python's normal shutdown.

    On the demo laptop (Windows, torch + CUDA) long training runs sometimes died at interpreter
    shutdown with 0xC0000409 AFTER all outputs were written; short runs never did, so it could not be
    pinned down. The .bat files read the exit code, so a successful run must exit with 0. Only call
    this from `if __name__ == "__main__":` after main() returned; errors still raise before it.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
