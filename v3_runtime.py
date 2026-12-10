"""Runtime setup shared by the command-line entry points."""

import contextlib
import fcntl
import pathlib
import random

import numpy as np
import torch


def configure_runtime(seed: int):
    """Preserve baseline seeds, cuDNN policy and FP32 optical precision."""
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


@contextlib.contextmanager
def run_lock(output: pathlib.Path):
    """Keep one process responsible for a run directory."""
    with (output / ".run.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Run is already active: {output}") from exc
        yield
