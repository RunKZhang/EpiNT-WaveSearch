"""Load the verified EpiNT checkpoint and encode single-channel windows."""

import hashlib
import os
import sysconfig
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .config import WINDOW_SAMPLES
from .model import Encoder

SHA = "fa13a8e0ab3745dee55b4d2ce76e5c5763e9e80329bfded1bc68409a8d12adaa"
DEFAULT = Path(__file__).resolve().parents[1] / "weight" / "model.safetensors"
if not DEFAULT.is_file():
    DEFAULT = Path(sysconfig.get_path("data")) / "share/epintwavesearch/weight/model.safetensors"


def weights():
    path = Path(os.environ.get("EPINT_WEIGHTS", DEFAULT))
    if not path.is_file():
        raise ValueError("Check weight/model.safetensors or set EPINT_WEIGHTS.")
    return path, path.stat().st_ctime_ns


@lru_cache(maxsize=1)
def encoder(path, revision):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Weight verification failed. Use the EpiNTWaveSearch weights listed in README.md.")
    model = Encoder()
    state = {
        k: v
        for k, v in load_file(path).items()
        if not k.startswith(("quantizer_list.", "final_proj_list."))
    }
    model.load_state_dict(state, strict=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return (
        model.requires_grad_(False)
        .eval()
        .to("cuda" if torch.cuda.is_available() else "cpu")
    )


@torch.inference_mode()
def encode(model, windows):
    values = np.asarray(windows, dtype="float32")
    if values.ndim != 2 or values.shape[1] != WINDOW_SAMPLES:
        raise ValueError(f"The encoder requires exactly {WINDOW_SAMPLES} samples per window at the target sampling rate.")
    return (
        model(torch.from_numpy(values).to(next(model.parameters()).device))
        .cpu()
        .numpy()
    )
