from pathlib import Path
from typing import Iterable, List

import numpy as np
import torch


def as_projection_bchw(tensor: torch.Tensor) -> torch.Tensor:
    if not torch.is_floating_point(tensor):
        tensor = tensor.float()
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.ndim == 3:
        if tensor.shape[0] != 1:
            raise ValueError(
                "A 3-D input is interpreted as [1, H, W]. "
                "Use an explicit [B, 1, H, W] tensor for batched input."
            )
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim != 4:
        raise ValueError("Expected [H, W], [1, H, W], or [B, 1, H, W] input.")
    if tensor.shape[1] != 1:
        raise ValueError("FrequencyCT currently supports one projection channel.")
    return tensor


def discover_npy(path: Path, recursive: bool = True) -> List[Path]:
    if path.is_file():
        if path.suffix.lower() != ".npy":
            raise ValueError("Input file must use the .npy format.")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(str(path))
    iterator: Iterable[Path]
    iterator = path.rglob("*.npy") if recursive else path.glob("*.npy")
    files = sorted(item for item in iterator if item.is_file())
    if not files:
        raise FileNotFoundError("No .npy files found under {}.".format(path))
    return files


def load_projection(path: Path) -> torch.Tensor:
    array = np.load(str(path), allow_pickle=False).astype(np.float32, copy=False)
    return as_projection_bchw(torch.from_numpy(array))


def save_array(path: Path, tensor: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = tensor.detach().cpu().numpy()
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    np.save(str(path), array.astype(np.float32, copy=False))
