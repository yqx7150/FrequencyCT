from pathlib import Path
from typing import Dict, List, Mapping

import numpy as np
import torch
import torch.nn.functional as F


def load_mu_image(path: Path) -> torch.Tensor:
    array = np.load(str(path), allow_pickle=False).astype(np.float32, copy=False)
    array = np.squeeze(array)
    if array.ndim != 2:
        raise ValueError("{} has shape {}; expected one 2-D image.".format(path, array.shape))
    return torch.from_numpy(array)


def _ssim_uniform_window(
    reference: np.ndarray,
    estimate: np.ndarray,
    window_size: int = 11,
) -> float:
    if reference.shape != estimate.shape:
        raise ValueError("SSIM inputs must have the same shape.")
    if reference.ndim != 2:
        raise ValueError("SSIM expects two 2-D arrays.")
    if min(reference.shape) < window_size:
        raise ValueError(
            "Image dimensions must be at least the SSIM window size {}.".format(
                window_size
            )
        )
    x = torch.from_numpy(np.ascontiguousarray(reference)).to(torch.float64)
    y = torch.from_numpy(np.ascontiguousarray(estimate)).to(torch.float64)
    x = x.unsqueeze(0).unsqueeze(0)
    y = y.unsqueeze(0).unsqueeze(0)
    kernel = torch.full(
        (1, 1, window_size, window_size),
        1.0 / float(window_size * window_size),
        dtype=torch.float64,
    )
    mean_x = F.conv2d(x, kernel)
    mean_y = F.conv2d(y, kernel)
    mean_x2 = mean_x.square()
    mean_y2 = mean_y.square()
    mean_xy = mean_x * mean_y
    sample_count = window_size * window_size
    covariance_normalization = sample_count / float(sample_count - 1)
    variance_x = covariance_normalization * (
        F.conv2d(x.square(), kernel) - mean_x2
    )
    variance_y = covariance_normalization * (
        F.conv2d(y.square(), kernel) - mean_y2
    )
    covariance_xy = covariance_normalization * (
        F.conv2d(x * y, kernel) - mean_xy
    )
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = (
        (2.0 * mean_xy + c1) * (2.0 * covariance_xy + c2)
    ) / (
        (mean_x2 + mean_y2 + c1)
        * (variance_x + variance_y + c2)
    )
    return float(ssim_map.mean())


def compute_image_metrics(
    reference: np.ndarray,
    estimate: np.ndarray,
    rmse_scale: float = 2000.0,
) -> Dict[str, float]:
    if not np.all(np.isfinite(reference)):
        raise ValueError("Reference image contains non-finite values.")
    if not np.all(np.isfinite(estimate)):
        raise ValueError("Estimated image contains non-finite values.")
    estimate = np.clip(estimate, 0.0, 1.0)
    reference = np.clip(reference, 0.0, 1.0)
    mse = float(np.mean((reference - estimate) ** 2))
    psnr = float("inf") if mse == 0.0 else float(-10.0 * np.log10(mse))
    return {
        "psnr": psnr,
        "ssim": _ssim_uniform_window(reference, estimate, window_size=11),
        "rmse": float(np.sqrt(mse) * rmse_scale),
    }


def build_metric_record(
    ld_image: np.ndarray,
    fd_image: np.ndarray,
    denoised_image: np.ndarray,
    rmse_scale: float = 2000.0,
) -> Dict[str, Dict[str, float]]:
    return {
        "low_dose": compute_image_metrics(fd_image, ld_image, rmse_scale=rmse_scale),
        "frequencyct": compute_image_metrics(fd_image, denoised_image, rmse_scale=rmse_scale),
    }


def aggregate_metrics(
    records: List[Mapping[str, Mapping[str, float]]]
) -> Dict[str, Dict[str, float]]:
    if not records:
        return {}
    result: Dict[str, Dict[str, float]] = {}
    modes = records[0].keys()
    for mode in modes:
        keys = set()
        for record in records:
            keys.update(record[mode].keys())
        result[mode] = {}
        for key in sorted(keys):
            values = np.asarray(
                [record[mode][key] for record in records if key in record[mode]],
                dtype=np.float64,
            )
            result[mode][key] = float(values.mean())
            result[mode][key + "_std"] = float(values.std(ddof=0))
    return result


def display_window(
    image: np.ndarray,
    minimum: float = -1024.0,
    maximum: float = 3072.0,
    window_minimum: float = -100.0,
    window_maximum: float = 200.0,
) -> np.ndarray:
    hu = image * (maximum - minimum) + minimum
    hu = np.clip(hu, window_minimum, window_maximum)
    return (hu - window_minimum) / (window_maximum - window_minimum)


def save_comparison_figure(
    path: Path,
    ld_image: np.ndarray,
    fd_image: np.ndarray,
    denoised_image: np.ndarray,
    metric: Mapping[str, Mapping[str, float]],
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError(
            "Saving comparison figures requires matplotlib. Install the declared "
            "dependencies or pass --no-figure."
        ) from error
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(21, 7))
    panels = (
        ("LDCT", ld_image),
        ("NDCT", fd_image),
        ("FrequencyCT", denoised_image),
    )
    for axis, (title, image) in zip(axes, panels):
        axis.imshow(display_window(image), cmap="gray")
        axis.set_title(title, fontsize=28)
        axis.set_xticks([])
        axis.set_yticks([])
    axes[0].text(
        0.5,
        -0.10,
        "PSNR={:.2f}, SSIM={:.4f}".format(
            metric["low_dose"]["psnr"], metric["low_dose"]["ssim"]
        ),
        ha="center",
        transform=axes[0].transAxes,
        fontsize=18,
    )
    axes[2].text(
        0.5,
        -0.10,
        "PSNR={:.2f}, SSIM={:.4f}".format(
            metric["frequencyct"]["psnr"], metric["frequencyct"]["ssim"]
        ),
        ha="center",
        transform=axes[2].transAxes,
        fontsize=18,
    )
    figure.tight_layout()
    figure.savefig(str(path), dpi=200, bbox_inches="tight")
    plt.close(figure)
