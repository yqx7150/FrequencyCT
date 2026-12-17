from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch


@dataclass(frozen=True)
class FanBeamConfig:
    image_size: int = 512
    views: int = 1440
    detector_count: int = 720
    source_distance: float = 1361.2 - 615.18
    detector_distance: float = 615.18
    detector_spacing: float = 1.85
    include_endpoint: bool = True
    filter_name: str = "ramp"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_torch_radon_operator(config: FanBeamConfig) -> Any:
    try:
        from torch_radon import RadonFanbeam
    except ImportError as error:
        raise ImportError(
            "Reconstruction requires torch-radon. Install a build compatible "
            "with your PyTorch and CUDA versions."
        ) from error

    angles = np.linspace(
        0.0,
        2.0 * np.pi,
        config.views,
        endpoint=config.include_endpoint,
    ).astype(np.float32)
    return RadonFanbeam(
        config.image_size,
        angles,
        config.source_distance,
        config.detector_distance,
        det_count=config.detector_count,
        det_spacing=config.detector_spacing,
        clip_to_circle=False,
    )


def filtered_backprojection(
    projection: torch.Tensor,
    config: FanBeamConfig,
    operator: Optional[Any] = None,
) -> torch.Tensor:
    if projection.shape[-2:] != (config.views, config.detector_count):
        raise ValueError(
            "Projection shape {} does not match configured (views, detectors) {}."
            .format(
                tuple(projection.shape[-2:]),
                (config.views, config.detector_count),
            )
        )
    radon_operator = (
        operator if operator is not None else build_torch_radon_operator(config)
    )
    filtered = radon_operator.filter_sinogram(
        projection, filter_name=config.filter_name
    )
    return radon_operator.backprojection(filtered)


def mu_to_pixel(mu: torch.Tensor, water_mu: float = 0.0192) -> torch.Tensor:
    hu = (mu - water_mu) * 1000.0 / water_mu
    hu = torch.clamp(hu, -1024.0, 3072.0)
    return (hu + 1024.0) / 4096.0
