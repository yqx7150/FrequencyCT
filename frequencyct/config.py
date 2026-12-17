from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class FrequencyCTConfig:
    num_samples: int = 4
    cutoff_range: Tuple[float, float] = (0.5, 0.6)
    noise_scale_range: Tuple[float, float] = (0.8, 1.0)
    mask_block_size: int = 16
    mask_drop_probability: float = 0.3
    updates: int = 1500
    learning_rate: float = 1.0e-3
    milestones: Tuple[int, int] = (500, 1000)
    lr_gamma: float = 0.5
    weight_decay: float = 1.0e-2
    channels: int = 64
    seed: int = 9527
    log_interval: int = 100

    def validate(self) -> None:
        r1, r2 = self.cutoff_range
        s1, s2 = self.noise_scale_range
        if self.num_samples < 1:
            raise ValueError("num_samples must be positive.")
        if not (0.0 <= r1 <= r2 <= 1.0):
            raise ValueError("cutoff_range must satisfy 0 <= r1 <= r2 <= 1.")
        if not (0.0 <= s1 <= s2):
            raise ValueError("noise_scale_range must be non-negative and ordered.")
        if self.mask_block_size < 1:
            raise ValueError("mask_block_size must be positive.")
        if not (0.0 <= self.mask_drop_probability <= 1.0):
            raise ValueError("mask_drop_probability must lie in [0, 1].")
        if self.updates < 1:
            raise ValueError("updates must be positive.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")
        if any(m < 1 for m in self.milestones):
            raise ValueError("milestones must contain positive integers.")
        if not (0.0 < self.lr_gamma <= 1.0):
            raise ValueError("lr_gamma must lie in (0, 1].")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative.")
        if self.channels < 1:
            raise ValueError("channels must be positive.")
        if self.log_interval < 1:
            raise ValueError("log_interval must be positive.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
