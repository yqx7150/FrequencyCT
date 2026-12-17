from typing import Tuple

import torch
import torch.nn.functional as F

from .io import as_projection_bchw


def conjugate_partner_fftshifted(x: torch.Tensor) -> torch.Tensor:
    if x.ndim < 2:
        raise ValueError("The input must have at least two spatial dimensions.")
    unshifted = torch.fft.ifftshift(x, dim=(-2, -1))
    partner = torch.roll(
        torch.flip(unshifted, dims=(-2, -1)),
        shifts=(1, 1),
        dims=(-2, -1),
    )
    return torch.fft.fftshift(partner, dim=(-2, -1))


def self_conjugate_mask_fftshifted(
    height: int,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    indices = torch.arange(height * width, device=device).reshape(
        1, 1, height, width
    )
    return indices == conjugate_partner_fftshifted(indices)


def _radial_outer_band(
    height: int,
    width: int,
    cutoff: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    center_y, center_x = height // 2, width // 2
    radius = torch.sqrt(
        (yy - center_y).to(dtype).square()
        + (xx - center_x).to(dtype).square()
    ).view(1, 1, height, width)
    outer = radius > cutoff * (min(height, width) / 2.0)
    return outer & conjugate_partner_fftshifted(outer.to(dtype)).bool()


def _check_real_ifft(pseudo_complex: torch.Tensor, tolerance: float = 1.0e-5) -> None:
    ratio = torch.linalg.vector_norm(pseudo_complex.imag) / (
        torch.linalg.vector_norm(pseudo_complex.real) + 1.0e-12
    )
    if not torch.isfinite(ratio) or ratio.item() > tolerance:
        raise RuntimeError(
            "The perturbed spectrum is not numerically conjugate symmetric: "
            "imaginary/real norm ratio={:.3e}.".format(ratio.item())
        )


def generate_ppnp(
    image: torch.Tensor,
    num_samples: int = 4,
    cutoff_range: Tuple[float, float] = (0.5, 0.6),
    noise_scale_range: Tuple[float, float] = (0.8, 1.0),
    clip_range: Tuple[float, float] = (0.0, 1.0),
) -> torch.Tensor:
    image = as_projection_bchw(image)
    batch, _, height, width = image.shape
    r1, r2 = cutoff_range
    s1, s2 = noise_scale_range
    if num_samples < 1:
        raise ValueError("num_samples must be positive.")
    if not (0.0 <= r1 <= r2 <= 1.0):
        raise ValueError("cutoff_range must satisfy 0 <= r1 <= r2 <= 1.")
    if not (0.0 <= s1 <= s2):
        raise ValueError("noise_scale_range must be non-negative and ordered.")

    device, dtype = image.device, image.dtype
    spectrum = torch.fft.fftshift(
        torch.fft.fft2(image, dim=(-2, -1), norm="ortho"), dim=(-2, -1)
    )
    cutoffs = torch.empty(
        batch, num_samples, 1, 1, device=device, dtype=dtype
    ).uniform_(r1, r2)
    scales = torch.empty(
        batch, num_samples, 1, 1, device=device, dtype=dtype
    ).uniform_(s1, s2)
    outer = _radial_outer_band(height, width, cutoffs, device, dtype)
    self_conjugate = self_conjugate_mask_fftshifted(height, width, device)
    outer = outer & (~self_conjugate)

    gaussian = torch.randn(
        batch, num_samples, height, width, device=device, dtype=dtype
    )
    gaussian_bar = (
        gaussian + conjugate_partner_fftshifted(gaussian)
    ) / 2.0
    multiplier = torch.exp(scales * gaussian_bar - scales.square() / 4.0)
    multiplier = torch.where(outer, multiplier, torch.ones_like(multiplier))

    symmetry_error = torch.max(
        torch.abs(multiplier - conjugate_partner_fftshifted(multiplier))
    )
    if symmetry_error.item() > 1.0e-6:
        raise RuntimeError(
            "PPNP multiplier symmetry error={:.3e}.".format(symmetry_error.item())
        )

    perturbed = spectrum * multiplier
    pseudo_complex = torch.fft.ifft2(
        torch.fft.ifftshift(perturbed, dim=(-2, -1)), dim=(-2, -1), norm="ortho"
    )
    _check_real_ifft(pseudo_complex)
    return torch.clamp(pseudo_complex.real, clip_range[0], clip_range[1])


def generate_ppmp(
    image: torch.Tensor,
    num_samples: int = 4,
    cutoff_ratio: float = 0.5,
    block_size: int = 16,
    drop_probability: float = 0.3,
    clip_range: Tuple[float, float] = (0.0, 1.0),
) -> torch.Tensor:
    image = as_projection_bchw(image)
    batch, _, height, width = image.shape
    if num_samples < 1:
        raise ValueError("num_samples must be positive.")
    if not (0.0 <= cutoff_ratio <= 1.0):
        raise ValueError("cutoff_ratio must lie in [0, 1].")
    if block_size < 1:
        raise ValueError("block_size must be positive.")
    if not (0.0 <= drop_probability <= 1.0):
        raise ValueError("drop_probability must lie in [0, 1].")

    device, dtype = image.device, image.dtype
    spectrum = torch.fft.fftshift(
        torch.fft.fft2(image, dim=(-2, -1), norm="ortho"), dim=(-2, -1)
    )
    cutoff = torch.full(
        (batch, num_samples, 1, 1),
        cutoff_ratio,
        device=device,
        dtype=dtype,
    )
    outer = _radial_outer_band(height, width, cutoff, device, dtype)

    low_height = max(1, height // block_size)
    low_width = max(1, width // block_size)
    proposal = (
        torch.rand(
            batch,
            num_samples,
            low_height,
            low_width,
            device=device,
        )
        > drop_probability
    ).to(dtype)
    block_mask = F.interpolate(proposal, size=(height, width), mode="nearest")
    symmetric_mask = block_mask * conjugate_partner_fftshifted(block_mask)
    final_mask = torch.where(
        outer, symmetric_mask, torch.ones_like(symmetric_mask)
    )

    symmetry_error = torch.max(
        torch.abs(final_mask - conjugate_partner_fftshifted(final_mask))
    )
    if symmetry_error.item() > 1.0e-7:
        raise RuntimeError(
            "PPMP mask symmetry error={:.3e}.".format(symmetry_error.item())
        )

    masked = spectrum * final_mask
    pseudo_complex = torch.fft.ifft2(
        torch.fft.ifftshift(masked, dim=(-2, -1)), dim=(-2, -1), norm="ortho"
    )
    _check_real_ifft(pseudo_complex)
    return torch.clamp(pseudo_complex.real, clip_range[0], clip_range[1])
