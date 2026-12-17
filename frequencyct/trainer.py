from dataclasses import dataclass
import random
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from .config import FrequencyCTConfig
from .io import as_projection_bchw
from .model import FrequencyCTNet
from .pseudo_samples import generate_ppmp, generate_ppnp


@dataclass
class FrequencyCTResult:
    denoised_projection: torch.Tensor
    model: FrequencyCTNet
    loss_history: List[Dict[str, float]]
    optimization_seconds: float
    inference_seconds: float


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def optimize_projection(
    projection: torch.Tensor,
    config: FrequencyCTConfig,
    device: torch.device,
    verbose: bool = True,
    reseed: bool = True,
) -> FrequencyCTResult:
    config.validate()
    if reseed:
        seed_everything(config.seed)
    observed = torch.clamp_min(as_projection_bchw(projection).to(device), 0.0)

    ppnp = generate_ppnp(
        observed,
        num_samples=config.num_samples,
        cutoff_range=config.cutoff_range,
        noise_scale_range=config.noise_scale_range,
    )
    ppmp = generate_ppmp(
        observed,
        num_samples=config.num_samples,
        cutoff_ratio=config.cutoff_range[0],
        block_size=config.mask_block_size,
        drop_probability=config.mask_drop_probability,
    )

    model = FrequencyCTNet(features=config.channels).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=list(config.milestones),
        gamma=config.lr_gamma,
    )
    criterion = nn.MSELoss()
    batch, samples, _, _ = ppmp.shape
    batch_index = torch.arange(batch, device=device)
    history: List[Dict[str, float]] = []

    model.train()
    start = time.perf_counter()
    for update in range(config.updates):
        input_index = torch.randint(0, samples, (batch,), device=device)
        target_index = torch.randint(0, samples, (batch,), device=device)
        network_input = ppmp[batch_index, input_index].unsqueeze(1)
        network_target = ppnp[batch_index, target_index].unsqueeze(1)

        prediction = model(network_input)
        loss = criterion(prediction, network_target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if (
            update == 0
            or (update + 1) % config.log_interval == 0
            or update + 1 == config.updates
        ):
            record = {
                "update": float(update + 1),
                "loss": float(loss.detach().cpu()),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
            history.append(record)
            if verbose:
                print(
                    "update {}/{}  loss={:.6e}  lr={:.3e}".format(
                        update + 1,
                        config.updates,
                        record["loss"],
                        record["learning_rate"],
                    )
                )
    optimization_seconds = time.perf_counter() - start

    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_start = time.perf_counter()
    with torch.no_grad():
        denoised = model(observed)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_start

    return FrequencyCTResult(
        denoised_projection=denoised,
        model=model,
        loss_history=history,
        optimization_seconds=optimization_seconds,
        inference_seconds=inference_seconds,
    )
