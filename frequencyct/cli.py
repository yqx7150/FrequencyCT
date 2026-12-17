import argparse
import json
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch

from .config import FrequencyCTConfig
from .dataset import DatasetRecord, build_dataset_records
from .evaluation import (
    aggregate_metrics,
    build_metric_record,
    load_mu_image,
    save_comparison_figure,
)
from .io import load_projection, save_array
from .reconstruction import (
    FanBeamConfig,
    build_torch_radon_operator,
    filtered_backprojection,
    mu_to_pixel,
)
from .trainer import optimize_projection, seed_everything


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run FrequencyCT zero-shot projection denoising and evaluation."
    )
    parser.add_argument("--ld-projection-root", type=Path, default=Path("./demo_data/dose_1_4/proj_test"))
    parser.add_argument("--ld-image-root", type=Path, default=Path("./demo_data/dose_1_4/img_test"))
    parser.add_argument("--fd-image-root", type=Path, default=Path("./demo_data/img_miu_test"))
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs/demo_25pct"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--random-subset", dest="random_subset", action="store_true", default=True)
    parser.add_argument("--no-random-subset", dest="random_subset", action="store_false")
    parser.add_argument("--no-figure", action="store_true")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--quiet", action="store_true")

    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--cutoff-range", type=float, nargs=2, default=(0.5, 0.6))
    parser.add_argument(
        "--noise-scale-range", type=float, nargs=2, default=(0.8, 1.0)
    )
    parser.add_argument("--mask-block-size", type=int, default=16)
    parser.add_argument("--mask-drop-probability", type=float, default=0.3)
    parser.add_argument("--updates", type=int, default=1500)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--milestones", type=int, nargs=2, default=(500, 1000))
    parser.add_argument("--lr-gamma", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--seed", type=int, default=9527)
    parser.add_argument("--log-interval", type=int, default=100)

    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--views", type=int, default=1440)
    parser.add_argument("--detector-count", type=int, default=720)
    parser.add_argument("--source-distance", type=float, default=1361.2 - 615.18)
    parser.add_argument("--detector-distance", type=float, default=615.18)
    parser.add_argument("--detector-spacing", type=float, default=1.85)
    parser.add_argument("--rmse-scale", type=float, default=2000.0)
    return parser


def _select_records(
    records: List[DatasetRecord],
    maximum: int,
    random_subset: bool,
    seed: int,
) -> List[DatasetRecord]:
    if maximum <= 0 or maximum >= len(records):
        return records
    if random_subset:
        np.random.seed(seed)
        indices = np.random.choice(len(records), maximum, replace=False)
        return [records[int(index)] for index in indices]
    return records[:maximum]


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=4, ensure_ascii=False)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parser().parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    config = FrequencyCTConfig(
        num_samples=args.num_samples,
        cutoff_range=tuple(args.cutoff_range),
        noise_scale_range=tuple(args.noise_scale_range),
        mask_block_size=args.mask_block_size,
        mask_drop_probability=args.mask_drop_probability,
        updates=args.updates,
        learning_rate=args.learning_rate,
        milestones=tuple(args.milestones),
        lr_gamma=args.lr_gamma,
        weight_decay=args.weight_decay,
        channels=args.channels,
        seed=args.seed,
        log_interval=args.log_interval,
    )
    config.validate()

    geometry = FanBeamConfig(
        image_size=args.image_size,
        views=args.views,
        detector_count=args.detector_count,
        source_distance=args.source_distance,
        detector_distance=args.detector_distance,
        detector_spacing=args.detector_spacing,
    )
    records = build_dataset_records(
        args.ld_projection_root, args.ld_image_root, args.fd_image_root
    )
    records = _select_records(
        records, args.max_samples, args.random_subset, args.seed
    )
    if not records:
        raise RuntimeError("No paired samples were found.")

    radon_operator = build_torch_radon_operator(geometry)
    seed_everything(config.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metric_records = []
    timing_records = []

    for index, record in enumerate(records, start=1):
        if not args.quiet:
            print(
                "[{}/{}] patient={} slice={}".format(
                    index, len(records), record.patient_name, record.slice_name
                )
            )
        projection = load_projection(record.ld_projection)
        if tuple(projection.shape[-2:]) != (geometry.views, geometry.detector_count):
            raise ValueError(
                "{} has shape {}, but the configured geometry expects {}.".format(
                    record.ld_projection,
                    tuple(projection.shape[-2:]),
                    (geometry.views, geometry.detector_count),
                )
            )

        result = optimize_projection(
            projection, config, device=device, verbose=not args.quiet, reseed=False
        )
        reconstruction_mu = filtered_backprojection(
            result.denoised_projection, geometry, operator=radon_operator
        )
        reconstruction = mu_to_pixel(reconstruction_mu)
        ld_image = mu_to_pixel(load_mu_image(record.ld_image)).cpu().numpy()
        fd_image = mu_to_pixel(load_mu_image(record.fd_image)).cpu().numpy()
        denoised_image = reconstruction.detach().cpu().numpy().squeeze()
        metric = build_metric_record(
            ld_image, fd_image, denoised_image, rmse_scale=args.rmse_scale
        )
        metric_records.append(metric)

        sample_dir = args.output_dir / Path(record.patient_name) / record.slice_name
        sample_dir.mkdir(parents=True, exist_ok=True)
        save_array(sample_dir / "reconstructed.npy", reconstruction)
        _write_json(sample_dir / "metric.json", metric)
        if not args.no_figure:
            save_comparison_figure(
                sample_dir / "comparison.png",
                ld_image,
                fd_image,
                denoised_image,
                metric,
            )
        if args.save_model:
            torch.save(result.model.state_dict(), str(sample_dir / "model_state.pt"))

        timing_records.append(
            {
                "patient_name": record.patient_name,
                "slice_name": record.slice_name,
                "optimization_seconds": result.optimization_seconds,
                "inference_seconds": result.inference_seconds,
            }
        )

    aggregate = aggregate_metrics(metric_records)
    _write_json(args.output_dir / "summary.json", aggregate)
    _write_json(
        args.output_dir / "run_metadata.json",
        {
            "number_of_samples": len(records),
            "config": config.to_dict(),
            "geometry": geometry.to_dict(),
            "timing": timing_records,
        },
    )
    if not args.quiet:
        print("Saved results to {}".format(args.output_dir))


if __name__ == "__main__":
    main()
