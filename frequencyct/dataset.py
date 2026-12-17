from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Tuple

from .io import discover_npy


@dataclass(frozen=True)
class DatasetRecord:
    patient_name: str
    slice_name: str
    ld_projection: Path
    ld_image: Path
    fd_image: Path


def _numeric_identity(stem: str) -> Tuple[str, ...]:
    return tuple(re.findall(r"\d+", stem))


def _normalized_stem(stem: str) -> str:
    value = stem.lower()
    endings = (
        "_img_miu",
        "_projection",
        "_proj",
        "_image",
        "_img",
        "_lowdose",
        "_fulldose",
        "_ld",
        "_fd",
    )
    changed = True
    while changed:
        changed = False
        for ending in endings:
            if value.endswith(ending):
                value = value[: -len(ending)]
                changed = True
                break
    return value


def _patient_pool(root: Path) -> Dict[str, List[Path]]:
    pool: Dict[str, List[Path]] = {}
    for path in discover_npy(root, recursive=True):
        relative = path.relative_to(root)
        patient = relative.parent.as_posix()
        pool.setdefault(patient, []).append(path)
    return pool


def _resolve_parallel_file(
    root: Path,
    relative_projection: Path,
    pool: Dict[str, List[Path]],
) -> Path:
    exact = root / relative_projection
    if exact.is_file():
        return exact

    patient = relative_projection.parent.as_posix()
    candidates = pool.get(patient, [])
    projection_numbers = _numeric_identity(relative_projection.stem)
    numeric_matches: List[Path] = []
    if projection_numbers:
        numeric_matches = [
            item
            for item in candidates
            if _numeric_identity(item.stem) == projection_numbers
        ]
        if len(numeric_matches) == 1:
            return numeric_matches[0]

    normalized = _normalized_stem(relative_projection.stem)
    stem_matches = [
        item for item in candidates if _normalized_stem(item.stem) == normalized
    ]
    if len(stem_matches) == 1:
        return stem_matches[0]

    raise FileNotFoundError(
        "Could not uniquely pair {} under {}. Found {} numeric and {} "
        "normalized-stem candidates.".format(
            relative_projection,
            root,
            len(numeric_matches),
            len(stem_matches),
        )
    )


def build_dataset_records(
    ld_projection_root: Path,
    ld_image_root: Path,
    fd_image_root: Path,
) -> List[DatasetRecord]:
    projection_files = discover_npy(ld_projection_root, recursive=True)
    ld_pool = _patient_pool(ld_image_root)
    fd_pool = _patient_pool(fd_image_root)
    records: List[DatasetRecord] = []
    for projection in projection_files:
        relative = projection.relative_to(ld_projection_root)
        patient = relative.parent.as_posix()
        if patient in ("", "."):
            patient = "default_patient"
        records.append(
            DatasetRecord(
                patient_name=patient,
                slice_name=projection.stem,
                ld_projection=projection,
                ld_image=_resolve_parallel_file(ld_image_root, relative, ld_pool),
                fd_image=_resolve_parallel_file(fd_image_root, relative, fd_pool),
            )
        )
    return records
