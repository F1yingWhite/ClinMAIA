"""Build placenta MRI 3x3 montages from DICOM series for VLM inference (M2-05)."""

from __future__ import annotations

import importlib
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .placenta_mri_io import materialize_dicom_series


@dataclass
class SliceRecord:
    path: Path
    series_key: str
    instance_number: float
    z_position: float


def _import_pydicom() -> Any:
    try:
        return importlib.import_module("pydicom")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "The 'pydicom' package is required to decode placenta MRI DICOM series. "
            "Install optional dependencies with: uv sync --extra imaging"
        ) from exc


def _montage_cell_size() -> int:
    return int(os.environ.get("CV_PLACENTA_MRI_MONTAGE_CELL_SIZE", "448"))


def _montage_slice_count() -> int:
    return int(os.environ.get("CV_PLACENTA_MRI_MONTAGE_SLICE_COUNT", "9"))


def _extract_z_position(dataset: Any) -> float:
    value = getattr(dataset, "ImagePositionPatient", None)
    if value is None:
        return 0.0
    try:
        return float(value[-1])
    except Exception:
        return 0.0


def fit_image_to_square(image: Image.Image, size: int) -> Image.Image:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.pad(rgb, (size, size), method=Image.Resampling.LANCZOS, color=(0, 0, 0))


def read_dicom_slice(path: Path) -> Image.Image:
    pydicom = _import_pydicom()
    dataset = pydicom.dcmread(path)
    if "PixelData" not in dataset:
        raise ValueError(f"DICOM has no PixelData: {path}")

    pixels = dataset.pixel_array.astype(np.float32)
    if pixels.ndim == 3:
        pixels = pixels[pixels.shape[0] // 2]

    slope = float(getattr(dataset, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(dataset, "RescaleIntercept", 0.0) or 0.0)
    pixels = pixels * slope + intercept

    low = float(np.percentile(pixels, 1.0))
    high = float(np.percentile(pixels, 99.0))
    if high <= low:
        high = low + 1.0
    pixels = np.clip((pixels - low) / (high - low), 0.0, 1.0)
    if getattr(dataset, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        pixels = 1.0 - pixels
    uint8_pixels = (pixels * 255.0).astype(np.uint8)
    return Image.fromarray(uint8_pixels, mode="L").convert("RGB")


def build_slice_records(dcm_paths: list[Path]) -> list[SliceRecord]:
    pydicom = _import_pydicom()
    records: list[SliceRecord] = []
    for path in dcm_paths:
        dataset = pydicom.dcmread(path, stop_before_pixels=True)
        records.append(
            SliceRecord(
                path=path,
                series_key=str(getattr(dataset, "SeriesInstanceUID", "") or path.parent.name),
                instance_number=float(getattr(dataset, "InstanceNumber", 0) or 0),
                z_position=_extract_z_position(dataset),
            )
        )
    return records


def choose_series(records: list[SliceRecord]) -> list[SliceRecord]:
    grouped: dict[str, list[SliceRecord]] = defaultdict(list)
    for record in records:
        grouped[record.series_key].append(record)
    if not grouped:
        return []
    series_key = max(grouped, key=lambda key: (len(grouped[key]), key))
    selected = grouped[series_key]
    selected.sort(key=lambda item: (item.instance_number, item.z_position, item.path.name))
    return selected


def pick_evenly_spaced(items: list[Path], count: int) -> list[Path]:
    if len(items) <= count:
        return items
    start = len(items) // 5
    end = len(items) - start
    focus = items[start:end] if end - start >= count else items
    if len(focus) <= count:
        return focus
    if count == 1:
        return [focus[len(focus) // 2]]
    max_index = len(focus) - 1
    return [focus[round(index * max_index / (count - 1))] for index in range(count)]


def pad_paths_to_count(items: list[Path], count: int) -> list[Path]:
    if not items:
        return []
    if len(items) >= count:
        return items[:count]
    if len(items) == 1:
        return items * count
    max_index = len(items) - 1
    return [items[round(index * max_index / (count - 1))] for index in range(count)]


def build_montage_image(
    dcm_paths: list[Path],
    *,
    cell_size: int | None = None,
    slice_count: int | None = None,
) -> Image.Image:
    """Build a square grid montage image from local DICOM slice paths."""
    resolved_cell_size = cell_size if cell_size is not None else _montage_cell_size()
    resolved_slice_count = slice_count if slice_count is not None else _montage_slice_count()
    if resolved_slice_count < 1:
        raise ValueError("slice_count must be at least 1")
    grid_size = int(resolved_slice_count**0.5)
    if grid_size * grid_size != resolved_slice_count:
        raise ValueError(f"slice_count must be a perfect square (got {resolved_slice_count})")
    if not dcm_paths:
        raise ValueError("No DICOM paths provided")

    series_records = choose_series(build_slice_records(dcm_paths))
    if not series_records:
        raise ValueError("No DICOM series could be selected from inputs")

    selected_paths = pad_paths_to_count(
        pick_evenly_spaced([record.path for record in series_records], resolved_slice_count),
        resolved_slice_count,
    )

    montage = Image.new("RGB", (resolved_cell_size * grid_size, resolved_cell_size * grid_size), color=(0, 0, 0))
    for index, image_path in enumerate(selected_paths[:resolved_slice_count]):
        tile = fit_image_to_square(read_dicom_slice(image_path), resolved_cell_size)
        row, col = divmod(index, grid_size)
        montage.paste(tile, (col * resolved_cell_size, row * resolved_cell_size))
    return montage


def build_montage_from_dicom_urls(urls: list[str]) -> Image.Image:
    """Safely materialize DICOM URLs/paths and assemble a placenta MRI montage."""
    with materialize_dicom_series(urls) as dcm_paths:
        return build_montage_image(dcm_paths)
