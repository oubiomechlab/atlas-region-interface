from __future__ import annotations

from pathlib import Path

import nrrd
import numpy as np


def get_nrrd_spacing(header: dict) -> tuple[float, float, float]:
    """Return voxel spacing from a NRRD header."""
    if "space directions" in header:
        directions = np.asarray(header["space directions"], dtype=np.float64)
        if directions.shape != (3, 3):
            raise ValueError(f"Unsupported NRRD space directions shape: {directions.shape}")
        spacing = tuple(float(np.linalg.norm(directions[axis])) for axis in range(3))
    elif "spacings" in header:
        values = np.asarray(header["spacings"], dtype=np.float64)
        if values.shape != (3,):
            raise ValueError(f"Unsupported NRRD spacings shape: {values.shape}")
        spacing = tuple(float(value) for value in values)
    else:
        raise KeyError("NRRD header must contain 'space directions' or 'spacings'")

    if not np.all(np.isfinite(spacing)):
        raise ValueError(f"Spacing must be finite: {spacing}")
    if any(value <= 0.0 for value in spacing):
        raise ValueError(f"Spacing must be positive: {spacing}")
    return spacing


def load_nrrd_file(path: Path) -> tuple[np.ndarray, tuple[float, float, float], Path]:
    """Load a label NRRD and return data, spacing, and path."""
    data, header = nrrd.read(str(path))
    return np.asarray(data), get_nrrd_spacing(header), path
