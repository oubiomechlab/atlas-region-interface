from __future__ import annotations

import numpy as np


def bounding_box_for_labels(data: np.ndarray, labels: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray] | None:
    """Return inclusive min and exclusive max index vectors for labels."""
    mask = np.isin(data, np.asarray(labels, dtype=data.dtype))
    positions = np.argwhere(mask)
    if positions.size == 0:
        return None
    mins = positions.min(axis=0)
    maxs = positions.max(axis=0) + 1
    return mins.astype(np.int64), maxs.astype(np.int64)


def expand_bbox(
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    *,
    margin_mm: float,
    spacing: tuple[float, float, float],
    shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    margin_vox = np.ceil(margin_mm / np.asarray(spacing, dtype=np.float64)).astype(np.int64)
    crop_min = np.maximum(bbox_min - margin_vox, 0)
    crop_max = np.minimum(bbox_max + margin_vox, np.asarray(shape, dtype=np.int64))
    return crop_min, crop_max


def crop_array(data: np.ndarray, crop_min: np.ndarray, crop_max: np.ndarray) -> np.ndarray:
    slices = tuple(slice(int(lo), int(hi)) for lo, hi in zip(crop_min, crop_max))
    return np.asarray(data[slices])


def nearest_sample_iso_points(
    data: np.ndarray,
    *,
    spacing: tuple[float, float, float],
    crop_min: np.ndarray,
    crop_max: np.ndarray,
    h_iso: float,
) -> tuple[np.ndarray, tuple[float, float, float], tuple[int, int, int]]:
    """Sample source labels at isotropic grid points covering the crop extent."""
    spacing_arr = np.asarray(spacing, dtype=np.float64)
    lower = crop_min.astype(np.float64) * spacing_arr
    upper = crop_max.astype(np.float64) * spacing_arr
    extent = np.maximum(upper - lower, h_iso)
    iso_shape = tuple(int(np.floor(v / h_iso)) + 1 for v in extent)

    coords = [lower[axis] + np.arange(iso_shape[axis], dtype=np.float64) * h_iso for axis in range(3)]
    nearest = []
    for axis, coord in enumerate(coords):
        # Source labels are treated as samples at index*spacing in the local orthogonal grid.
        idx = np.rint(coord / spacing_arr[axis]).astype(np.int64)
        idx = np.clip(idx, int(crop_min[axis]), int(crop_max[axis]) - 1)
        nearest.append(idx)

    iso = data[np.ix_(nearest[0], nearest[1], nearest[2])]
    return np.asarray(iso), tuple(float(v) for v in lower), iso_shape


def extract_6_neighbor_labels(
    data: np.ndarray,
    target_label: int,
    *,
    include_background: bool = False,
) -> tuple[int, ...]:
    """Return labels sharing a 6-neighborhood face with the target label."""
    labels: set[int] = set()

    def collect_pair(left: np.ndarray, right: np.ndarray) -> None:
        left_target = left == target_label
        right_target = right == target_label

        if np.any(left_target):
            labels.update(int(v) for v in np.unique(right[left_target]))
        if np.any(right_target):
            labels.update(int(v) for v in np.unique(left[right_target]))

    collect_pair(data[:-1, :, :], data[1:, :, :])
    collect_pair(data[:, :-1, :], data[:, 1:, :])
    collect_pair(data[:, :, :-1], data[:, :, 1:])

    labels.discard(int(target_label))
    if not include_background:
        labels.discard(0)
    return tuple(sorted(labels))


def triangle_cell_centers_and_areas(polydata) -> tuple[np.ndarray, np.ndarray]:
    """Return centers and areas for triangular cells in vtkPolyData."""
    centers = np.zeros((polydata.GetNumberOfCells(), 3), dtype=np.float64)
    areas = np.zeros(polydata.GetNumberOfCells(), dtype=np.float64)

    for cell_idx in range(polydata.GetNumberOfCells()):
        cell = polydata.GetCell(cell_idx)
        point_ids = cell.GetPointIds()
        if point_ids.GetNumberOfIds() != 3:
            raise ValueError(f"cell {cell_idx} is not a triangle")
        points = np.asarray([polydata.GetPoint(int(point_ids.GetId(i))) for i in range(3)], dtype=np.float64)
        centers[cell_idx, :] = points.mean(axis=0)
        areas[cell_idx] = 0.5 * float(np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0])))

    return centers, areas


def triangle_area_from_points(points: np.ndarray) -> float:
    """Return the area of one 3D triangle."""
    tri = np.asarray(points, dtype=np.float64)
    if tri.shape != (3, 3):
        raise ValueError(f"points must have shape (3, 3): {tri.shape}")
    return 0.5 * float(np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])))

