from __future__ import annotations

import numpy as np


def build_membership_fields(
    iso_labels: np.ndarray,
    candidate_labels: tuple[int, ...] | list[int],
    *,
    h_iso: float,
    sigma_mm: float,
    denominator_eps: float = 1e-12,
) -> dict[int, np.ndarray]:
    """Build Gaussian-smoothed membership fields for candidate labels."""
    from scipy.ndimage import gaussian_filter

    if h_iso <= 0.0:
        raise ValueError(f"h_iso must be positive: {h_iso}")
    if sigma_mm < 0.0:
        raise ValueError(f"sigma_mm must be non-negative: {sigma_mm}")

    unique_labels = tuple(dict.fromkeys(int(label) for label in candidate_labels))
    if not unique_labels:
        raise ValueError("candidate_labels must not be empty")

    sigma_grid = float(sigma_mm) / float(h_iso)
    weights: dict[int, np.ndarray] = {}
    denominator = np.zeros(iso_labels.shape, dtype=np.float64)

    for label in unique_labels:
        indicator = (iso_labels == label).astype(np.float64, copy=False)
        if sigma_grid > 0.0:
            weight = gaussian_filter(indicator, sigma=sigma_grid, mode="constant", cval=0.0, truncate=3.0)
        else:
            weight = indicator
        weights[label] = weight
        denominator += weight

    valid = denominator > denominator_eps
    fields: dict[int, np.ndarray] = {}
    for label, weight in weights.items():
        membership = np.zeros_like(weight, dtype=np.float32)
        membership[valid] = (weight[valid] / denominator[valid]).astype(np.float32, copy=False)
        fields[label] = membership
    return fields


def sample_field_trilinear(
    field: np.ndarray,
    points_mm: np.ndarray,
    *,
    iso_origin_mm: tuple[float, float, float],
    h_iso: float,
) -> np.ndarray:
    """Sample a scalar grid at physical points using trilinear interpolation."""
    from scipy.ndimage import map_coordinates

    if h_iso <= 0.0:
        raise ValueError(f"h_iso must be positive: {h_iso}")
    points = np.asarray(points_mm, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points_mm must have shape (n, 3): {points.shape}")

    origin = np.asarray(iso_origin_mm, dtype=np.float64)
    coords = (points - origin[np.newaxis, :]) / float(h_iso)
    return map_coordinates(
        np.asarray(field, dtype=np.float64),
        [coords[:, 0], coords[:, 1], coords[:, 2]],
        order=1,
        mode="nearest",
    )


def sample_membership_fields_at_points(
    membership_fields: dict[int, np.ndarray],
    labels: tuple[int, ...] | list[int],
    points_mm: np.ndarray,
    *,
    iso_origin_mm: tuple[float, float, float],
    h_iso: float,
) -> np.ndarray:
    """Return membership samples with shape (num_labels, num_points)."""
    ordered_labels = tuple(int(label) for label in labels)
    missing = [label for label in ordered_labels if label not in membership_fields]
    if missing:
        raise ValueError(f"membership_fields missing labels: {missing}")
    if not ordered_labels:
        raise ValueError("labels must not be empty")

    return np.vstack(
        [
            sample_field_trilinear(membership_fields[label], points_mm, iso_origin_mm=iso_origin_mm, h_iso=h_iso)
            for label in ordered_labels
        ]
    )


def compute_vertex_adjacent_labels(
    membership_fields: dict[int, np.ndarray],
    adjacent_labels: tuple[int, ...] | list[int],
    vertices_mm: np.ndarray,
    *,
    iso_origin_mm: tuple[float, float, float],
    h_iso: float,
) -> dict[str, np.ndarray]:
    """Compute dominant and second-best non-ventricular labels at surface vertices."""
    labels = tuple(int(label) for label in adjacent_labels)
    sampled = sample_membership_fields_at_points(
        membership_fields,
        labels,
        vertices_mm,
        iso_origin_mm=iso_origin_mm,
        h_iso=h_iso,
    )
    order = np.argsort(sampled, axis=0)
    best_indices = order[-1, :]
    best_labels = np.asarray([labels[int(idx)] for idx in best_indices], dtype=np.int32)
    best_probability = sampled[best_indices, np.arange(sampled.shape[1])]

    if len(labels) > 1:
        second_indices = order[-2, :]
        second_labels = np.asarray([labels[int(idx)] for idx in second_indices], dtype=np.int32)
        second_probability = sampled[second_indices, np.arange(sampled.shape[1])]
    else:
        second_labels = np.full(sampled.shape[1], -1, dtype=np.int32)
        second_probability = np.zeros(sampled.shape[1], dtype=np.float64)

    return {
        "vertex_adjacent_label": best_labels,
        "vertex_adjacent_probability": np.asarray(best_probability, dtype=np.float64),
        "vertex_second_label": second_labels,
        "vertex_second_probability": np.asarray(second_probability, dtype=np.float64),
        "vertex_probability_gap": np.asarray(best_probability - second_probability, dtype=np.float64),
    }
