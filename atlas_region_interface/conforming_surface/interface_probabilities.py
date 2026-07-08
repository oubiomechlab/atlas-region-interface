from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class InterfaceVertexProbabilities:
    """Vertex probabilities restricted to non-target interface labels."""

    label_ids: np.ndarray
    probabilities: np.ndarray
    excluded_labels: tuple[int, ...]


def interface_vertex_probabilities_from_cache(
    cache,
    *,
    target_labels: tuple[int, ...] | list[int],
    include_background: bool,
    background_label: int = 0,
    denominator_eps: float = 1e-12,
) -> InterfaceVertexProbabilities:
    """Return normalized vertex probabilities after removing target labels.

    The generic public workflow has no atlas-specific label policy. It therefore
    treats all non-target candidate labels as interface labels, optionally
    excluding image-internal background.
    """
    label_ids_raw = np.asarray(cache.label_ids_raw, dtype=np.int32)
    p_vertex_raw = np.asarray(cache.p_vertex_raw, dtype=np.float64)
    if p_vertex_raw.ndim != 2 or p_vertex_raw.shape[1] != label_ids_raw.shape[0]:
        raise ValueError(
            f"p_vertex_raw shape {p_vertex_raw.shape} does not match label_ids_raw {label_ids_raw.shape}"
        )

    excluded = {int(label) for label in target_labels}
    if not include_background:
        excluded.add(int(background_label))

    keep_mask = np.asarray([int(label) not in excluded for label in label_ids_raw], dtype=bool)
    if not np.any(keep_mask):
        raise ValueError("No non-target interface labels are available for conforming reconstruction")

    label_ids = np.asarray(label_ids_raw[keep_mask], dtype=np.int32)
    probabilities = np.asarray(p_vertex_raw[:, keep_mask], dtype=np.float64)
    denom = np.sum(probabilities, axis=1)
    valid = denom > denominator_eps
    normalized = np.zeros_like(probabilities, dtype=np.float64)
    normalized[valid, :] = probabilities[valid, :] / denom[valid, np.newaxis]

    return InterfaceVertexProbabilities(
        label_ids=label_ids,
        probabilities=np.asarray(normalized, dtype=np.float32),
        excluded_labels=tuple(sorted(excluded)),
    )
