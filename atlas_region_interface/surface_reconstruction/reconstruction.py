from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from atlas_region_interface.core.geometry import (
    bounding_box_for_labels,
    expand_bbox,
    extract_6_neighbor_labels,
    nearest_sample_iso_points,
)
from atlas_region_interface.core.membership import build_membership_fields
from atlas_region_interface.core.surface_annotation import assign_adjacent_labels_to_surface
from atlas_region_interface.core.surface_cache import SurfaceReconstructionCache, build_surface_reconstruction_cache
from atlas_region_interface.core.region_target import RegionTarget
from atlas_region_interface.core.vtk_export import extract_membership_surface


@dataclass(frozen=True)
class SurfaceReconstructionResult:
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    crop_min: np.ndarray
    crop_max: np.ndarray
    working_label_merge: tuple[tuple[int, int], ...]
    neighbor_labels: tuple[int, ...]
    candidate_labels: tuple[int, ...]
    iso_origin: tuple[float, float, float]
    iso_shape: tuple[int, int, int]
    membership: dict[int, np.ndarray]
    p_target: np.ndarray
    polydata: object
    surface_cache: SurfaceReconstructionCache

    @property
    def p_ventricle(self) -> np.ndarray:
        """Backward-compatible alias for older ventricle-specific callers."""
        return self.p_target


def apply_label_merge(data: np.ndarray, label_merge: tuple[tuple[int, int], ...]) -> np.ndarray:
    """Return a copy with requested labels remapped into target labels."""
    if not label_merge:
        return np.asarray(data)
    merged = np.array(data, copy=True)
    for source_label, target_label in label_merge:
        merged[merged == int(source_label)] = int(target_label)
    return merged


def reconstruct_region_surface_from_labels(
    data: np.ndarray,
    target: RegionTarget,
    *,
    spacing: tuple[float, float, float],
    margin_mm: float,
    h_iso: float,
    sigma_mm: float,
    label_name_map: dict[int, str],
    working_data_by_merge: dict[tuple[tuple[int, int], ...], np.ndarray] | None = None,
    include_background: bool = False,
) -> SurfaceReconstructionResult | None:
    """Reconstruct a membership surface for a generic one- or multi-label target."""
    bbox = bounding_box_for_labels(data, target.labels)
    if bbox is None:
        return None

    bbox_min, bbox_max = bbox
    crop_min, crop_max = expand_bbox(
        bbox_min,
        bbox_max,
        margin_mm=margin_mm,
        spacing=spacing,
        shape=data.shape,
    )
    working_label_merge = target.label_merge
    working_data_by_merge = {} if working_data_by_merge is None else working_data_by_merge
    if working_label_merge not in working_data_by_merge:
        working_data_by_merge[working_label_merge] = apply_label_merge(data, working_label_merge)
    working_data = working_data_by_merge[working_label_merge]
    target_label = int(target.primary_label)

    neighbor_labels = extract_6_neighbor_labels(
        working_data,
        target_label,
        include_background=include_background,
    )
    candidate_labels = (target_label, *neighbor_labels)
    iso_labels, iso_origin, iso_shape = nearest_sample_iso_points(
        working_data,
        spacing=spacing,
        crop_min=crop_min,
        crop_max=crop_max,
        h_iso=h_iso,
    )

    membership = build_membership_fields(
        iso_labels,
        candidate_labels,
        h_iso=h_iso,
        sigma_mm=sigma_mm,
    )
    p_target = membership[target_label]
    polydata = extract_membership_surface(
        p_target,
        h_iso=h_iso,
        iso_origin_mm=iso_origin,
    )
    polydata = assign_adjacent_labels_to_surface(
        polydata,
        membership,
        neighbor_labels,
        iso_origin_mm=iso_origin,
        h_iso=h_iso,
        label_name_map=label_name_map,
    )
    surface_cache = build_surface_reconstruction_cache(
        polydata,
        membership,
        candidate_labels=candidate_labels,
        adjacent_labels=neighbor_labels,
        target_label=target_label,
        iso_origin_mm=iso_origin,
        h_iso=h_iso,
    )

    return SurfaceReconstructionResult(
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        crop_min=crop_min,
        crop_max=crop_max,
        working_label_merge=working_label_merge,
        neighbor_labels=neighbor_labels,
        candidate_labels=candidate_labels,
        iso_origin=iso_origin,
        iso_shape=iso_shape,
        membership=membership,
        p_target=p_target,
        polydata=polydata,
        surface_cache=surface_cache,
    )
