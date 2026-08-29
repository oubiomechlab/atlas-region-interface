from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atlas_region_interface.core.geometry import triangle_cell_centers_and_areas
from atlas_region_interface.core.membership import (
    compute_vertex_adjacent_labels,
    sample_membership_fields_at_points,
)
from atlas_region_interface.io.vtk_arrays import cell_int_values
from atlas_region_interface.io.vtk_io import polydata_triangle_arrays


@dataclass(frozen=True)
class SurfaceReconstructionCache:
    vertices: np.ndarray
    faces: np.ndarray
    face_centroids: np.ndarray
    face_area: np.ndarray
    label_ids_raw: np.ndarray
    p_vertex_raw: np.ndarray
    p_target_vertex: np.ndarray
    vertex_adjacent_label_raw: np.ndarray
    vertex_adjacent_probability_raw: np.ndarray
    face_adjacent_label_raw: np.ndarray
    face_adjacent_probability_raw: np.ndarray


def _cell_double_values(polydata, name: str) -> np.ndarray:
    array = polydata.GetCellData().GetArray(name)
    if array is None:
        raise ValueError(f"polydata is missing {name} cell data")
    if array.GetNumberOfTuples() != polydata.GetNumberOfCells():
        raise ValueError(f"{name} tuple count does not match cell count")
    return np.asarray([float(array.GetValue(i)) for i in range(array.GetNumberOfTuples())], dtype=np.float64)


def build_surface_reconstruction_cache(
    polydata,
    membership_fields: dict[int, np.ndarray],
    *,
    candidate_labels: tuple[int, ...] | list[int],
    adjacent_labels: tuple[int, ...] | list[int],
    target_label: int,
    iso_origin_mm: tuple[float, float, float],
    h_iso: float,
) -> SurfaceReconstructionCache:
    """Build the vertex-probability cache used by downstream conforming-surface creation."""
    label_ids_raw = np.asarray([int(label) for label in candidate_labels], dtype=np.int32)
    adjacent_label_ids = tuple(int(label) for label in adjacent_labels)
    if int(target_label) not in membership_fields:
        raise ValueError(f"membership_fields missing target label: {target_label}")

    vertices, faces = polydata_triangle_arrays(polydata)
    face_centroids, face_area = triangle_cell_centers_and_areas(polydata)
    sampled = sample_membership_fields_at_points(
        membership_fields,
        tuple(int(label) for label in label_ids_raw),
        vertices,
        iso_origin_mm=iso_origin_mm,
        h_iso=h_iso,
    )
    p_vertex_raw = np.asarray(sampled.T, dtype=np.float32)
    target_index = int(np.where(label_ids_raw == int(target_label))[0][0])
    p_target_vertex = np.asarray(p_vertex_raw[:, target_index], dtype=np.float32)

    vertex_stats = compute_vertex_adjacent_labels(
        membership_fields,
        adjacent_label_ids,
        vertices,
        iso_origin_mm=iso_origin_mm,
        h_iso=h_iso,
    )

    return SurfaceReconstructionCache(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        face_centroids=np.asarray(face_centroids, dtype=np.float64),
        face_area=np.asarray(face_area, dtype=np.float64),
        label_ids_raw=label_ids_raw,
        p_vertex_raw=p_vertex_raw,
        p_target_vertex=p_target_vertex,
        vertex_adjacent_label_raw=np.asarray(vertex_stats["vertex_adjacent_label"], dtype=np.int32),
        vertex_adjacent_probability_raw=np.asarray(vertex_stats["vertex_adjacent_probability"], dtype=np.float32),
        face_adjacent_label_raw=cell_int_values(polydata, "adjacent_label"),
        face_adjacent_probability_raw=np.asarray(_cell_double_values(polydata, "adjacent_probability"), dtype=np.float32),
    )


def save_surface_reconstruction_cache_npz(cache: SurfaceReconstructionCache, path: Path) -> None:
    """Write a surface reconstruction cache as a compressed NPZ file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        vertices=cache.vertices,
        faces=cache.faces,
        face_centroids=cache.face_centroids,
        face_area=cache.face_area,
        label_ids_raw=cache.label_ids_raw,
        p_vertex_raw=cache.p_vertex_raw,
        p_target_vertex=cache.p_target_vertex,
        vertex_adjacent_label_raw=cache.vertex_adjacent_label_raw,
        vertex_adjacent_probability_raw=cache.vertex_adjacent_probability_raw,
        face_adjacent_label_raw=cache.face_adjacent_label_raw,
        face_adjacent_probability_raw=cache.face_adjacent_probability_raw,
    )


def load_surface_reconstruction_cache_npz(path: Path) -> SurfaceReconstructionCache:
    """Load a surface reconstruction cache from NPZ.

    Older ventricle-surface caches stored the target probability column as
    ``p_ventricle_vertex``. Keep accepting that key so downstream wrappers can
    read existing paper outputs while using the generic cache type.
    """
    with np.load(path) as data:
        p_target_key = "p_target_vertex" if "p_target_vertex" in data.files else "p_ventricle_vertex"
        return SurfaceReconstructionCache(
            vertices=np.asarray(data["vertices"], dtype=np.float64),
            faces=np.asarray(data["faces"], dtype=np.int64),
            face_centroids=np.asarray(data["face_centroids"], dtype=np.float64),
            face_area=np.asarray(data["face_area"], dtype=np.float64),
            label_ids_raw=np.asarray(data["label_ids_raw"], dtype=np.int32),
            p_vertex_raw=np.asarray(data["p_vertex_raw"], dtype=np.float32),
            p_target_vertex=np.asarray(data[p_target_key], dtype=np.float32),
            vertex_adjacent_label_raw=np.asarray(data["vertex_adjacent_label_raw"], dtype=np.int32),
            vertex_adjacent_probability_raw=np.asarray(data["vertex_adjacent_probability_raw"], dtype=np.float32),
            face_adjacent_label_raw=np.asarray(data["face_adjacent_label_raw"], dtype=np.int32),
            face_adjacent_probability_raw=np.asarray(data["face_adjacent_probability_raw"], dtype=np.float32),
        )
