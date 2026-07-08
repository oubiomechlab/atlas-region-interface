from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from atlas_region_interface.conforming_surface.interface_probabilities import (
    interface_vertex_probabilities_from_cache,
)
from atlas_region_interface.conforming_surface.mixed_faces import detect_mixed_faces
from atlas_region_interface.conforming_surface.reconstruction import (
    reconstruct_conforming_argmax_patches_from_surface_probabilities,
)
from atlas_region_interface.core.geometry import triangle_cell_centers_and_areas
from atlas_region_interface.core.vtk_export import polydata_from_triangles


@dataclass(frozen=True)
class _ProbabilityCache:
    label_ids_raw: np.ndarray
    p_vertex_raw: np.ndarray


def test_interface_vertex_probabilities_exclude_target_and_background() -> None:
    cache = _ProbabilityCache(
        label_ids_raw=np.asarray([0, 1, 2, 3], dtype=np.int32),
        p_vertex_raw=np.asarray(
            [
                [0.1, 0.5, 0.3, 0.1],
                [0.0, 0.2, 0.2, 0.6],
            ],
            dtype=np.float64,
        ),
    )

    interface = interface_vertex_probabilities_from_cache(
        cache,
        target_labels=(1,),
        include_background=False,
    )

    np.testing.assert_array_equal(interface.label_ids, np.asarray([2, 3], dtype=np.int32))
    np.testing.assert_allclose(interface.probabilities[0], np.asarray([0.75, 0.25]))
    np.testing.assert_allclose(interface.probabilities[1], np.asarray([0.25, 0.75]))
    assert interface.excluded_labels == (0, 1)


def test_detect_mixed_faces_reports_summary_and_label_codes() -> None:
    polydata = polydata_from_triangles(
        np.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        ),
        np.asarray([[0, 1, 2], [0, 1, 3]], dtype=np.int64),
    )
    _centers, areas = triangle_cell_centers_and_areas(polydata)
    vertex_adjacent_label = np.asarray([20, 20, 30, 20], dtype=np.int32)

    face_stats = detect_mixed_faces(
        np.asarray([[0, 1, 2], [0, 1, 3]], dtype=np.int64),
        vertex_adjacent_label,
        areas,
    )

    assert face_stats["summary"]["mixed_face_count"] == 1
    np.testing.assert_allclose(face_stats["summary"]["mixed_face_area_ratio"], 0.5)
    np.testing.assert_array_equal(face_stats["is_mixed_face"], np.asarray([True, False]))
    np.testing.assert_array_equal(face_stats["mixed_label_count"], np.asarray([2, 1], dtype=np.int32))
    np.testing.assert_array_equal(face_stats["mixed_pair_code"], np.asarray([20030, -1], dtype=np.int64))


def test_conforming_argmax_from_surface_probabilities_preserves_area() -> None:
    vertices = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.asarray([[0, 1, 2]], dtype=np.int64)
    face_area = np.asarray([0.5], dtype=np.float64)
    labels = np.asarray([20, 30], dtype=np.int32)
    p_vertex = np.asarray(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
        ],
        dtype=np.float64,
    )

    conforming_argmax, boundary_polydata, summary, rows, boundary_rows = (
        reconstruct_conforming_argmax_patches_from_surface_probabilities(
            vertices=vertices,
            faces=faces,
            face_area=face_area,
            label_ids_analysis=labels,
            p_vertex_analysis=p_vertex,
            face_adjacent_label_raw=np.asarray([20], dtype=np.int32),
            label_name_map={20: "Region_20", 30: "Region_30"},
        )
    )

    assert summary["num_parent_triangles"] == 1
    assert summary["num_output_triangles"] >= 2
    np.testing.assert_allclose(summary["total_surface_area_conforming_argmax_mm2"], 0.5)
    assert {int(row["adjacent_label"]) for row in rows} == {20, 30}
    assert conforming_argmax.GetCellData().GetArray("parent_face_id") is not None
    assert conforming_argmax.GetCellData().GetArray("parent_raw_adjacent_label") is not None
    assert conforming_argmax.GetCellData().GetArray("adjacent_probability") is not None
    assert conforming_argmax.GetCellData().GetArray("adjacent_probability_conditional") is not None
    assert len(boundary_rows) >= 1
    assert boundary_polydata.GetNumberOfCells() == len(boundary_rows)
