from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from atlas_region_interface.io.vtk_io import (
    coordinate_transform_from_nrrd_header,
    extract_membership_surface,
    polydata_from_triangles,
    polydata_with_point_data_arrays,
    write_polydata_vtp,
    write_scalar_image_vti,
)
from atlas_region_interface.surface_reconstruction.state import (
    SurfaceReconstructionCache,
    load_surface_reconstruction_cache_npz,
    save_surface_reconstruction_cache_npz,
)


def _cache() -> SurfaceReconstructionCache:
    return SurfaceReconstructionCache(
        vertices=np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        faces=np.asarray([[0, 1, 2]], dtype=np.int64),
        face_centroids=np.asarray([[1.0 / 3.0, 1.0 / 3.0, 0.0]], dtype=np.float64),
        face_area=np.asarray([0.5], dtype=np.float64),
        label_ids_raw=np.asarray([1, 2], dtype=np.int32),
        p_vertex_raw=np.asarray([[0.8, 0.2], [0.5, 0.5], [0.1, 0.9]], dtype=np.float32),
        p_target_vertex=np.asarray([0.8, 0.5, 0.1], dtype=np.float32),
        vertex_adjacent_label_raw=np.asarray([1, 2, 2], dtype=np.int32),
        vertex_adjacent_probability_raw=np.asarray([0.8, 0.5, 0.9], dtype=np.float32),
        face_adjacent_label_raw=np.asarray([2], dtype=np.int32),
        face_adjacent_probability_raw=np.asarray([0.6], dtype=np.float32),
    )


def test_surface_reconstruction_cache_npz_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "cache.npz"
    cache = _cache()

    save_surface_reconstruction_cache_npz(cache, path)
    loaded = load_surface_reconstruction_cache_npz(path)

    np.testing.assert_allclose(loaded.vertices, cache.vertices)
    np.testing.assert_array_equal(loaded.faces, cache.faces)
    np.testing.assert_array_equal(loaded.label_ids_raw, cache.label_ids_raw)
    np.testing.assert_allclose(loaded.p_vertex_raw, cache.p_vertex_raw)
    np.testing.assert_allclose(loaded.p_target_vertex, cache.p_target_vertex)
    np.testing.assert_array_equal(loaded.face_adjacent_label_raw, cache.face_adjacent_label_raw)


def test_surface_reconstruction_cache_loader_accepts_legacy_ventricle_key(tmp_path: Path) -> None:
    cache = _cache()
    path = tmp_path / "legacy_cache.npz"
    np.savez_compressed(
        path,
        vertices=cache.vertices,
        faces=cache.faces,
        face_centroids=cache.face_centroids,
        face_area=cache.face_area,
        label_ids_raw=cache.label_ids_raw,
        p_vertex_raw=cache.p_vertex_raw,
        p_ventricle_vertex=cache.p_target_vertex,
        vertex_adjacent_label_raw=cache.vertex_adjacent_label_raw,
        vertex_adjacent_probability_raw=cache.vertex_adjacent_probability_raw,
        face_adjacent_label_raw=cache.face_adjacent_label_raw,
        face_adjacent_probability_raw=cache.face_adjacent_probability_raw,
    )

    loaded = load_surface_reconstruction_cache_npz(path)

    np.testing.assert_allclose(loaded.p_target_vertex, cache.p_target_vertex)


def test_polydata_with_point_data_arrays_adds_and_replaces_arrays() -> None:
    polydata = polydata_from_triangles(
        np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        np.asarray([[0, 1, 2]], dtype=np.int64),
    )

    with_prob = polydata_with_point_data_arrays(polydata, {"p_raw_2": np.asarray([0.1, 0.2, 0.3])})
    replaced = polydata_with_point_data_arrays(with_prob, {"p_raw_2": np.asarray([0.4, 0.5, 0.6])})

    array = replaced.GetPointData().GetArray("p_raw_2")
    assert array is not None
    np.testing.assert_allclose([array.GetValue(i) for i in range(array.GetNumberOfTuples())], [0.4, 0.5, 0.6])
    assert polydata.GetPointData().GetArray("p_raw_2") is None


def test_polydata_with_point_data_arrays_rejects_wrong_length() -> None:
    polydata = polydata_from_triangles(
        np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        np.asarray([[0, 1, 2]], dtype=np.int64),
    )

    with pytest.raises(ValueError, match="does not match point count"):
        polydata_with_point_data_arrays(polydata, {"bad": np.asarray([1.0, 2.0])})


def test_write_polydata_vtp_can_export_transformed_points(tmp_path: Path) -> None:
    vertices = np.asarray(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ],
        dtype=np.float64,
    )
    faces = np.asarray([[0, 1, 2]], dtype=np.int64)
    polydata = polydata_from_triangles(vertices, faces)
    matrix = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    offset = np.asarray([10.0, 20.0, 30.0], dtype=np.float64)

    path = tmp_path / "transformed.vtp"
    write_polydata_vtp(polydata, path, coordinate_transform=(matrix, offset))

    import vtk  # type: ignore

    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    out = reader.GetOutput()
    actual = np.asarray([out.GetPoint(i) for i in range(out.GetNumberOfPoints())], dtype=np.float64)
    np.testing.assert_allclose(actual, vertices @ matrix + offset)


def test_extract_membership_surface_returns_nonempty_polydata() -> None:
    p_target = np.zeros((8, 8, 8), dtype=np.float32)
    p_target[2:6, 2:6, 2:6] = 1.0

    polydata = extract_membership_surface(p_target, h_iso=0.5, iso_origin_mm=(10.0, 20.0, 30.0))

    assert polydata.GetNumberOfPoints() > 0
    assert polydata.GetNumberOfCells() > 0
    assert polydata.GetPointData().GetArray("p_target") is None
    first_point = polydata.GetPoint(0)
    assert first_point[0] >= 10.0
    assert first_point[1] >= 20.0
    assert first_point[2] >= 30.0


def test_write_scalar_image_vti_round_trips_grid(tmp_path: Path) -> None:
    grid = np.arange(24, dtype=np.float32).reshape((2, 3, 4))
    path = tmp_path / "field.vti"

    write_scalar_image_vti(
        path,
        grid,
        spacing=(0.5, 0.5, 0.5),
        origin=(10.0, 20.0, 30.0),
        scalar_name="p_region",
    )

    import vtk  # type: ignore

    reader = vtk.vtkXMLImageDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    image = reader.GetOutput()
    assert image.GetDimensions() == (2, 3, 4)
    np.testing.assert_allclose(image.GetSpacing(), (0.5, 0.5, 0.5))
    np.testing.assert_allclose(image.GetOrigin(), (10.0, 20.0, 30.0))
    scalars = image.GetPointData().GetArray("p_region")
    assert scalars is not None
    assert scalars.GetNumberOfTuples() == grid.size
    assert scalars.GetValue(0) == float(grid[0, 0, 0])
    assert scalars.GetValue(1) == float(grid[1, 0, 0])


def test_coordinate_transform_from_nrrd_header_uses_space_directions() -> None:
    transform, metadata = coordinate_transform_from_nrrd_header(
        {
            "space": "left-posterior-superior",
            "space directions": [[2.0, 0.0, 0.0], [0.0, -3.0, 0.0], [0.0, 0.0, 4.0]],
            "space origin": [10.0, 20.0, 30.0],
        },
        (2.0, 3.0, 4.0),
    )

    assert transform is not None
    matrix, origin = transform
    np.testing.assert_allclose(matrix, np.diag([1.0, -1.0, 1.0]))
    np.testing.assert_allclose(origin, [10.0, 20.0, 30.0])
    assert metadata["kind"] == "nrrd_physical_space"


def test_coordinate_transform_from_nrrd_header_without_space_directions_falls_back() -> None:
    transform, metadata = coordinate_transform_from_nrrd_header({"space": "scanner"}, (1.0, 1.0, 1.0))

    assert transform is None
    assert metadata == {
        "kind": "local_index_spacing",
        "space": "scanner",
        "reason": "missing_space_directions",
    }
