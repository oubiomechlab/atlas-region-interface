from __future__ import annotations

import csv
from pathlib import Path

import nrrd
import numpy as np

from atlas_region_interface.core.geometry import (
    extract_6_neighbor_labels,
    triangle_cell_centers_and_areas,
)
from atlas_region_interface.core.membership import build_membership_fields, sample_field_trilinear
from atlas_region_interface.core.region_target import RegionTarget
from atlas_region_interface.conforming_surface.surface_stats import summarize_adjacent_contact
from atlas_region_interface.io.vtk_io import polydata_from_triangles
from atlas_region_interface.surface_reconstruction.annotation import assign_adjacent_labels_to_surface
from atlas_region_interface.surface_reconstruction.reconstruction import reconstruct_region_surface_from_labels
from atlas_region_interface.workflows.region_reconstruction import reconstruct_nrrd_region_surfaces


def _synthetic_multilabel_region() -> np.ndarray:
    data = np.full((8, 8, 8), 2, dtype=np.int16)
    data[2:5, 2:5, 2:5] = 1
    data[3:5, 2:5, 2:5] = 4
    data[5, 2:5, 2:5] = 3
    return data


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_region_target_merges_non_primary_labels() -> None:
    target = RegionTarget(
        name="combined_region",
        labels=(1, 4),
        label_names=("Region_A", "Region_B"),
    )

    assert target.primary_label == 1
    assert target.label_merge == ((4, 1),)


def test_reconstruct_region_surface_from_labels_treats_multiple_labels_as_one_target() -> None:
    data = _synthetic_multilabel_region()
    target = RegionTarget(
        name="combined_region",
        labels=(1, 4),
        label_names=("Region_A", "Region_B"),
    )

    result = reconstruct_region_surface_from_labels(
        data,
        target,
        spacing=(1.0, 1.0, 1.0),
        margin_mm=1.0,
        h_iso=1.0,
        sigma_mm=0.0,
        label_name_map={1: "Region_A", 2: "Tissue_B", 3: "Tissue_C", 4: "Region_B"},
    )

    assert result is not None
    assert result.p_target.ndim == 3
    assert result.candidate_labels == (1, 2, 3)
    assert 4 not in result.candidate_labels
    assert result.polydata.GetNumberOfCells() > 0

    adjacent_labels = {int(row["adjacent_label"]) for row in summarize_adjacent_contact(result.polydata)}
    assert adjacent_labels == {2, 3}


def test_extract_6_neighbor_labels_returns_face_neighbors_only() -> None:
    data = np.zeros((5, 5, 5), dtype=np.int16)
    data[2, 2, 2] = 10
    data[3, 2, 2] = 20
    data[2, 1, 2] = 30
    data[1, 1, 1] = 40

    assert extract_6_neighbor_labels(data, 10) == (20, 30)


def test_build_membership_fields_normalizes_candidate_labels() -> None:
    labels = np.zeros((5, 5, 5), dtype=np.int16)
    labels[:3, :, :] = 10
    labels[3:, :, :] = 20
    labels[0, 0, 0] = 99

    fields = build_membership_fields(labels, (10, 20), h_iso=1.0, sigma_mm=0.5)
    total = fields[10] + fields[20]

    candidate_support = total > 0
    np.testing.assert_allclose(total[candidate_support], 1.0, rtol=1e-6, atol=1e-6)
    assert fields[10][1, 2, 2] > fields[20][1, 2, 2]
    assert fields[20][4, 2, 2] > fields[10][4, 2, 2]


def test_sample_field_trilinear_interpolates_linear_field() -> None:
    field = np.zeros((3, 3, 3), dtype=np.float32)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                field[i, j, k] = i + 2 * j + 3 * k

    samples = sample_field_trilinear(
        field,
        np.asarray([[0.5, 0.5, 0.5], [1.0, 2.0, 1.0]], dtype=np.float64),
        iso_origin_mm=(0.0, 0.0, 0.0),
        h_iso=1.0,
    )

    np.testing.assert_allclose(samples, [3.0, 8.0])


def test_triangle_cell_centers_and_areas_for_single_triangle() -> None:
    polydata = polydata_from_triangles(
        np.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float64),
        np.asarray([[0, 1, 2]], dtype=np.int64),
    )

    centers, areas = triangle_cell_centers_and_areas(polydata)

    np.testing.assert_allclose(centers[0], [2.0 / 3.0, 1.0, 0.0])
    np.testing.assert_allclose(areas[0], 3.0)


def test_assign_adjacent_labels_to_surface_adds_cell_data_and_summary() -> None:
    polydata = polydata_from_triangles(
        np.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [3.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [3.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        ),
        np.asarray([[0, 1, 2], [3, 4, 5]], dtype=np.int64),
    )
    field20 = np.zeros((5, 2, 2), dtype=np.float32)
    field30 = np.zeros((5, 2, 2), dtype=np.float32)
    field20[:2, :, :] = 0.5
    field30[2:, :, :] = 0.5

    labeled = assign_adjacent_labels_to_surface(
        polydata,
        {20: field20, 30: field30},
        (20, 30),
        iso_origin_mm=(0.0, 0.0, 0.0),
        h_iso=1.0,
        label_name_map={20: "Region_20", 30: "Region_30"},
    )

    labels = labeled.GetCellData().GetArray("adjacent_label")
    names = labeled.GetCellData().GetAbstractArray("adjacent_name")
    areas = labeled.GetCellData().GetArray("area_mm2")
    probabilities = labeled.GetCellData().GetArray("adjacent_probability")
    conditional = labeled.GetCellData().GetArray("adjacent_probability_conditional")
    assert labels is not None
    assert names is not None
    assert areas is not None
    assert probabilities is not None
    assert conditional is not None
    assert [int(labels.GetValue(i)) for i in range(2)] == [20, 30]
    assert [names.GetValue(i) for i in range(2)] == ["Region_20", "Region_30"]
    np.testing.assert_allclose([areas.GetValue(0), areas.GetValue(1)], [0.5, 0.5])

    summary = summarize_adjacent_contact(labeled)
    assert [int(row["adjacent_label"]) for row in summary] == [20, 30]
    np.testing.assert_allclose([float(row["contact_area_mm2"]) for row in summary], [0.5, 0.5])
    np.testing.assert_allclose([float(row["contact_ratio"]) for row in summary], [0.5, 0.5])


def test_reconstruct_nrrd_region_surfaces_uses_nrrd_stem_as_output_id(tmp_path: Path) -> None:
    nrrd_path = tmp_path / "sample_labels.nrrd"
    nrrd.write(
        str(nrrd_path),
        _synthetic_multilabel_region(),
        header={"spacings": [1.0, 1.0, 1.0]},
    )

    manifest = reconstruct_nrrd_region_surfaces(
        nrrd_path,
        targets=[RegionTarget(name="combined_region", labels=(1, 4))],
        label_to_name={1: "Region_A", 2: "Tissue_B", 3: "Tissue_C", 4: "Region_B"},
        output_dir=tmp_path / "output",
        margin_mm=1.0,
        h_iso=1.0,
        sigma_mm=0.0,
        include_background=False,
        write_membership_grid=False,
    )

    assert manifest[0]["Status"] == "ok"
    subject_dir = tmp_path / "output" / "sample_labels" / "region_surface_membership"
    assert (subject_dir / "region_001_combined_region_interface_surface.vtp").exists()
    assert not (subject_dir / "region_001_combined_region_interface_boundary_edges.vtp").exists()
    assert not (subject_dir / "region_001_combined_region_interface_boundary_edges.csv").exists()
    assert not (subject_dir / "region_001_combined_region_surface.vtp").exists()
    assert not (subject_dir / "contact_area.csv").exists()
    interface = _read_csv_rows(subject_dir / "interface_area.csv")
    assert {int(row["adjacent_label"]) for row in interface} == {2, 3}
    assert "area_conforming_argmax_mm2" in interface[0]
    assert "area_membership_surface_mm2" in interface[0]


def test_reconstruct_nrrd_region_surfaces_writes_cell_debug_outputs_when_requested(tmp_path: Path) -> None:
    nrrd_path = tmp_path / "sample_labels.nrrd"
    nrrd.write(
        str(nrrd_path),
        _synthetic_multilabel_region(),
        header={"spacings": [1.0, 1.0, 1.0]},
    )

    reconstruct_nrrd_region_surfaces(
        nrrd_path,
        targets=[RegionTarget(name="combined_region", labels=(1, 4))],
        label_to_name={1: "Region_A", 2: "Tissue_B", 3: "Tissue_C", 4: "Region_B"},
        output_dir=tmp_path / "output",
        margin_mm=1.0,
        h_iso=1.0,
        sigma_mm=0.0,
        include_background=False,
        write_membership_grid=False,
        write_cell_debug=True,
    )

    subject_dir = tmp_path / "output" / "sample_labels" / "region_surface_membership"
    assert (subject_dir / "region_001_combined_region_surface.vtp").exists()
    contact = _read_csv_rows(subject_dir / "contact_area.csv")
    assert {int(row["adjacent_label"]) for row in contact} == {2, 3}


def test_reconstruct_nrrd_region_surfaces_writes_boundary_debug_outputs_when_requested(tmp_path: Path) -> None:
    nrrd_path = tmp_path / "sample_labels.nrrd"
    nrrd.write(
        str(nrrd_path),
        _synthetic_multilabel_region(),
        header={"spacings": [1.0, 1.0, 1.0]},
    )

    reconstruct_nrrd_region_surfaces(
        nrrd_path,
        targets=[RegionTarget(name="combined_region", labels=(1, 4))],
        label_to_name={1: "Region_A", 2: "Tissue_B", 3: "Tissue_C", 4: "Region_B"},
        output_dir=tmp_path / "output",
        margin_mm=1.0,
        h_iso=1.0,
        sigma_mm=0.0,
        include_background=False,
        write_boundary_debug=True,
    )

    subject_dir = tmp_path / "output" / "sample_labels" / "region_surface_membership"
    assert (subject_dir / "region_001_combined_region_interface_boundary_edges.vtp").exists()
    assert (subject_dir / "region_001_combined_region_interface_boundary_edges.csv").exists()


def test_reconstruct_nrrd_region_surfaces_can_include_background_neighbor(tmp_path: Path) -> None:
    data = np.zeros((8, 8, 8), dtype=np.int16)
    data[2:5, 2:5, 2:5] = 88
    data[5, 2:5, 2:5] = 73
    nrrd_path = tmp_path / "Synthetic_S1.nrrd"
    nrrd.write(str(nrrd_path), data, header={"spacings": [1.0, 1.0, 1.0]})

    manifest = reconstruct_nrrd_region_surfaces(
        nrrd_path,
        targets=[RegionTarget(name="Thalamus_L", labels=(88,))],
        output_dir=tmp_path / "output",
        margin_mm=1.0,
        h_iso=1.0,
        sigma_mm=0.0,
        include_background=True,
    )

    assert [row["Status"] for row in manifest] == ["ok"]
    out_dir = tmp_path / "output" / "Synthetic_S1" / "region_surface_membership"
    contact = _read_csv_rows(out_dir / "region_088_Thalamus_L_interface_area.csv")
    assert 0 in {int(row["adjacent_label"]) for row in contact}
    assert "Background" in {str(row["adjacent_name"]) for row in contact}
    assert (out_dir / "region_088_Thalamus_L_interface_surface.vtp").exists()
    assert not (out_dir / "region_088_Thalamus_L_surface.vtp").exists()
    assert not (out_dir / "region_088_Thalamus_L_surface_reconstruction_cache.npz").exists()
