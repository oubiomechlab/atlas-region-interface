from __future__ import annotations

import csv
from pathlib import Path

import nrrd
import numpy as np

from atlas_region_interface.core.region_target import RegionTarget
from atlas_region_interface.conforming_surface.surface_stats import summarize_adjacent_contact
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
