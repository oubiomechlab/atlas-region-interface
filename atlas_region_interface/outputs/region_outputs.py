from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from atlas_region_interface.conforming_surface.interface_probabilities import (
    interface_vertex_probabilities_from_cache,
)
from atlas_region_interface.conforming_surface.reconstruction import (
    reconstruct_conforming_argmax_patches_from_surface_probabilities,
)
from atlas_region_interface.core.region_target import RegionTarget
from atlas_region_interface.conforming_surface.surface_stats import summarize_adjacent_contact
from atlas_region_interface.io.vtk_io import write_polydata_vtp, write_scalar_image_vti
from atlas_region_interface.io.csv_io import write_dict_rows_csv


BACKGROUND_LABEL = 0
BACKGROUND_NAME = "Background"


@dataclass(frozen=True)
class RegionOutputPaths:
    interface_surface: Path
    interface_area: Path
    interface_boundary_csv: Path
    interface_boundary_vtp: Path
    membership_surface: Path
    cell_contact: Path
    metadata: Path
    membership_grid: Path


@dataclass(frozen=True)
class RegionOutputResult:
    manifest_row: dict[str, object]
    interface_rows: list[dict[str, object]]
    cell_contact_rows: list[dict[str, object]]


def safe_region_name(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", name.strip())
    cleaned = cleaned.strip("._")
    return cleaned or "unnamed"


def region_output_paths(subject_dir: Path, target: RegionTarget) -> RegionOutputPaths:
    prefix = f"region_{int(target.primary_label):03d}_{safe_region_name(target.name)}"
    return RegionOutputPaths(
        interface_surface=subject_dir / f"{prefix}_interface_surface.vtp",
        interface_area=subject_dir / f"{prefix}_interface_area.csv",
        interface_boundary_csv=subject_dir / f"{prefix}_interface_boundary_edges.csv",
        interface_boundary_vtp=subject_dir / f"{prefix}_interface_boundary_edges.vtp",
        membership_surface=subject_dir / f"{prefix}_surface.vtp",
        cell_contact=subject_dir / f"{prefix}_contact_area.csv",
        metadata=subject_dir / f"{prefix}_metadata.json",
        membership_grid=subject_dir / f"{prefix}_p_region.vti",
    )


def bbox_tuple(mins, maxs) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    return tuple((int(lo), int(hi)) for lo, hi in zip(mins, maxs))  # type: ignore[return-value]


def cell_contact_rows(
    *,
    subject_id: str,
    target: RegionTarget,
    label_to_name: dict[int, str],
    surface_result,
    h_iso: float,
    sigma_mm: float,
    margin_mm: float,
    include_background: bool,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for summary in summarize_adjacent_contact(surface_result.polydata):
        adjacent_label = int(summary["adjacent_label"])
        rows.append(
            {
                "subject_id": subject_id,
                "target_label": int(target.primary_label),
                "target_labels": ",".join(str(label) for label in target.labels),
                "target_name": target.name,
                "adjacent_label": adjacent_label,
                "adjacent_name": label_to_name.get(adjacent_label, str(adjacent_label)),
                "adjacent_is_background": adjacent_label == BACKGROUND_LABEL,
                "contact_area_mm2": float(summary["contact_area_mm2"]),
                "total_surface_area_mm2": float(summary["total_surface_area_mm2"]),
                "contact_ratio": float(summary["contact_ratio"]),
                "num_triangles": int(summary["num_triangles"]),
                "mean_adjacent_probability": float(summary["mean_adjacent_probability"]),
                "mean_adjacent_probability_conditional": float(
                    summary["mean_adjacent_probability_conditional"]
                ),
                "h_iso": h_iso,
                "sigma_mm": sigma_mm,
                "margin_mm": float(margin_mm),
                "neighbor_rule": "6-neighborhood",
                "include_background": bool(include_background),
            }
        )
    return rows


def interface_rows(
    *,
    subject_id: str,
    target: RegionTarget,
    label_to_name: dict[int, str],
    comparison_rows: list[dict[str, object]],
    total_surface_area_mm2: float,
    h_iso: float,
    sigma_mm: float,
    margin_mm: float,
    include_background: bool,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for comparison_row in comparison_rows:
        adjacent_label = int(comparison_row["adjacent_label"])
        row = {
            "subject_id": subject_id,
            "target_label": int(target.primary_label),
            "target_labels": ",".join(str(label) for label in target.labels),
            "target_name": target.name,
            "adjacent_label": adjacent_label,
            "adjacent_name": label_to_name.get(adjacent_label, str(adjacent_label)),
            "adjacent_is_background": adjacent_label == BACKGROUND_LABEL,
            "contact_area_mm2": float(comparison_row["area_conforming_argmax_mm2"]),
            "total_surface_area_mm2": float(total_surface_area_mm2),
            "contact_ratio": float(comparison_row["ratio_conforming_argmax"]),
            "num_patches": int(comparison_row["num_patches_conforming_argmax"]),
            "h_iso": h_iso,
            "sigma_mm": sigma_mm,
            "margin_mm": float(margin_mm),
            "neighbor_rule": "6-neighborhood",
            "include_background": bool(include_background),
        }
        row.update(comparison_row)
        rows.append(row)
    return rows


def missing_manifest_row(subject_id: str, target: RegionTarget) -> dict[str, object]:
    return {
        "SubjectID": subject_id,
        "TargetLabel": int(target.primary_label),
        "TargetLabels": ",".join(str(label) for label in target.labels),
        "TargetName": target.name,
        "Status": "missing",
        "InterfaceSurfaceFile": "",
        "InterfaceAreaFile": "",
        "InterfaceBoundaryEdgesFile": "",
        "InterfaceBoundaryEdgesCsvFile": "",
        "SurfaceFile": "",
        "ContactAreaFile": "",
        "MetadataFile": "",
    }


def metadata_payload(
    *,
    subject_id: str,
    source_nrrd: Path,
    spacing: tuple[float, float, float],
    target: RegionTarget,
    surface_result,
    paths: RegionOutputPaths,
    h_iso: float,
    sigma_mm: float,
    margin_mm: float,
    include_background: bool,
    write_membership_grid: bool,
    write_cell_debug: bool,
    write_boundary_debug: bool,
    interface_summary: dict[str, object],
) -> dict[str, object]:
    return {
        "subject_id": subject_id,
        "source_nrrd": str(source_nrrd),
        "spacing": tuple(float(v) for v in spacing),
        "target_label": int(target.primary_label),
        "target_labels": target.labels,
        "target_label_names": target.label_names,
        "target_name": target.name,
        "bbox_index": bbox_tuple(surface_result.bbox_min, surface_result.bbox_max),
        "bbox_crop_index": bbox_tuple(surface_result.crop_min, surface_result.crop_max),
        "iso_origin_mm": surface_result.iso_origin,
        "iso_shape": tuple(int(v) for v in surface_result.iso_shape),
        "h_iso": h_iso,
        "sigma_mm": sigma_mm,
        "margin_mm": float(margin_mm),
        "include_background": bool(include_background),
        "background_label": BACKGROUND_LABEL if include_background else None,
        "neighbor_rule": "6-neighborhood",
        "kernel": "gaussian",
        "kernel_cutoff": "3*sigma",
        "candidate_neighbor_labels": surface_result.neighbor_labels,
        "candidate_labels": surface_result.candidate_labels,
        "surface_level": 0.5,
        "interface_surface_file": paths.interface_surface.name,
        "interface_area_file": paths.interface_area.name,
        "interface_boundary_edges_csv_file": paths.interface_boundary_csv.name if write_boundary_debug else None,
        "interface_boundary_edges_vtp_file": paths.interface_boundary_vtp.name if write_boundary_debug else None,
        "membership_surface_file": paths.membership_surface.name if write_cell_debug else None,
        "cell_contact_area_file": paths.cell_contact.name if write_cell_debug else None,
        "membership_grid_file": paths.membership_grid.name if write_membership_grid else None,
        "interface_reconstruction": interface_summary,
        "cell_data": [
            "area_mm2",
            "adjacent_label",
            "adjacent_name",
            "adjacent_probability",
            "adjacent_probability_conditional",
        ],
    }


def ok_manifest_row(
    *,
    subject_id: str,
    spacing: tuple[float, float, float],
    target: RegionTarget,
    surface_result,
    paths: RegionOutputPaths,
    h_iso: float,
    sigma_mm: float,
    margin_mm: float,
    include_background: bool,
    write_metadata: bool,
    write_membership_grid: bool,
    write_cell_debug: bool,
    write_boundary_debug: bool,
) -> dict[str, object]:
    return {
        "SubjectID": subject_id,
        "TargetLabel": int(target.primary_label),
        "TargetLabels": ",".join(str(label) for label in target.labels),
        "TargetName": target.name,
        "Status": "ok",
        "Spacing": ",".join(f"{v:.6g}" for v in spacing),
        "HIso": h_iso,
        "SigmaMm": sigma_mm,
        "MarginMm": float(margin_mm),
        "IncludeBackground": bool(include_background),
        "CandidateNeighborLabels": ",".join(str(v) for v in surface_result.neighbor_labels),
        "CandidateLabels": ",".join(str(v) for v in surface_result.candidate_labels),
        "IsoShape": str(tuple(int(v) for v in surface_result.iso_shape)),
        "NumPoints": int(surface_result.polydata.GetNumberOfPoints()),
        "NumTriangles": int(surface_result.polydata.GetNumberOfCells()),
        "InterfaceSurfaceFile": paths.interface_surface.name,
        "InterfaceAreaFile": paths.interface_area.name,
        "InterfaceBoundaryEdgesFile": paths.interface_boundary_vtp.name if write_boundary_debug else "",
        "InterfaceBoundaryEdgesCsvFile": paths.interface_boundary_csv.name if write_boundary_debug else "",
        "SurfaceFile": paths.membership_surface.name if write_cell_debug else "",
        "ContactAreaFile": paths.cell_contact.name if write_cell_debug else "",
        "MetadataFile": paths.metadata.name if write_metadata else "",
        "MembershipGridFile": paths.membership_grid.name if write_membership_grid else "",
    }


def write_region_target_outputs(
    *,
    subject_id: str,
    source_nrrd: Path,
    spacing: tuple[float, float, float],
    target: RegionTarget,
    surface_result,
    paths: RegionOutputPaths,
    label_to_name: dict[int, str],
    h_iso: float,
    sigma_mm: float,
    margin_mm: float,
    include_background: bool,
    write_metadata: bool,
    write_membership_grid: bool,
    write_cell_debug: bool,
    write_boundary_debug: bool,
) -> RegionOutputResult:
    cell_rows = cell_contact_rows(
        subject_id=subject_id,
        target=target,
        label_to_name=label_to_name,
        surface_result=surface_result,
        h_iso=h_iso,
        sigma_mm=sigma_mm,
        margin_mm=margin_mm,
        include_background=include_background,
    )
    interface_probability = interface_vertex_probabilities_from_cache(
        surface_result.surface_cache,
        target_labels=target.labels,
        include_background=include_background,
    )
    (
        interface_polydata,
        boundary_polydata,
        interface_summary,
        comparison_rows,
        boundary_rows,
    ) = reconstruct_conforming_argmax_patches_from_surface_probabilities(
        vertices=surface_result.surface_cache.vertices,
        faces=surface_result.surface_cache.faces,
        face_area=surface_result.surface_cache.face_area,
        label_ids_analysis=interface_probability.label_ids,
        p_vertex_analysis=interface_probability.probabilities,
        face_adjacent_label_raw=surface_result.surface_cache.face_adjacent_label_raw,
        membership_surface_contact=cell_rows,
        label_name_map=label_to_name,
    )
    interface_summary = {
        **interface_summary,
        "excluded_labels": interface_probability.excluded_labels,
    }
    rows = interface_rows(
        subject_id=subject_id,
        target=target,
        label_to_name=label_to_name,
        comparison_rows=comparison_rows,
        total_surface_area_mm2=float(interface_summary["total_surface_area_conforming_argmax_mm2"]),
        h_iso=h_iso,
        sigma_mm=sigma_mm,
        margin_mm=margin_mm,
        include_background=include_background,
    )

    write_polydata_vtp(interface_polydata, paths.interface_surface)
    if write_boundary_debug:
        write_polydata_vtp(boundary_polydata, paths.interface_boundary_vtp)
        write_dict_rows_csv(paths.interface_boundary_csv, boundary_rows)
    write_dict_rows_csv(paths.interface_area, rows)

    if write_cell_debug:
        write_polydata_vtp(surface_result.polydata, paths.membership_surface)
    if write_membership_grid:
        write_scalar_image_vti(
            paths.membership_grid,
            surface_result.p_target,
            spacing=(h_iso, h_iso, h_iso),
            origin=surface_result.iso_origin,
            scalar_name="p_region",
        )
    if write_cell_debug:
        write_dict_rows_csv(paths.cell_contact, cell_rows)

    if write_metadata:
        with paths.metadata.open("w", encoding="utf-8") as f:
            json.dump(
                metadata_payload(
                    subject_id=subject_id,
                    source_nrrd=source_nrrd,
                    spacing=spacing,
                    target=target,
                    surface_result=surface_result,
                    paths=paths,
                    h_iso=h_iso,
                    sigma_mm=sigma_mm,
                    margin_mm=margin_mm,
                    include_background=include_background,
                    write_membership_grid=write_membership_grid,
                    write_cell_debug=write_cell_debug,
                    write_boundary_debug=write_boundary_debug,
                    interface_summary=interface_summary,
                ),
                f,
                ensure_ascii=False,
                indent=2,
            )

    return RegionOutputResult(
        manifest_row=ok_manifest_row(
            subject_id=subject_id,
            spacing=spacing,
            target=target,
            surface_result=surface_result,
            paths=paths,
            h_iso=h_iso,
            sigma_mm=sigma_mm,
            margin_mm=margin_mm,
            include_background=include_background,
            write_metadata=write_metadata,
            write_membership_grid=write_membership_grid,
            write_cell_debug=write_cell_debug,
            write_boundary_debug=write_boundary_debug,
        ),
        interface_rows=rows,
        cell_contact_rows=cell_rows,
    )
