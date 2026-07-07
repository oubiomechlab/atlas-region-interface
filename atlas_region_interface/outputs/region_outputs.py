from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from atlas_region_interface.core.region_target import RegionTarget
from atlas_region_interface.core.surface_stats import summarize_adjacent_contact
from atlas_region_interface.core.vtk_export import write_polydata_vtp, write_scalar_image_vti


BACKGROUND_LABEL = 0
BACKGROUND_NAME = "Background"


@dataclass(frozen=True)
class RegionOutputPaths:
    surface: Path
    contact: Path
    metadata: Path
    membership_grid: Path


@dataclass(frozen=True)
class RegionOutputResult:
    manifest_row: dict[str, object]
    contact_rows: list[dict[str, object]]


def safe_region_name(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", name.strip())
    cleaned = cleaned.strip("._")
    return cleaned or "unnamed"


def region_output_paths(subject_dir: Path, target: RegionTarget) -> RegionOutputPaths:
    prefix = f"region_{int(target.primary_label):03d}_{safe_region_name(target.name)}"
    return RegionOutputPaths(
        surface=subject_dir / f"{prefix}_surface.vtp",
        contact=subject_dir / f"{prefix}_contact_area.csv",
        metadata=subject_dir / f"{prefix}_metadata.json",
        membership_grid=subject_dir / f"{prefix}_p_region.vti",
    )


def bbox_tuple(mins, maxs) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    return tuple((int(lo), int(hi)) for lo, hi in zip(mins, maxs))  # type: ignore[return-value]


def contact_rows(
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


def missing_manifest_row(subject_id: str, target: RegionTarget) -> dict[str, object]:
    return {
        "SubjectID": subject_id,
        "TargetLabel": int(target.primary_label),
        "TargetLabels": ",".join(str(label) for label in target.labels),
        "TargetName": target.name,
        "Status": "missing",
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
        "surface_file": paths.surface.name,
        "contact_area_file": paths.contact.name,
        "membership_grid_file": paths.membership_grid.name if write_membership_grid else None,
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
        "SurfaceFile": paths.surface.name,
        "ContactAreaFile": paths.contact.name,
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
) -> RegionOutputResult:
    write_polydata_vtp(surface_result.polydata, paths.surface)
    if write_membership_grid:
        write_scalar_image_vti(
            paths.membership_grid,
            surface_result.p_target,
            spacing=(h_iso, h_iso, h_iso),
            origin=surface_result.iso_origin,
            scalar_name="p_region",
        )

    rows = contact_rows(
        subject_id=subject_id,
        target=target,
        label_to_name=label_to_name,
        surface_result=surface_result,
        h_iso=h_iso,
        sigma_mm=sigma_mm,
        margin_mm=margin_mm,
        include_background=include_background,
    )
    pd.DataFrame(rows).to_csv(paths.contact, index=False)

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
        ),
        contact_rows=rows,
    )
