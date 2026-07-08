"""Generic NRRD region interface reconstruction workflow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from atlas_region_interface.core.region_target import RegionTarget
from atlas_region_interface.io.nrrd_io import load_nrrd_file
from atlas_region_interface.outputs.region_outputs import (
    BACKGROUND_LABEL,
    BACKGROUND_NAME,
    missing_manifest_row,
    region_output_paths,
    write_region_target_outputs,
)
from atlas_region_interface.surface_reconstruction.reconstruction import reconstruct_region_surface_from_labels


def label_name_map(targets: list[RegionTarget], *, include_background: bool) -> dict[int, str]:
    names: dict[int, str] = {}
    for target in targets:
        for label, name in zip(target.labels, target.label_names):
            names[int(label)] = str(name)
        names.setdefault(int(target.primary_label), str(target.name))
    if include_background:
        names[BACKGROUND_LABEL] = BACKGROUND_NAME
    return names


def resolve_region_targets(
    *,
    target_labels: list[int],
    target_name: str | None,
) -> list[RegionTarget]:
    """Resolve CLI target-label options into generic region targets."""
    labels = tuple(dict.fromkeys(int(label) for label in target_labels))
    if not labels:
        raise ValueError("Specify at least one --target-label.")
    name = target_name or "_".join(f"label_{label}" for label in labels)
    return [
        RegionTarget(
            name=name,
            labels=labels,
            label_names=tuple(str(label) for label in labels),
        )
    ]


def reconstruct_nrrd_region_surfaces(
    nrrd_path: Path,
    *,
    targets: list[RegionTarget],
    label_to_name: dict[int, str] | None = None,
    output_dir: Path,
    margin_mm: float,
    h_iso: float | None,
    sigma_mm: float | None,
    include_background: bool,
    write_membership_grid: bool = False,
    write_metadata: bool = True,
    write_manifest: bool = True,
    write_combined_interface: bool = True,
    write_cell_debug: bool = False,
    write_boundary_debug: bool = False,
    write_combined_contact: bool = True,
) -> pd.DataFrame:
    data, spacing, resolved_nrrd_path = load_nrrd_file(nrrd_path)
    effective_subject_id = resolved_nrrd_path.stem
    effective_h_iso = float(h_iso) if h_iso is not None else float(min(spacing))
    effective_sigma_mm = float(sigma_mm) if sigma_mm is not None else float(min(spacing))

    subject_dir = output_dir / effective_subject_id / "region_surface_membership"
    subject_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    all_interface_rows: list[dict[str, object]] = []
    all_cell_contact_rows: list[dict[str, object]] = []
    working_data_by_merge: dict[tuple[tuple[int, int], ...], np.ndarray] = {}
    for target in targets:
        surface_result = reconstruct_region_surface_from_labels(
            data,
            target,
            spacing=spacing,
            margin_mm=margin_mm,
            h_iso=effective_h_iso,
            sigma_mm=effective_sigma_mm,
            label_name_map=label_to_name or label_name_map(targets, include_background=include_background),
            working_data_by_merge=working_data_by_merge,
            include_background=include_background,
        )
        paths = region_output_paths(subject_dir, target)

        if surface_result is None:
            rows.append(missing_manifest_row(effective_subject_id, target))
            continue

        output = write_region_target_outputs(
            subject_id=effective_subject_id,
            source_nrrd=resolved_nrrd_path,
            spacing=spacing,
            target=target,
            surface_result=surface_result,
            paths=paths,
            label_to_name=label_to_name or label_name_map(targets, include_background=include_background),
            h_iso=effective_h_iso,
            sigma_mm=effective_sigma_mm,
            margin_mm=margin_mm,
            include_background=include_background,
            write_metadata=write_metadata,
            write_membership_grid=write_membership_grid,
            write_cell_debug=write_cell_debug,
            write_boundary_debug=write_boundary_debug,
        )
        all_interface_rows.extend(output.interface_rows)
        all_cell_contact_rows.extend(output.cell_contact_rows)
        rows.append(output.manifest_row)

    manifest = pd.DataFrame(rows)
    manifest_path = subject_dir / "manifest.csv"
    if write_manifest:
        manifest.to_csv(manifest_path, index=False)
    if write_combined_interface and all_interface_rows:
        pd.DataFrame(all_interface_rows).to_csv(subject_dir / "interface_area.csv", index=False)
    if write_cell_debug and write_combined_contact and all_cell_contact_rows:
        pd.DataFrame(all_cell_contact_rows).to_csv(subject_dir / "contact_area.csv", index=False)
    print(f"{effective_subject_id}: reconstructed {len(manifest)} region rows")
    if write_manifest:
        print(f"{effective_subject_id}: wrote manifest -> {manifest_path}")
    return manifest
