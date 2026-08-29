#!/usr/bin/env python3
"""CLI for generic label-set region interface reconstruction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from atlas_region_interface.workflows.region_reconstruction import (
    reconstruct_nrrd_region_surfaces,
    resolve_region_targets,
)


DEFAULT_OUTPUT_DIR = Path("output")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct membership surfaces and adjacent-region interface areas for selected label-set regions.",
    )
    parser.add_argument(
        "--target-label",
        type=int,
        action="append",
        default=[],
        help="Label ID to include in one generic target region. May be repeated.",
    )
    parser.add_argument(
        "--target-name",
        default=None,
        help="Name for the generic --target-label label set.",
    )
    parser.add_argument("--nrrd", type=Path, required=True, help="Input label NRRD file")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Repository-local output root")
    parser.add_argument("--margin-mm", type=float, default=5.0, help="Crop margin in millimeters")
    parser.add_argument("--h-iso", type=float, default=None, help="Isotropic grid spacing in mm; default=min(input spacing)")
    parser.add_argument(
        "--sigma-mm",
        type=float,
        default=None,
        help="Gaussian sigma in millimeters; default=min(input spacing)",
    )
    parser.add_argument(
        "--include-background",
        action="store_true",
        help="Include image-internal label 0 as an adjacent candidate.",
    )
    parser.add_argument(
        "--write-membership-grid",
        action="store_true",
        help="Write the target membership probability field as VTI for visualization.",
    )
    parser.add_argument(
        "--no-write-metadata",
        dest="write_metadata",
        action="store_false",
        default=True,
        help="Skip per-target metadata JSON outputs.",
    )
    parser.add_argument(
        "--no-write-manifest",
        dest="write_manifest",
        action="store_false",
        default=True,
        help="Skip manifest.csv output.",
    )
    parser.add_argument(
        "--no-write-combined-interface",
        dest="write_combined_interface",
        action="store_false",
        default=True,
        help="Skip combined conforming interface-area CSV output (interface_area.csv).",
    )
    parser.add_argument(
        "--write-cell-debug",
        action="store_true",
        help="Write centroid/cell-based debug outputs, including the raw membership surface and contact_area.csv.",
    )
    parser.add_argument(
        "--write-boundary-debug",
        action="store_true",
        help="Write interface boundary-edge VTP/CSV debug outputs.",
    )
    parser.add_argument(
        "--no-write-combined-contact",
        dest="write_combined_contact",
        action="store_false",
        default=True,
        help="Deprecated debug option: when --write-cell-debug is used, skip combined cell contact_area.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    targets = resolve_region_targets(
        target_labels=args.target_label,
        target_name=args.target_name,
    )
    reconstruct_nrrd_region_surfaces(
        args.nrrd,
        targets=targets,
        output_dir=args.output_dir,
        margin_mm=args.margin_mm,
        h_iso=args.h_iso,
        sigma_mm=args.sigma_mm,
        include_background=args.include_background,
        write_membership_grid=args.write_membership_grid,
        write_metadata=args.write_metadata,
        write_manifest=args.write_manifest,
        write_combined_interface=args.write_combined_interface,
        write_cell_debug=args.write_cell_debug,
        write_boundary_debug=args.write_boundary_debug,
        write_combined_contact=args.write_combined_contact,
    )


if __name__ == "__main__":
    main()
