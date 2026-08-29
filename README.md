# Atlas Region Interface

Generic Python tools for reconstructing a smoothed target-region surface from
one or more labels in a multi-label NRRD file, then splitting that surface into
conforming adjacent-label interface patches.

## Requirements

- Python >= 3.10
- uv >= 0.12, < 0.13 (recommended for a reproducible environment)
- Runtime dependencies: `numpy`, `pynrrd`, `scikit-image`, `scipy`, `vtk`
- Test dependency: `pytest`

`vtk` is used for VTP/VTI mesh and image-grid output, and can be the largest
dependency to install.

## Installation

Create the project environment from the committed lockfile, including test
dependencies:

```bash
uv sync --locked --extra test
```

Run the test suite in the locked environment:

```bash
uv run --locked --extra test pytest
```

The package remains installable with standard Python packaging tools when uv is
not available:

```bash
python -m pip install -e ".[test]"
```

For editable use from another uv-managed repository during development:

```bash
uv add --editable ../atlas-region-interface
```

Build the source distribution and wheel locally:

```bash
uv build
```

## Basic Usage

Run directly on a label NRRD from the locked environment:

```bash
uv run --locked atlas-region-interface \
  --nrrd path/to/input_labels.nrrd \
  --target-label 101 \
  --target-label 103 \
  --target-name target_region \
  --output-dir output
```

The NRRD stem is used as the output subject directory.

`--target-label` may be repeated; all labels are treated as one target mask
before surface reconstruction. Adjacent regions are reported by numeric label ID.
Use `--target-name` only to choose the output name for the target label set.

## Command-Line Options

Required input:

- `--nrrd PATH`: input multi-label NRRD file.
- `--target-label ID`: label ID to include in the target region. Repeat this
  option to merge multiple labels into one target mask before reconstruction.

Target naming:

- `--target-name NAME`: output name for the target label set. If omitted, a name
  is built from the selected label IDs, such as `label_101_label_103`.

Output location:

- `--output-dir DIR`: output root directory. Defaults to `output`. The input
  NRRD stem is used as the output ID below this directory.

Reconstruction parameters:

- `--margin-mm VALUE`: crop margin around the target region in millimeters.
  Defaults to `5.0`.
- `--h-iso VALUE`: isotropic grid spacing in millimeters for reconstruction.
  Defaults to `min(input spacing)`.
- `--sigma-mm VALUE`: Gaussian smoothing sigma in millimeters. Defaults to
  `min(input spacing)`. Use `0.0` to disable smoothing.
- `--include-background`: include image-internal label `0` as an adjacent-region
  candidate named `Background`. By default, label `0` is excluded.

Optional outputs:

- `--write-membership-grid`: write the target membership probability field as a
  VTI image grid for visualization.
- `--no-write-metadata`: skip per-target metadata JSON outputs.
- `--no-write-manifest`: skip `manifest.csv`.
- `--no-write-combined-interface`: skip the combined conforming interface-area
  CSV `interface_area.csv`; per-target interface CSV files are still written.
- `--write-cell-debug`: write centroid/cell-based debug outputs from the
  intermediate membership surface, including `contact_area.csv`.
- `--write-boundary-debug`: write interface boundary-edge VTP/CSV files for
  inspecting patch boundaries.
- `--no-write-combined-contact`: deprecated debug option. When
  `--write-cell-debug` is used, skip the combined cell-based `contact_area.csv`.

General:

- `-h`, `--help`: show the CLI help message.

## Outputs

Outputs are written under:

```text
output/<InputNrrdStem>/region_surface_membership/
  region_<ID>_<Name>_interface_surface.vtp
  region_<ID>_<Name>_interface_area.csv
  region_<ID>_<Name>_metadata.json
  interface_area.csv
  manifest.csv
```

The main interface-area CSVs are computed from conforming surface patches.
`contact_area_mm2` and `contact_ratio` therefore refer to the patch-partitioned
interface area, not the intermediate centroid/cell label assigned to each
original triangle.

The interface VTP stores adjacent-region cell data:
`area_mm2`, `adjacent_label`, `adjacent_name`, `adjacent_probability`, and
`adjacent_probability_conditional`, along with parent-face provenance arrays.

With `--write-cell-debug`, additional intermediate outputs are written:

```text
output/<InputNrrdStem>/region_surface_membership/
  region_<ID>_<Name>_surface.vtp
  region_<ID>_<Name>_contact_area.csv
  contact_area.csv
```

These debug files use centroid/cell-based adjacent-label assignment on the
unsplit membership surface.

With `--write-boundary-debug`, interface boundary-edge debug files are also
written:

```text
output/<InputNrrdStem>/region_surface_membership/
  region_<ID>_<Name>_interface_boundary_edges.vtp
  region_<ID>_<Name>_interface_boundary_edges.csv
```

## Python API

The CLI covers the standard NRRD-to-interface workflow. The package exposes the
target model, the NRRD workflow, and the lower-level conforming patch
reconstruction function from its top-level API:

```python
from atlas_region_interface import (
    RegionTarget,
    reconstruct_conforming_argmax_patches_from_surface_probabilities,
    reconstruct_nrrd_region_surfaces,
)
```

The lower-level conforming reconstruction API does not apply atlas-specific
label policies. Prepare any merged, filtered, or normalized label probability
arrays before calling it.
