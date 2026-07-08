# Atlas Region Interface

Generic Python tools for reconstructing a smoothed surface from one
or more labels in a multi-label NRRD file and summarizing adjacent-label
interface information on that surface.

## Requirements

- Python >= 3.10
- Runtime dependencies: `numpy`, `pandas`, `pynrrd`, `vtk`
- Test dependency: `pytest`

`vtk` is used for VTP/VTI mesh and image-grid output, and can be the largest
dependency to install.

## Installation

Install runtime dependencies and the CLI:

```bash
pip install -e .
```

For local development with test dependencies:

```bash
pip install -e .[test]
```

For use from another repository during development:

```bash
pip install -e ../atlas-region-interface
```

## Basic Usage

Run directly on a label NRRD:

```bash
atlas-region-interface \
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
- `--no-write-combined-contact`: skip the combined interface-area CSV
  `contact_area.csv`; per-target CSV files are still written.

General:

- `-h`, `--help`: show the CLI help message.

## Outputs

Outputs are written under:

```text
output/<InputNrrdStem>/region_surface_membership/
  region_<ID>_<Name>_surface.vtp
  region_<ID>_<Name>_contact_area.csv
  region_<ID>_<Name>_metadata.json
  contact_area.csv
  manifest.csv
```

Interface-area CSV files currently keep the existing contact_area filenames for compatibility.

The surface VTP stores adjacent-region cell data:
`area_mm2`, `adjacent_label`, `adjacent_name`, `adjacent_probability`, and
`adjacent_probability_conditional`.

Debug/provenance outputs are written by default. Use `--no-write-metadata`,
`--no-write-manifest`, or `--no-write-combined-contact` to suppress those files.

## Conforming Interface Surfaces

The package also provides library functions for reconstructing label-partitioned
surface patches from vertex-level adjacent-label probabilities. This is useful
when a target surface should be split into conforming triangular patches by the
dominant adjacent label:

```python
from atlas_region_interface.conforming_surface.reconstruction import (
    reconstruct_conforming_argmax_patches_from_surface_probabilities,
)
```

This lower-level API expects surface vertices, triangular faces, face areas,
label IDs, and vertex-level label probabilities. It does not apply atlas-specific
label policies; callers should prepare any merged or filtered label probability
arrays before calling it.
