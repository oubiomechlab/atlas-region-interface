# Atlas Region Interface

Generic Python tools for reconstructing a smoothed surface from one
or more labels in a multi-label NRRD file and summarizing adjacent-label
interface information on that surface.

## Installation

For local development:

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
