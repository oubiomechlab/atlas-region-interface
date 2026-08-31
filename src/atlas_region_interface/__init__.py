"""Public API for atlas-region-interface."""

from importlib.metadata import (
    PackageNotFoundError,
    version as distribution_version,
)

from atlas_region_interface.conforming_surface.reconstruction import (
    reconstruct_conforming_argmax_patches_from_surface_probabilities,
)
from atlas_region_interface.core.region_target import RegionTarget
from atlas_region_interface.workflows.region_reconstruction import (
    reconstruct_nrrd_region_surfaces,
)

try:
    __version__ = distribution_version("atlas-region-interface")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0+unknown"

__all__ = [
    "RegionTarget",
    "__version__",
    "reconstruct_conforming_argmax_patches_from_surface_probabilities",
    "reconstruct_nrrd_region_surfaces",
]
