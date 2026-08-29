from importlib.metadata import version as distribution_version

import atlas_region_interface


def test_top_level_public_api_and_version() -> None:
    assert atlas_region_interface.__version__ == distribution_version(
        "atlas-region-interface"
    )
    assert set(atlas_region_interface.__all__) == {
        "RegionTarget",
        "__version__",
        "reconstruct_conforming_argmax_patches_from_surface_probabilities",
        "reconstruct_nrrd_region_surfaces",
    }
    assert atlas_region_interface.RegionTarget.__name__ == "RegionTarget"
    assert callable(atlas_region_interface.reconstruct_nrrd_region_surfaces)
    assert callable(
        atlas_region_interface.reconstruct_conforming_argmax_patches_from_surface_probabilities
    )
