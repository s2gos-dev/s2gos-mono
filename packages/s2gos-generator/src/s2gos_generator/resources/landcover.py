"""Land cover processing resource."""

import logging

from upath import UPath

from ..core.frame import SceneFrame
from ..processors.terrain_data import LandCoverProcessor


def process_landcover(
    frame: SceneFrame,
    *,
    name: str,
    size_km: float,
    resolution_m: float,
    dataset,
) -> UPath:
    """Regrid the landcover onto a square area centred on the scene.

    Args:
        frame: Scene frame.
        name: File name stem of the output zarr.
        size_km: Side length of the area.
        resolution_m: Target grid resolution.
        dataset: Landcover dataset config.

    Returns:
        Path to the landcover zarr.
    """
    output_path = frame.data_dir / f"{name}.zarr"
    LandCoverProcessor(dataset=dataset).generate_landcover(
        aoi_polygon=frame.aoi_polygon(size_km),
        output_path=output_path,
        target_resolution_m=resolution_m,
        center_lat=frame.center_lat,
        center_lon=frame.center_lon,
        aoi_size_km=size_km,
    )
    logging.info("Landcover (%sm): %s", resolution_m, output_path)
    return output_path
