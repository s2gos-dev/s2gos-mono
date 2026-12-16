"""DEM (Digital Elevation Model) processing resource."""

import logging

from upath import UPath

from ..core.frame import SceneFrame
from ..processors.terrain_data import DEMProcessor


def process_dem(
    frame: SceneFrame,
    *,
    name: str,
    size_km: float,
    resolution_m: float,
    dataset,
    fillna_value: float,
    flatten_dem: bool,
) -> UPath:
    """Regrid the DEM onto a square area centred on the scene.

    Args:
        frame: Scene frame.
        name: File name stem of the output zarr.
        size_km: Side length of the area.
        resolution_m: Target grid resolution.
        dataset: DEM dataset config.
        fillna_value: Value for missing elevation.
        flatten_dem: Replace the DEM with a flat surface.

    Returns:
        Path to the DEM zarr.
    """
    output_path = frame.data_dir / f"{name}.zarr"
    DEMProcessor(dataset=dataset).generate_dem(
        aoi_polygon=frame.aoi_polygon(size_km),
        output_path=output_path,
        fillna_value=fillna_value,
        target_resolution_m=resolution_m,
        center_lat=frame.center_lat,
        center_lon=frame.center_lon,
        aoi_size_km=size_km,
        flatten_dem=flatten_dem,
    )
    logging.info("DEM: %s", output_path)
    return output_path
