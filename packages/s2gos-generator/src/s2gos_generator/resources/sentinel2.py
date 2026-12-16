"""Sentinel-2 reflectance resource for spectral matching."""

import logging

import xarray as xr
from odc.geo.xr import assign_crs
from s2gos_utils.io.paths import expand_mapper
from upath import UPath

from ..core.frame import SceneFrame


def process_sentinel2(
    frame: SceneFrame, *, spectral_cfg, size_km: float, landcover: UPath
) -> UPath:
    """Fetch Sentinel-2 reflectance onto the landcover grid.

    Returns:
        Path to the reflectance zarr.

    Raises:
        S2FetchError: If no usable acquisition is found.
    """
    from ..processors.spectral.sentinel2 import fetch_s2_reflectance

    with xr.open_zarr(expand_mapper(landcover)) as ds:
        lc = ds[list(ds.data_vars)[0]]
        grid_y = lc.coords["y"].values
        grid_x = lc.coords["x"].values

    cfg = spectral_cfg
    scene_crs_wkt = frame.coordinate_system.scene_crs.to_wkt()
    reflectance = fetch_s2_reflectance(
        acquisition_date=cfg.acquisition_date,
        search_window_days=cfg.search_window_days,
        bands=cfg.bands,
        max_cloud_cover=cfg.max_cloud_cover,
        stac_url=cfg.stac_url,
        scene_crs_wkt=scene_crs_wkt,
        grid_y=grid_y,
        grid_x=grid_x,
        aoi_polygon=frame.aoi_polygon(size_km),
        min_coverage=cfg.min_coverage,
        scl_exclude=cfg.scl_exclude,
        credential_id=cfg.credential_id,
    )

    cache_path = frame.data_dir / "sentinel2_reflectance.zarr"
    assign_crs(reflectance.to_dataset(name="reflectance"), crs=scene_crs_wkt).to_zarr(
        cache_path, mode="w"
    )
    logging.info("Sentinel-2 reflectance: %s", cache_path)
    return cache_path
