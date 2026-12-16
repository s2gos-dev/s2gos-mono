"""HAMSTER albedo data processing resources."""

import logging

import numpy as np
import xarray as xr
from s2gos_utils.io.paths import expand_mapper, mkdir, open_dataset
from upath import UPath

from ..core.frame import SceneFrame


def process_hamster_data(frame: SceneFrame, *, hamster_cfg, areas: dict) -> dict:
    """Clip HAMSTER albedo data to each scene area.

    Args:
        frame: Scene frame.
        hamster_cfg: ``HamsterConfig``.
        areas: ``{area name: (size_km, resolution_m)}`` for every area to clip.

    Returns:
        ``{area name: HAMSTER zarr}``.

    Raises:
        FileNotFoundError: If the HAMSTER file is missing.
        KeyError: If the variable is not in the HAMSTER file.
        ValueError: If the data doesn't cover an area.
    """
    hamster_path = hamster_cfg.data_path.upath
    if not hamster_path.exists():
        raise FileNotFoundError(f"HAMSTER data file not found: {hamster_path}")

    ds = open_dataset(hamster_path)

    if "lat" in ds.dims:
        ds = ds.sel(lat=slice(None, None, -1))

    if "lat" in ds.dims and "lon" in ds.dims:
        ds = ds.swap_dims({"lat": "latitude", "lon": "longitude"})

    var_name = hamster_cfg.variable_name
    if var_name not in ds.data_vars:
        raise KeyError(f"Variable '{var_name}' not found in HAMSTER dataset")

    albedo_data = ds[var_name]

    center_lat = frame.center_lat
    center_lon = frame.center_lon
    proj_string = f"+proj=omerc +lat_0={center_lat} +lonc={center_lon} +alpha=0 +gamma=0 +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m"

    albedo_data = albedo_data.transpose("wavelength", "latitude", "longitude")
    albedo_data = albedo_data.rio.set_spatial_dims(x_dim="longitude", y_dim="latitude")
    albedo_data = albedo_data.rio.write_crs("EPSG:4326")

    albedo_projected = albedo_data.rio.reproject(proj_string)

    correct_y_coords = np.flip(albedo_projected.y.values)
    albedo_data = albedo_projected.assign_coords(y=correct_y_coords)

    target_x, target_y = 0.0, 0.0

    logging.info(
        f"HAMSTER data projected using scene center ({center_lat:.6f}, {center_lon:.6f})"
    )
    logging.info(f"Target coordinates: ({target_x:.2f}, {target_y:.2f}) meters")
    logging.info(
        f"Data bounds: x=[{albedo_data.x.min().item():.0f}, {albedo_data.x.max().item():.0f}], y=[{albedo_data.y.min().item():.0f}, {albedo_data.y.max().item():.0f}]"
    )

    result_paths = {
        area: _crop_and_save_area(
            albedo_data,
            area,
            size_km,
            f"hamster_{frame.scene_name}_{area}_{resolution_m}m.zarr",
            frame.data_dir,
            var_name,
        )
        for area, (size_km, resolution_m) in areas.items()
    }

    logging.info(f"HAMSTER data processed for {len(result_paths)} areas")
    for area, path in result_paths.items():
        logging.info(f"  {area}: {path}")
    return result_paths


def _save_hamster_dataset(dataset: xr.Dataset, output_path: UPath) -> None:
    """Save HAMSTER dataset to zarr format."""
    mkdir(output_path.parent)
    dataset.to_zarr(expand_mapper(output_path), mode="w")


def _crop_and_save_area(
    albedo_data: xr.DataArray,
    area_name: str,
    size_km: float,
    filename: str,
    output_dir: UPath,
    var_name: str,
) -> UPath:
    """Crop HAMSTER data for specified area and save to file."""

    half_size_m = (size_km * 1000) / 2

    subset = albedo_data.sel(
        x=slice(-half_size_m, half_size_m), y=slice(-half_size_m, half_size_m)
    )

    if subset.sizes.get("x", 0) == 0 or subset.sizes.get("y", 0) == 0:
        raise ValueError(f"No HAMSTER coverage for {area_name} area ({size_km}km)")

    dataset = subset.to_dataset(name=var_name)
    output_path = output_dir / filename
    _save_hamster_dataset(dataset, output_path)

    actual_size = (subset.x.max().item() - subset.x.min().item()) / 1000
    logging.info(
        f"HAMSTER {area_name}: {actual_size:.1f}km x {actual_size:.1f}km, {subset.sizes}"
    )

    return output_path
