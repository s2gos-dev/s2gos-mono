from typing import Optional

import numpy as np
import xarray as xr
from pyproj import Proj

from ...core.exceptions import RegridError


def cell_edges(size_m: float, resolution_m: float) -> np.ndarray:
    """Edges of the square cells tiling a scene area centred on the origin.

    The number of cells is ``size_m / resolution_m`` rounded, so the spacing is
    ``size_m / n``: the resolution adjusted so that whole cells tile the area.

    Args:
        size_m: Side length of the area in metres.
        resolution_m: Requested cell size in metres.

    Returns:
        ``n + 1`` ascending coordinates from ``-size_m / 2`` to ``size_m / 2``.
    """
    num_cells = max(int(round(size_m / resolution_m)), 1)
    return np.linspace(-size_m / 2.0, size_m / 2.0, num_cells + 1)


def regrid_to_projection(
    dataset: xr.Dataset,
    x: np.ndarray,
    y: np.ndarray,
    center_lat: float,
    center_lon: float,
    interpolation_method: str = "linear",
    fillna_value: Optional[float] = None,
    data_variable: Optional[str] = None,
) -> xr.Dataset:
    """Interpolate a lat/lon dataset onto scene coordinates.

    The scene coordinates are metres in an oblique mercator projection centred on
    ``center_lat``/``center_lon``.

    Args:
        dataset: Input xarray Dataset with lat/lon coordinates
        x: Ascending scene x coordinates to sample at, in metres
        y: Ascending scene y coordinates to sample at, in metres
        center_lat: Center latitude for projection
        center_lon: Center longitude for projection
        interpolation_method: Interpolation method ("linear", "nearest", etc.)
        fillna_value: Value to fill NaN values with (optional)
        data_variable: Specific data variable to process for fillna (optional)

    Returns:
        Regridded xarray Dataset with oblique mercator coordinates

    Raises:
        RegridError: If regridding operation fails
    """
    try:
        target_x = np.asarray(x, dtype=float)
        target_y = np.asarray(y, dtype=float)

        proj = Proj(
            f"+proj=omerc +lat_0={center_lat} +lonc={center_lon} +alpha=0 +gamma=0 +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m"
        )

        ds = dataset.copy()
        if "y" in ds.dims and "x" in ds.dims:
            ds = ds.rename({"y": "lat", "x": "lon"})

        ys, xs = np.meshgrid(target_y, target_x, indexing="ij")
        lons, lats = proj(xs.ravel(), ys.ravel(), inverse=True)
        lonlats = xr.Dataset(
            {
                "lon": (("y", "x"), lons.reshape(xs.shape)),
                "lat": (("y", "x"), lats.reshape(xs.shape)),
            }
        )

        ds_regridded = ds.interp(
            lonlats,
            method=interpolation_method,
            kwargs={"bounds_error": False, "fill_value": None},
        )
        ds_regridded = ds_regridded.assign_coords({"y": target_y, "x": target_x})

        if fillna_value is not None and data_variable is not None:
            ds_regridded[data_variable] = ds_regridded[data_variable].fillna(
                fillna_value
            )

        ds_regridded = ds_regridded.drop_vars(["lon", "lat"], errors="ignore")

        return ds_regridded

    except Exception as e:
        raise RegridError(
            "Failed to regrid dataset to the scene projection",
            "regridding",
            e,
        )
