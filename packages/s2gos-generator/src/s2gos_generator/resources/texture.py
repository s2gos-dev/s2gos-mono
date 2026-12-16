"""Texture generation resource."""

import json
import logging
from typing import Optional

import numpy as np
import xarray as xr
from PIL import Image
from s2gos_utils.io.paths import expand_mapper
from upath import UPath

from ..core.frame import SceneFrame
from ..processors.terrain_texture import (
    TerrainMaterialGenerator,
    apply_region_materials,
    apply_ways,
    apply_ways_to_preview,
)


def _apply_spectral_matching(
    frame: SceneFrame,
    spectral_cfg,
    texture_2d: np.ndarray,
    landcover: UPath,
    sentinel2: UPath,
    base_index_map: dict[str, int],
) -> tuple[np.ndarray, Optional[UPath]]:
    """Re-texture landcover classes from Sentinel-2 and a material library.

    Clusters the reflectance of each configured landcover class and paints
    spectrally matched materials into ``texture_2d``. Writes a sidecar describing
    the new materials and their indices. Returns the texture and the sidecar
    path, or ``None`` when nothing matched.
    """
    from ..processors.spectral.diversify import (
        diversify_selection_texture,
        matched_materials_to_sidecar,
    )
    from ..processors.spectral.library import load_candidate_library

    cfg = spectral_cfg
    with xr.open_zarr(expand_mapper(sentinel2)) as ds:
        refl = ds["reflectance"].sel(band=list(cfg.bands)).values
    with xr.open_zarr(expand_mapper(landcover)) as ds:
        landcover_2d = ds[list(ds.data_vars)[0]].values

    library = load_candidate_library(cfg.material_library.upath, list(cfg.bands))
    texture_2d, material_defs, material_indices = diversify_selection_texture(
        texture_2d, landcover_2d, refl, cfg, base_index_map, library
    )

    if not material_indices:
        logging.info("Spectral matching: no clusters matched, texture unchanged")
        return texture_2d, None

    sidecar = matched_materials_to_sidecar(
        material_defs, material_indices, cfg.landcover_classes
    )
    sidecar_path = frame.data_dir / "matched_materials.json"
    with open(str(sidecar_path), "w") as f:
        json.dump(sidecar, f)
    logging.info(
        "Spectral matching: %d material(s), %d new, sidecar %s",
        len(material_indices),
        len(material_defs),
        sidecar_path,
    )
    return texture_2d, sidecar_path


def generate_texture(
    frame: SceneFrame,
    *,
    name: str,
    material_index_map: dict[str, int],
    material_regions: list,
    create_preview: bool,
    snow_cfg=None,
    spectral_cfg=None,
    texture_resolution_m: Optional[float] = None,
    landcover: UPath,
    dem: Optional[UPath] = None,
    sentinel2: Optional[UPath] = None,
    ways: Optional[UPath] = None,
) -> dict:
    """Paint the selection texture of one scene area.

    Layers, in paint order: landcover (with snow from ``dem`` when ``snow_cfg``
    is set), spectral matching when ``spectral_cfg`` is set, ``ways``, then
    ``material_regions``.

    Args:
        frame: Scene frame.
        name: File name stem, the textures are ``<name>_selection.png`` and
            ``<name>_preview.png``.
        material_index_map: ``{material name: texture index}``.
        material_regions: ``MaterialRegion``s painted over this area.
        create_preview: Also write an RGB preview.
        snow_cfg: ``SnowConfig``, or ``None`` for no snow.
        spectral_cfg: ``SpectralMatchingConfig``, or ``None`` for no matching.
        texture_resolution_m: Resolution the ways are painted at.
        landcover: Landcover zarr of this area.
        dem: DEM zarr of this area, for snow.
        sentinel2: Reflectance zarr, for spectral matching.
        ways: Ways sidecar.

    Returns:
        ``{"selection": PNG, "preview": PNG or None, "matched_materials": sidecar
        or None}``.
    """
    snow = {}
    if snow_cfg is not None:
        if dem is None:
            logging.warning("Seasonal snow requested but DEM not available")
        snow = {
            "dem_file_path": dem,
            "season_month": snow_cfg.season_month,
            "snow_material_index": snow_cfg.material_index,
            "snow_thermoprops": (
                snow_cfg.thermoprops.thermoprops_file if snow_cfg.thermoprops else None
            ),
            "random_seed": snow_cfg.random_seed,
        }

    selection_path, preview_path = (
        TerrainMaterialGenerator().generate_textures_from_file(
            landcover_file_path=landcover,
            output_dir=frame.textures_dir,
            base_name=name,
            create_preview=create_preview,
            coordinate_system=frame.coordinate_system,
            **snow,
        )
    )

    with Image.open(selection_path) as img:
        raw = np.array(img)
    texture_2d = raw[:, :, 0] if raw.ndim == 3 else raw.copy()
    dirty = False

    matched_materials = None
    if spectral_cfg is not None:
        if sentinel2 is None:
            logging.warning("Spectral matching enabled but Sentinel-2 data missing")
        else:
            snow_index = snow.get("snow_material_index")
            snow_mask = None if snow_index is None else texture_2d == snow_index
            texture_2d, matched_materials = _apply_spectral_matching(
                frame,
                spectral_cfg,
                texture_2d,
                landcover,
                sentinel2,
                material_index_map,
            )
            if snow_mask is not None:
                texture_2d[snow_mask] = snow_index
            dirty |= matched_materials is not None

    way_mask: Optional[np.ndarray] = None
    if ways is not None:
        from ..processors.ways import load_ways, way_polygons_by_material

        texture_2d, way_mask = apply_ways(
            texture_2d,
            landcover,
            way_polygons_by_material(load_ways(ways)),
            material_index_map,
            texture_resolution_m,
            name,
        )
        dirty |= way_mask is not None

    if material_regions:
        texture_2d, changed = apply_region_materials(
            texture_2d,
            landcover,
            material_regions,
            frame.coordinate_system,
            material_index_map,
            name,
        )
        dirty |= changed

    if dirty:
        Image.fromarray(texture_2d, mode="L").save(selection_path)

    if way_mask is not None and preview_path is not None:
        apply_ways_to_preview(preview_path, way_mask)

    logging.info("Texture: %s", selection_path)
    return {
        "selection": selection_path,
        "preview": preview_path,
        "matched_materials": matched_materials,
    }
