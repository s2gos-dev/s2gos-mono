"""Scene description assembly resource."""

import json
import logging
from typing import Optional

import xarray as xr
from s2gos_utils.io.paths import expand_mapper, open_file
from upath import UPath

from ..core.frame import SceneFrame
from ..core.materials import landcover_material_to_index
from ..scene import create_s2gos_scene


def _dem_min_elevation(dem_file: UPath) -> float:
    """Lowest elevation of a DEM in meters."""
    with xr.open_zarr(expand_mapper(dem_file)) as dem:
        return float(dem["elevation"].min())


def create_scene_description(
    frame: SceneFrame,
    *,
    aoi_size_km: float,
    resolution_m: float,
    buffer_size_km: Optional[float] = None,
    background_size_km: Optional[float] = None,
    dem_name: Optional[str],
    landcover_name: Optional[str],
    material_config: dict,
    material_index_map: dict[str, int],
    material_libraries: list,
    atmosphere_cfg,
    target_dem: UPath,
    target_mesh: UPath,
    target_texture: dict,
    buffer_dem: Optional[UPath] = None,
    buffer_mesh: Optional[UPath] = None,
    buffer_texture: Optional[dict] = None,
    background_texture: Optional[dict] = None,
    hamster: Optional[dict] = None,
    user_assets: Optional[dict] = None,
    vegetation: Optional[dict] = None,
    buildings: Optional[dict] = None,
) -> UPath:
    """Assemble the scene description YAML from the outputs of the other resources.

    Args:
        frame: Scene frame.
        aoi_size_km: Target area side length.
        resolution_m: DEM resolution recorded in the scene.
        buffer_size_km: Buffer side length, when there is a buffer.
        background_size_km: Background side length, when there is a background.
        dem_name: DEM dataset name, for metadata.
        landcover_name: Landcover dataset name, for metadata.
        material_config: Materials config, as returned by
            ``MaterialConfigLoader.load_resolved_config``.
        material_index_map: ``{material name: texture index}`` used by the textures.
        material_libraries: Extra material definitions (XML scenes, regions).
        atmosphere_cfg: Atmosphere config, or ``None``.
        target_dem, target_mesh, target_texture: Target area outputs.
        buffer_dem, buffer_mesh, buffer_texture: Buffer area outputs.
        background_texture: Background texture output.
        hamster: ``{area: HAMSTER zarr}``.
        user_assets, vegetation, buildings: Object outputs, included as sidecars.

    Returns:
        Path to the scene description YAML.
    """
    logging.info("=== Creating Scene Description ===")

    root = frame.output_dir

    def rel(path: UPath) -> str:
        return str(path.relative_to(root))

    has_buffer = buffer_mesh is not None and buffer_texture is not None

    terrain_min_elevation = _dem_min_elevation(target_dem)
    if has_buffer and buffer_dem is not None:
        terrain_min_elevation = min(
            terrain_min_elevation, _dem_min_elevation(buffer_dem)
        )

    landcover_names = set(
        landcover_material_to_index(material_config["landcover_mapping"])
    )
    region_material_indices = {
        k: v for k, v in material_index_map.items() if k not in landcover_names
    }

    additional_material_libraries = list(material_libraries)
    if target_texture["matched_materials"] is not None:
        from ..processors.spectral.diversify import matched_materials_from_sidecar

        with open_file(target_texture["matched_materials"], "r") as f:
            matched = matched_materials_from_sidecar(json.load(f))
        if matched.get("materials"):
            additional_material_libraries.append(matched["materials"])
        region_material_indices.update(matched.get("material_indices", {}))

    include_files = [
        rel(output["objects"])
        for output in (user_assets, vegetation, buildings)
        if output is not None
    ]

    scene_description = create_s2gos_scene(
        scene_name=frame.scene_name,
        mesh_path=rel(target_mesh),
        texture_path=rel(target_texture["selection"]),
        center_lat=frame.center_lat,
        center_lon=frame.center_lon,
        aoi_size_km=aoi_size_km,
        resolution_m=resolution_m,
        buffer_mesh_path=rel(buffer_mesh) if has_buffer else None,
        buffer_texture_path=rel(buffer_texture["selection"]) if has_buffer else None,
        buffer_size_km=buffer_size_km if has_buffer else None,
        output_dir=root,
        background_selection_texture=(
            rel(background_texture["selection"]) if background_texture else None
        ),
        background_size_km=background_size_km if background_texture else None,
        dem_name=dem_name,
        landcover_name=landcover_name,
        material_config=material_config,
        landcover_mapping_overrides={},
        atmosphere_config=atmosphere_cfg,
        terrain_min_elevation=terrain_min_elevation,
        hamster_data_paths=hamster or None,
        additional_material_libraries=additional_material_libraries,
        region_material_indices=region_material_indices or None,
    )
    scene_description.include_files = include_files

    scene_description_file = root / f"{frame.scene_name}.yml"
    scene_description.save_yaml(scene_description_file)

    logging.info("=== Scene Generation Complete ===")
    logging.info(f"Scene description saved to: {scene_description_file}")
    if include_files:
        logging.info(f"  Include files: {include_files}")
    return scene_description_file
