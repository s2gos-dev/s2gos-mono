"""Building footprint resource — clips GPKG building footprints to the AOI,
extrudes each one to a height and places it on the DEM, and emits a YAML sidecar
referenced by the scene description. Footprints are merged into one mesh per material
(plus one roof mesh, if hipped roof) rather than emitted as individual objects.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import geopandas as gpd
import yaml
from s2gos_utils.io.paths import open_file
from s2gos_utils.io.resolver import resolver
from upath import UPath

from ..core.frame import SceneFrame
from ..processors.buildings import (
    build_meshes,
    footprints_to_sidecar,
    load_building_footprints,
    make_dem_elevation_sampler,
    select_tile_files,
)
from ..processors.buildings.meshing import _safe_name
from ..processors.exclusion import exclusion_mask, resolve_exclusion_zones


def process_buildings(
    frame: SceneFrame,
    *,
    buildings_cfg,
    building_tiles,
    size_km: float,
    exclusion_zones: list,
    dem: UPath,
) -> dict:
    """Clip GPKG footprints to the AOI, extrude each, and emit a YAML sidecar
    placed on top of the DEM. Footprints are grouped into one mesh per material
    (plus one roof mesh). When the building material is given as a {name: weight}
    mapping, each building is assigned one material by weighted random draw before
    grouping.

    Args:
        frame: Scene frame.
        buildings_cfg: ``BuildingsConfig``.
        building_tiles: Building tile source, resolved by the file resolver.
        size_km: Target area side length.
        exclusion_zones: ``ExclusionZone``s that keep buildings out.
        dem: Target DEM zarr, for building base elevations.

    Returns:
        ``{"objects": sidecar, "footprints": footprint sidecar, "meshes": [PLY, ...]}``,
        all empty when no building is placed.

    Raises:
        ValueError: If no building tile source is configured.
    """
    cfg = buildings_cfg
    if building_tiles is None:
        raise ValueError("Buildings are enabled but no building tile source is set")
    tile_dir = Path(str(resolver.resolve(building_tiles, strict=True)))

    bbox = frame.aoi_polygon(size_km).bounds

    file_paths = select_tile_files(tile_dir, bbox, cfg.index_csv)
    if not file_paths:
        logging.info("No building tiles overlap AOI")
        return _save_sidecars(frame, gpd.GeoDataFrame(geometry=[]), [], [])

    gdf = load_building_footprints(file_paths, cfg.layer_name, bbox)
    if gdf.empty:
        logging.info("No buildings found in AOI")
        return _save_sidecars(frame, gdf, [], [])

    gdf = frame.coordinate_system.geodataframe_to_scene_local(gdf)
    gdf = gdf[
        exclusion_mask(
            gdf.geometry.values,
            resolve_exclusion_zones(exclusion_zones, frame.coordinate_system),
            label="Building",
        )
    ]
    if gdf.empty:
        logging.info("All buildings fall inside exclusion zones")
        return _save_sidecars(frame, gdf, [], [])
    elev_fn = make_dem_elevation_sampler(dem)

    result = build_meshes(gdf, elev_fn, cfg)
    stats = result.stats
    if stats.total == 0:
        logging.info("No buildings extruded successfully")
        return _save_sidecars(frame, gdf.iloc[:0], [], [])

    objects: list[dict] = []
    meshes: list[UPath] = []
    for material_name, mesh in result.material_meshes.items():
        if result.single_material:
            ply_path = frame.meshes_dir / "buildings.ply"
            obj_id = cfg.object_id_prefix
        else:
            ply_path = frame.meshes_dir / f"buildings_{_safe_name(material_name)}.ply"
            obj_id = f"{cfg.object_id_prefix}_{_safe_name(material_name)}"
        mesh.export(str(ply_path))
        meshes.append(ply_path)
        objects.append(
            {
                "id": obj_id,
                "mesh": str(ply_path.relative_to(frame.output_dir)),
                "position": [0.0, 0.0, 0.0],
                "scale": 1.0,
                "rotation": [0.0, 0.0, 0.0],
                "material": material_name,
                "face_normals": True,
            }
        )

    if result.roof_mesh is not None:
        roof_safe = _safe_name(cfg.roof_material)
        roof_ply_path = frame.meshes_dir / f"roofs_{roof_safe}.ply"
        result.roof_mesh.export(str(roof_ply_path))
        meshes.append(roof_ply_path)
        objects.append(
            {
                "id": f"{cfg.object_id_prefix}_roof_{roof_safe}",
                "mesh": str(roof_ply_path.relative_to(frame.output_dir)),
                "position": [0.0, 0.0, 0.0],
                "scale": 1.0,
                "rotation": [0.0, 0.0, 0.0],
                "material": cfg.roof_material,
                "face_normals": True,
            }
        )

    counts = ", ".join(f"{n}={c}" for n, c in stats.per_material_counts.items())
    logging.info(
        "Buildings meshes saved: %d buildings (%s), %d pitched, %d flat-fallback, %d skipped",
        stats.total,
        counts,
        stats.pitched,
        stats.flat_fallback,
        stats.skipped,
    )

    return _save_sidecars(frame, gdf, objects, meshes)


def _save_sidecars(
    frame: SceneFrame, footprints: gpd.GeoDataFrame, objects: list, meshes: list
) -> dict:
    """Write the footprint and object sidecars and return the resource output."""
    frame.data_dir.mkdir(parents=True, exist_ok=True)

    footprints_path = frame.data_dir / "building_footprints.json"
    with open_file(footprints_path, "w") as f:
        json.dump(footprints_to_sidecar(footprints), f)
    logging.info("Saved building footprints sidecar: %s", footprints_path)

    sidecar_path = frame.data_dir / "buildings.yml"
    with open_file(sidecar_path, "w") as f:
        yaml.safe_dump(
            {"objects": objects},
            f,
            default_flow_style=False,
            indent=2,
        )

    return {"objects": sidecar_path, "footprints": footprints_path, "meshes": meshes}
