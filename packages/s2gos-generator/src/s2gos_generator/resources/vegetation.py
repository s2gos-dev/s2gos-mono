"""Vegetation placement resource."""

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import yaml
from s2gos_utils.io.paths import exists, open_file
from upath import UPath

from ..core.exceptions import DataNotFoundError
from ..core.frame import SceneFrame
from ..processors.exclusion import resolve_exclusion_zones
from ..processors.vegetation import (
    _filter_by_buildings,
    _filter_by_exclusion_zones,
    _filter_by_ways,
    _process_vegetation_with_shared_datasets,
    save_vegetation_collection_binary,
)


def process_vegetation(
    frame: SceneFrame,
    *,
    vegetation_cfg,
    exclusion_zones: list,
    landcover: UPath,
    dem: UPath,
    ways: Optional[UPath] = None,
    buildings: Optional[dict] = None,
) -> dict:
    """Place vegetation instances from the landcover classes.

    Args:
        frame: Scene frame.
        vegetation_cfg: ``VegetationPlacementConfig``.
        exclusion_zones: ``ExclusionZone``s that keep vegetation out.
        landcover: Target landcover zarr.
        dem: Target DEM zarr.
        ways: Ways sidecar, kept clear of vegetation.
        buildings: Buildings output, whose footprints are kept clear.

    Returns:
        ``{"objects": sidecar, "data_files": [npy, ...], "meshes": [PLY, ...]}``,
        all empty when nothing is placed.

    Raises:
        DataNotFoundError: If the landcover or DEM file is missing.
    """
    if not exists(landcover):
        raise DataNotFoundError(f"Landcover file not found: {landcover}")
    if not exists(dem):
        raise DataNotFoundError(f"DEM file not found: {dem}")

    vegetation_instances = _process_vegetation_with_shared_datasets(
        landcover, dem, vegetation_cfg
    )

    vegetation_instances = _filter_by_exclusion_zones(
        vegetation_instances,
        resolve_exclusion_zones(exclusion_zones, frame.coordinate_system),
    )

    if ways is not None:
        from ..processors.ways import load_ways

        vegetation_instances = _filter_by_ways(
            vegetation_instances,
            load_ways(ways),
            enabled=vegetation_cfg.way_exclusion.enabled,
            buffer_m=vegetation_cfg.way_exclusion.buffer_m,
        )

    if buildings is not None:
        from ..processors.buildings import footprints_from_sidecar

        with open_file(buildings["footprints"], "r") as f:
            footprints = footprints_from_sidecar(json.load(f))
        vegetation_instances = _filter_by_buildings(
            vegetation_instances,
            footprints,
            enabled=vegetation_cfg.building_exclusion.enabled,
            buffer_m=vegetation_cfg.building_exclusion.buffer_m,
        )

    objects, materials, data_files = _build_vegetation_objects(
        frame, vegetation_instances
    )

    sidecar_data = {"objects": objects}
    if materials:
        sidecar_data["materials"] = materials
    sidecar_path = frame.data_dir / "vegetation_objects.yml"
    frame.data_dir.mkdir(parents=True, exist_ok=True)
    with open_file(sidecar_path, "w") as f:
        yaml.dump(sidecar_data, f, default_flow_style=False, indent=2)
    logging.info(f"Saved vegetation objects sidecar: {sidecar_path}")

    meshes = sorted(
        {
            frame.output_dir / component["filename"]
            for obj in objects
            for component in obj.values()
            if isinstance(component, dict)
            and str(component.get("filename", "")).startswith("meshes/")
        },
        key=str,
    )
    return {"objects": sidecar_path, "data_files": data_files, "meshes": meshes}


def _build_vegetation_objects(
    frame: SceneFrame,
    vegetation_instances: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[UPath]]:
    """Group vegetation instances by species/asset, save .npy binaries, and build SD objects.

    Returns:
        SceneDescription-format object dicts (shapegroups + vegetation_collections),
        their namespaced materials, and the .npy files written.
    """
    from ..processors.xml_importer import create_tree_shapegroup

    species_groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for instance in vegetation_instances:
        species_name = instance.get("species", "unknown")
        asset_xml = instance.get("asset_xml", "tree.xml")
        key = (species_name, asset_xml)
        if key not in species_groups:
            species_groups[key] = []
        species_groups[key].append(instance)

    logging.info(f"Found {len(species_groups)} distinct vegetation species groups")

    objects: List[Dict[str, Any]] = []
    data_files: List[UPath] = []
    all_materials: Dict[str, Any] = {}  # namespaced materials for the sidecar

    for (species_name, asset_xml), instances in species_groups.items():
        asset_xml_path = asset_xml.upath
        asset_basename = asset_xml_path.stem

        binary_filename = f"{frame.scene_name}_{species_name}_{asset_basename}.npy"
        binary_path = frame.data_dir / binary_filename
        frame.data_dir.mkdir(parents=True, exist_ok=True)

        vegetation_metadata = save_vegetation_collection_binary(instances, binary_path)

        if vegetation_metadata["count"] == 0:
            continue
        data_files.append(binary_path)

        vegetation_shapegroup, vegetation_materials = create_tree_shapegroup(
            asset_xml_path, frame.output_dir
        )

        for mat_id, mat_def in vegetation_materials.items():
            namespaced_mat_id = f"{species_name}_{asset_basename}_{mat_id}"
            all_materials[namespaced_mat_id] = mat_def

        for component_key, component in vegetation_shapegroup.items():
            if isinstance(component, dict) and "bsdf" in component:
                original_mat_id = component["bsdf"]["id"]
                if original_mat_id.startswith("_mat_"):
                    raw_mat_id = original_mat_id[5:]
                    component["bsdf"]["id"] = (
                        f"_mat_{species_name}_{asset_basename}_{raw_mat_id}"
                    )

        species_shapegroup_id = f"vegetation_shapegroup_{species_name}_{asset_basename}"
        species_group_id = f"vegetation_group_{species_name}_{asset_basename}"
        vegetation_shapegroup["id"] = species_group_id

        shapegroup_obj = {
            "object_id": species_shapegroup_id,
            "type": "shapegroup",
            **vegetation_shapegroup,
        }

        # Relative data_file path from output_dir
        data_file_rel = str(binary_path.relative_to(frame.output_dir))

        vegetation_collection_obj = {
            "object_id": f"vegetation_collection_{species_name}_{asset_basename}",
            "type": "vegetation_collection",
            "shapegroup_ref": species_group_id,
            "data_file": data_file_rel,
            "count": len(instances),
            "collection_name": f"{species_name}_{asset_basename}",
        }

        objects.append(shapegroup_obj)
        objects.append(vegetation_collection_obj)

        logging.info(
            f"Built vegetation objects for {species_name}/{asset_basename}: "
            f"{vegetation_metadata['count']} instances → {binary_filename}"
        )

    return objects, all_materials, data_files
