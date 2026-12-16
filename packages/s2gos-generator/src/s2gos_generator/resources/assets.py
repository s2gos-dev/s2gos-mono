"""User asset processing resources."""

import logging

import yaml
from s2gos_utils.io.paths import open_file
from upath import UPath

from ..core.frame import SceneFrame


def process_user_assets(frame: SceneFrame, *, assets: list, dem: UPath) -> dict:
    """Place user assets (3D objects) on the terrain.

    Args:
        frame: Scene frame.
        assets: ``UserAssets`` from the config and from XML scenes.
        dem: Target DEM zarr, for asset elevations.

    Returns:
        ``{"objects": sidecar, "meshes": [PLY, ...]}``.
    """

    from s2gos_utils.io.paths import copy, mkdir

    processed_objects = []
    inline_materials = {}
    meshes = []

    objects_dir = frame.output_dir / "objects"
    mkdir(objects_dir)

    coords = frame.coordinate_system

    for asset in assets:
        try:
            if asset.coord_type == "geographic":
                lon, lat = asset.coordinate
                scene_x, scene_y = coords.latlon_to_scene(lat, lon)
                elevation = coords.query_height_from_dem(lat, lon, dem)
            else:
                scene_x, scene_y = asset.coordinate
                lat, lon = coords.scene_to_latlon(scene_x, scene_y)
                elevation = coords.query_height_from_dem(lat, lon, dem)

            final_z = elevation + asset.elevation_offset

            ply_filename = f"{asset.object_id}.ply"
            output_ply_path = objects_dir / ply_filename
            copy(asset.ply_path, output_ply_path)
            meshes.append(output_ply_path)

            object_data = {
                "id": asset.object_id,
                "mesh": f"objects/{ply_filename}",
                "position": [scene_x, scene_y, final_z],
                "scale": asset.scale,
                "rotation": [asset.rotation_x, asset.rotation_y, asset.rotation_z],
                "blender_fix": asset.blender_fix,
            }

            if asset.material:
                if isinstance(asset.material, dict):
                    mat_id = asset.get_inline_material_id()
                    inline_materials[mat_id] = asset.material
                    object_data["material"] = mat_id
                    logging.info(
                        f"Added inline material '{mat_id}' for object '{asset.object_id}'"
                    )
                else:
                    object_data["material"] = asset.material

            if asset.face_normals is not None:
                object_data["face_normals"] = asset.face_normals

            processed_objects.append(object_data)

        except Exception as e:
            raise RuntimeError(
                f"Failed to process user asset {asset.object_id}: {e}"
            ) from e

    logging.info(f"Processed {len(processed_objects)} user assets")
    if inline_materials:
        logging.info(f"Extracted {len(inline_materials)} inline material definitions")

    sidecar_data = {}
    if processed_objects:
        sidecar_data["objects"] = processed_objects
    if inline_materials:
        sidecar_data["materials"] = inline_materials

    sidecar_path = frame.data_dir / "user_assets.yml"
    frame.data_dir.mkdir(parents=True, exist_ok=True)

    with open_file(sidecar_path, "w") as f:
        yaml.dump(sidecar_data, f, default_flow_style=False, indent=2)
    logging.info(f"Saved user assets sidecar: {sidecar_path}")

    return {"objects": sidecar_path, "meshes": meshes}
