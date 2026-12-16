"""3D terrain mesh resources."""

import logging
from typing import Optional

import trimesh
import xarray as xr
from s2gos_utils.io.paths import expand_mapper
from upath import UPath

from ..core.frame import SceneFrame
from ..processors.terrain_mesh import MeshGenerator, TerraformOperation
from ..processors.terrain_mesh.surround import build_buffer_strips_mesh


def generate_target_mesh(
    frame: SceneFrame,
    *,
    size_km: float,
    refinement,
    handle_dem_nans: bool,
    ways_cfg=None,
    dem: UPath,
    ways: Optional[UPath] = None,
) -> UPath:
    """Mesh the target DEM, refined around ways when they are given.

    Args:
        frame: Scene frame.
        size_km: Target area side length, for the UV mapping.
        refinement: ``MeshRefinementConfig``, or ``None`` for a regular grid mesh.
        handle_dem_nans: How the mesher treats missing elevation.
        ways_cfg: ``WaysConfig`` holding the way terraforming thresholds.
        dem: Target DEM zarr.
        ways: Ways sidecar, terraformed into the mesh when refinement is on.

    Returns:
        Path to the target mesh PLY.
    """
    mesh_generator = MeshGenerator()
    mesh_path = frame.meshes_dir / f"{frame.scene_name}_terrain.ply"
    dem_data = xr.open_zarr(expand_mapper(dem))["elevation"]

    if refinement is not None and refinement.enabled:
        operations: list[TerraformOperation] = []
        if ways is not None:
            from ..processors.ways import build_way_terraform_operations, load_ways

            operations.extend(
                build_way_terraform_operations(
                    load_ways(ways),
                    dem_data,
                    transition_buffer_m=refinement.transition_buffer_m,
                    gradient_threshold=ways_cfg.mesh_gradient_threshold,
                    thin_way_skip_m=ways_cfg.mesh_thin_way_skip_m,
                )
            )

        if operations:
            logging.info(
                "Adaptive mesh refinement: %d operation(s), max_depth=%d",
                len(operations),
                refinement.max_depth,
            )
        else:
            logging.info(
                "Adaptive mesh refinement: decimation only (no feature operations)"
            )
        mesh = mesh_generator.adaptive_dem_to_mesh(
            dem_data, operations, refinement, handle_nans=handle_dem_nans
        )
    else:
        mesh = mesh_generator.dem_to_mesh(dem_data, handle_nans=handle_dem_nans)

    mesh = mesh_generator.add_uv_coordinates(mesh, size_km * 1000.0)
    mesh_generator.save_mesh(mesh, mesh_path)
    logging.info("Target mesh: %s", mesh_path)
    return mesh_path


def generate_buffer_mesh(
    frame: SceneFrame, *, handle_dem_nans: bool, dem: UPath, target_mesh: UPath
) -> UPath:
    """Build the buffer mesh as four strips around the target mesh.

    Returns:
        Path to the buffer mesh PLY.
    """
    dem_data = xr.open_zarr(expand_mapper(dem))["elevation"]
    with target_mesh.open("rb") as f:
        target_vertices = trimesh.load(f, file_type="ply", process=False).vertices

    mesh = build_buffer_strips_mesh(
        dem_data, target_vertices, handle_nans=handle_dem_nans
    )

    mesh_path = frame.meshes_dir / f"{frame.scene_name}_buffer_terrain.ply"
    MeshGenerator().save_mesh(mesh, mesh_path)
    return mesh_path
