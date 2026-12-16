"""Scene generation pipeline with automatic dependency management."""

import logging
from pathlib import Path
from typing import Dict, List, Optional

from s2gos_utils.io.paths import mkdir
from s2gos_utils.scene import SceneDescription

from .cache import DAGExecutor
from .config import SceneGenConfig
from .frame import SceneFrame
from .resource_registry import ResourceRegistry


class SceneGenerationPipeline:
    """Scene generation pipeline with automatic dependency resolution.

    This is the only place that reads the
    [SceneGenConfig][s2gos_generator.core.config.scene.SceneGenConfig]: it binds
    each resource's parameters from it and wires the resources together.
    Resources are registered on ``registry`` and can be replaced or added there
    after :meth:`initialize`.
    """

    def __init__(self, config: SceneGenConfig):
        """Initialize the scene generation pipeline.

        Args:
            config: Scene generation configuration
        """
        self.config = config
        self.xml_assets = []
        self.xml_material_libraries = []
        self.registry = ResourceRegistry()
        self.executor = DAGExecutor(self.registry)
        self._initialized = False

    def initialize(self):
        """Initialize the pipeline - call this before using the pipeline."""
        if self._initialized:
            return

        self._process_xml_scenes()
        self._register_resources()
        self._setup_output_directories()
        logging.info(
            "Registered %d resources: %s",
            len(self.registry.resources),
            ", ".join(self.registry.get_execution_order()),
        )

        self._initialized = True
        logging.info(f"Pipeline initialized for scene '{self.config.scene_name}'")

    def _register_resources(self):
        """Register every resource the config asks for, with its params and inputs."""
        from s2gos_utils.scene.materials import MaterialConfigLoader

        from .materials import build_material_index_map
        from ..processors.buildings.footprints import SIDECAR_VERSION
        from ..processors.exclusion import collect_exclusion_zones
        from ..processors.terrain_data.dem import REGRID_MARGIN_DEG
        from ..resources.assets import process_user_assets
        from ..resources.buildings import process_buildings
        from ..resources.dem import process_dem
        from ..resources.hamster import process_hamster_data
        from ..resources.landcover import process_landcover
        from ..resources.mesh import generate_buffer_mesh, generate_target_mesh
        from ..resources.scene import create_scene_description
        from ..resources.sentinel2 import process_sentinel2
        from ..resources.texture import generate_texture
        from ..resources.vegetation import process_vegetation
        from ..resources.ways import process_ways

        c = self.config
        scene = c.scene_name
        register = self.registry.register

        def registered(**inputs):
            return {k: v for k, v in inputs.items() if v in self.registry.resources}

        def suffix(area):
            return "" if area == "target" else f"_{area}"

        def regions(area):
            return [r for r in c.material_regions if area in r.applies_to]

        ways_cfg = c.ways if c.ways is not None and c.ways.enabled else None
        aoi_km = c.location.aoi_size_km
        material_config = MaterialConfigLoader(
            c.data_sources.material_config_path.upath
        ).load_resolved_config()
        material_index_map = build_material_index_map(
            material_config["landcover_mapping"], c.material_regions, ways_cfg
        )
        dem_params = dict(
            dataset=c.data_sources.dem,
            fillna_value=c.processing.dem_fillna_value,
            flatten_dem=c.processing.flatten_dem,
        )
        texture_params = dict(
            material_index_map=material_index_map,
            create_preview=c.processing.generate_texture_preview,
        )
        areas = {"target": (aoi_km, c.landcover_resolution_m)}
        if c.buffer is not None:
            areas["buffer"] = (c.buffer.size_km, c.buffer.resolution_m)
        if c.background is not None:
            areas["background"] = (c.background.size_km, c.background.resolution_m)

        register(
            "target_dem",
            process_dem,
            params=dict(
                name=f"dem_{scene}_{c.dem_resolution_m}m",
                size_km=aoi_km,
                resolution_m=c.dem_resolution_m,
                **dem_params,
            ),
            version=str(REGRID_MARGIN_DEG),
        )
        for area, (size_km, resolution_m) in areas.items():
            register(
                f"{area}_landcover",
                process_landcover,
                params=dict(
                    name=f"landcover{suffix(area)}_{scene}_{resolution_m}m",
                    size_km=size_km,
                    resolution_m=resolution_m,
                    dataset=c.data_sources.landcover,
                ),
            )

        if ways_cfg is not None:
            register(
                "target_ways",
                process_ways,
                params=dict(ways_cfg=ways_cfg, size_km=aoi_km),
            )

        if c.buildings is not None and c.buildings.enabled:
            register(
                "target_buildings",
                process_buildings,
                params=dict(
                    buildings_cfg=c.buildings,
                    building_tiles=getattr(c.data_sources, "building_tiles", None),
                    size_km=aoi_km,
                    exclusion_zones=collect_exclusion_zones(c, "buildings"),
                ),
                inputs={"dem": "target_dem"},
                version=str(SIDECAR_VERSION),
            )

        register(
            "target_mesh",
            generate_target_mesh,
            params=dict(
                size_km=aoi_km,
                refinement=c.mesh_refinement,
                handle_dem_nans=c.processing.handle_dem_nans,
                ways_cfg=ways_cfg,
            ),
            inputs=registered(dem="target_dem", ways="target_ways"),
        )

        if c.spectral_matching is not None:
            register(
                "target_sentinel2",
                process_sentinel2,
                params=dict(spectral_cfg=c.spectral_matching, size_km=aoi_km),
                inputs={"landcover": "target_landcover"},
            )

        register(
            "target_texture",
            generate_texture,
            params=dict(
                name=f"{scene}_{c.landcover_resolution_m}m",
                material_regions=regions("target"),
                snow_cfg=c.snow,
                spectral_cfg=c.spectral_matching,
                texture_resolution_m=c.texture_resolution_m,
                **texture_params,
            ),
            inputs=registered(
                landcover="target_landcover",
                dem="target_dem" if c.snow is not None else None,
                sentinel2="target_sentinel2",
                ways="target_ways",
            ),
        )

        if c.buffer is not None:
            register(
                "buffer_dem",
                process_dem,
                params=dict(
                    name=f"dem_buffer_{scene}_{c.buffer.resolution_m}m",
                    size_km=c.buffer.size_km,
                    resolution_m=c.buffer.resolution_m,
                    **dem_params,
                ),
                version=str(REGRID_MARGIN_DEG),
            )
            register(
                "buffer_mesh",
                generate_buffer_mesh,
                params=dict(handle_dem_nans=c.processing.handle_dem_nans),
                inputs={"dem": "buffer_dem", "target_mesh": "target_mesh"},
            )
            register(
                "buffer_texture",
                generate_texture,
                params=dict(
                    name=f"{scene}_buffer_{c.buffer.resolution_m}m",
                    material_regions=regions("buffer"),
                    snow_cfg=c.snow,
                    **texture_params,
                ),
                inputs=registered(
                    landcover="buffer_landcover",
                    dem="buffer_dem" if c.snow is not None else None,
                ),
            )

        if c.background is not None:
            register(
                "background_texture",
                generate_texture,
                params=dict(
                    name=f"{scene}_background_{c.background.resolution_m}m",
                    material_regions=regions("background"),
                    **texture_params,
                ),
                inputs={"landcover": "background_landcover"},
            )

        all_assets = self._get_all_assets()
        if all_assets:
            register(
                "user_assets",
                process_user_assets,
                params=dict(assets=all_assets),
                inputs={"dem": "target_dem"},
            )

        if c.hamster and c.hamster.enabled:
            register(
                "hamster_data",
                process_hamster_data,
                params=dict(hamster_cfg=c.hamster, areas=areas),
            )

        if c.vegetation_placement is not None and c.vegetation_placement.enabled:
            register(
                "target_vegetation",
                process_vegetation,
                params=dict(
                    vegetation_cfg=c.vegetation_placement,
                    exclusion_zones=collect_exclusion_zones(c, "vegetation"),
                ),
                inputs=registered(
                    landcover="target_landcover",
                    dem="target_dem",
                    ways="target_ways",
                    buildings="target_buildings",
                ),
            )

        material_libraries = list(self.xml_material_libraries)
        if c.region_material_defs:
            material_libraries.append(c.region_material_defs)
        register(
            "scene_description",
            create_scene_description,
            params=dict(
                aoi_size_km=aoi_km,
                resolution_m=c.dem_resolution_m,
                buffer_size_km=c.buffer.size_km if c.buffer is not None else None,
                background_size_km=(
                    c.background.size_km if c.background is not None else None
                ),
                dem_name=c.data_sources.dem.name,
                landcover_name=c.data_sources.landcover.name,
                material_config=material_config,
                material_index_map=material_index_map,
                material_libraries=material_libraries,
                atmosphere_cfg=c.atmosphere,
            ),
            inputs=registered(
                target_dem="target_dem",
                target_mesh="target_mesh",
                target_texture="target_texture",
                buffer_dem="buffer_dem",
                buffer_mesh="buffer_mesh",
                buffer_texture="buffer_texture",
                background_texture="background_texture",
                hamster="hamster_data",
                user_assets="user_assets",
                vegetation="target_vegetation",
                buildings="target_buildings",
            ),
        )

    def _get_all_assets(self):
        """Get combined list of config assets + XML assets without mutating config."""
        return list(self.config.user_assets) + list(self.xml_assets)

    def _process_xml_scenes(self) -> None:
        if not self.config.xml_scenes:
            return

        from .config import load_assets_from_xml

        for xml_scene_config in self.config.xml_scenes:
            # Generate meaningful prefix from XML filename if not specified
            object_id_prefix = xml_scene_config.object_id_prefix
            if object_id_prefix is None:
                xml_path = xml_scene_config.xml_path.upath
                object_id_prefix = xml_path.stem  # filename without extension

            assets, materials = load_assets_from_xml(
                xml_path=str(xml_scene_config.xml_path),
                base_coordinate=xml_scene_config.base_coordinate,
                coord_type=xml_scene_config.coord_type,
                object_id_prefix=object_id_prefix,
                elevation_offset=xml_scene_config.elevation_offset,
                scale=xml_scene_config.scale,
                fix_blender_coords=xml_scene_config.fix_blender_coords,
                rotation_x=xml_scene_config.rotation_x,
                rotation_y=xml_scene_config.rotation_y,
                rotation_z=xml_scene_config.rotation_z,
                material_mappings=xml_scene_config.material_mappings,
                validate_materials=xml_scene_config.validate_materials,
            )

            self.xml_assets.extend(assets)
            if materials:
                self.xml_material_libraries.append(materials)

    def _setup_output_directories(self) -> None:
        directories = [
            self.config.scene_output_dir,
            self.config.data_dir,
            self.config.meshes_dir,
            self.config.textures_dir,
        ]

        for directory in directories:
            mkdir(directory)

    def run(self, use_cache: bool = True) -> SceneDescription:
        """Execute the complete scene generation pipeline.

        Runs all resources registered from the
        [SceneGenConfig][s2gos_generator.core.config.scene.SceneGenConfig]
        and returns the resulting
        [SceneDescription][s2gos_utils.scene.description.SceneDescription].

        Args:
            use_cache: When ``True`` (default), skip resources whose cache
                key matches the stored manifest and whose output files all
                exist. Set to ``False`` to force a full rebuild.

        Returns:
            [SceneDescription][s2gos_utils.scene.description.SceneDescription]
            instance with complete scene configuration.
        """
        self.initialize()
        frame = SceneFrame.from_config(self.config)

        poly = frame.aoi_polygon(self.config.location.aoi_size_km)
        logging.info(
            "AOI polygon: %.1fkm × %.1fkm at (%.6f, %.6f)",
            self.config.location.aoi_size_km,
            self.config.location.aoi_size_km,
            frame.center_lat,
            frame.center_lon,
        )
        for i, (lon, lat) in enumerate(poly.exterior.coords[:-1]):
            logging.debug("  Corner %d: (%.6f, %.6f)", i + 1, lat, lon)

        try:
            results = self.executor.execute(frame, use_cache=use_cache)
        except Exception as e:
            logging.error(f"Pipeline failed: {e}")
            raise

        scene_description = SceneDescription.load_yaml(results["scene_description"])
        logging.info(f"Pipeline complete: {scene_description.name}")
        return scene_description

    def clear_cache(self) -> None:
        """Remove the on-disk cache for this scene.

        The next call to :meth:`run` will regenerate all cacheable resources
        from scratch.
        """
        from .cache import CacheManifest

        output_dir = self.config.scene_output_dir.upath
        CacheManifest(output_dir).clear()
        logging.info(f"Cache cleared for scene '{self.config.scene_name}'")

    @property
    def scene_name(self) -> str:
        """Get scene name from configuration."""
        return self.config.scene_name

    def get_resource_dependencies(self) -> Dict[str, List[str]]:
        """Get the current resource dependency graph.

        Returns:
            Dictionary mapping resource IDs to their dependencies
        """
        self.initialize()
        dependencies = {}

        for resource in self.registry.get_resource_list():
            dependencies[resource.id] = resource.dependencies or []

        return dependencies

    def visualize_dag(
        self, output_path: Optional[Path] = None, format: str = "png"
    ) -> Optional[Path]:
        """Render the pipeline dependency graph to an image file using Graphviz.

        Nodes are colour-coded by resource category (AOI, DEM, landcover,
        mesh, texture, etc.) and shaped by type (ellipse for AOIs, diamond for
        meshes, double-octagon for the final scene description).  The output
        file is written next to the scene output directory when ``output_path``
        is not supplied.

        Args:
            output_path: Destination path for the rendered image (without
                extension). Defaults to
                ``<scene_output_dir>/<scene_name>_dag``.
            format: Graphviz output format (e.g. ``"png"``, ``"svg"``).

        Returns:
            Path to the rendered file, or ``None`` if Graphviz is not
            installed or rendering fails.
        """
        try:
            import graphviz

            self.initialize()
            resources = self.registry.get_resource_list()

            if output_path is None:
                output_path = self.config.scene_output_dir / f"{self.scene_name}_dag"

            dot = graphviz.Digraph(
                comment=f"Scene Generation Pipeline - {self.scene_name}"
            )
            dot.attr(rankdir="TB")
            dot.attr("graph", bgcolor="white", fontname="Arial", fontsize="14")
            dot.attr("node", fontname="Arial", fontsize="12", style="filled")
            dot.attr("edge", fontname="Arial", fontsize="10")

            resource_colors = {
                "buffer_aoi": "#98FB98",
                "background_aoi": "#F0FFF0",
                "target_dem": "#87CEEB",
                "buffer_dem": "#B0E0E6",
                "target_landcover": "#DDA0DD",
                "buffer_landcover": "#E6E6FA",
                "background_landcover": "#F8F8FF",
                "target_mesh": "#FFB6C1",
                "buffer_mesh": "#FFC0CB",
                "target_texture": "#FFFFE0",
                "buffer_texture": "#FFFACD",
                "background_texture": "#FFFFF0",
                "user_assets": "#FFA07A",
                "hamster_data": "#20B2AA",
                "target_ways": "#A9A9A9",
                "target_buildings": "#C8A2C8",
                "scene_description": "#FF6347",
            }

            for resource in resources:
                color = resource_colors.get(resource.id, "#D3D3D3")

                if resource.id == "scene_description":
                    dot.node(
                        resource.id, resource.id, fillcolor=color, shape="doubleoctagon"
                    )
                elif "mesh" in resource.id or resource.id == "user_assets":
                    dot.node(resource.id, resource.id, fillcolor=color, shape="diamond")
                else:
                    dot.node(resource.id, resource.id, fillcolor=color, shape="box")

            for resource in resources:
                if resource.dependencies:
                    for dependency in resource.dependencies:
                        dot.edge(dependency, resource.id, color="black")

            legend_text = (
                f"Scene Generation Pipeline: {self.scene_name}\\n"
                f"Generated: {self.config.created_at.strftime('%Y-%m-%d %H:%M')}\\n"
                f"Shapes: ◊ Mesh, □ Array, ⬢ Final"
            )
            dot.attr(label=legend_text)
            dot.attr(labelloc="t")

            output_file = dot.render(str(output_path), format=format, cleanup=True)
            logging.info(f"Pipeline visualization saved to: {output_file}")
            return Path(output_file)

        except ImportError:
            logging.warning(
                "Pipeline visualization not available (graphviz not installed)"
            )
            return None
        except Exception as e:
            logging.warning(f"Could not create pipeline visualization: {e}")
            return None
