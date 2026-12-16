"""Immutable scene frame shared by every resource."""

from dataclasses import dataclass

from s2gos_utils.coordinates import CoordinateSystem
from shapely.geometry import Polygon, box
from upath import UPath


@dataclass(frozen=True)
class SceneFrame:
    """Where the scene is and where its files go.

    Every resource receives the same frame. Sizes and resolutions are resource
    parameters, so the frame is identical for target, buffer and background.
    """

    scene_name: str
    center_lat: float
    center_lon: float
    output_dir: UPath
    data_dir: UPath
    meshes_dir: UPath
    textures_dir: UPath
    coordinate_system: CoordinateSystem

    @classmethod
    def from_config(cls, config) -> "SceneFrame":
        """Build the frame of a ``SceneGenConfig``."""
        return cls(
            scene_name=config.scene_name,
            center_lat=config.location.center_lat,
            center_lon=config.location.center_lon,
            output_dir=config.scene_output_dir.upath,
            data_dir=config.data_dir.upath,
            meshes_dir=config.meshes_dir.upath,
            textures_dir=config.textures_dir.upath,
            coordinate_system=CoordinateSystem(
                center_lat=config.location.center_lat,
                center_lon=config.location.center_lon,
            ),
        )

    @property
    def identity(self) -> dict:
        """The frame fields that shape resource outputs, for cache keys."""
        return {
            "scene_name": self.scene_name,
            "center_lat": self.center_lat,
            "center_lon": self.center_lon,
        }

    def aoi_polygon(self, size_km: float) -> Polygon:
        """Geographic (lon, lat) polygon of a square area centred on the scene."""
        return self.coordinate_system.create_scene_polygon(size_km)

    def scene_bounds(self, size_km: float) -> Polygon:
        """Scene-coordinate box of a square area centred on the scene."""
        half = size_km * 1000 / 2
        return box(-half, -half, half, half)
