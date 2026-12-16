from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from shapely.geometry.base import BaseGeometry


@dataclass(frozen=True)
class ResolvedExclusionZone:
    """An exclusion zone in scene coordinates."""

    source: str
    geometry: BaseGeometry
    excludes: frozenset[str]


def _to_scene(coord, coord_type, coordinate_system):
    if coord_type == "geographic":
        lon, lat = coord
        return coordinate_system.latlon_to_scene(lat, lon)
    return tuple(coord)


def _zone_geometry(zone, coordinate_system) -> BaseGeometry:
    from shapely.geometry import Point, Polygon, box

    from ..core.config import BoxGeometry, CircleGeometry, PolygonGeometry

    g = zone.geometry
    if isinstance(g, CircleGeometry):
        x, y = _to_scene(g.center, g.coord_type, coordinate_system)
        return Point(x, y).buffer(g.radius)
    if isinstance(g, BoxGeometry):
        x, y = _to_scene(g.center, g.coord_type, coordinate_system)
        hw, hh = g.width / 2, g.height / 2
        return box(x - hw, y - hh, x + hw, y + hh)
    if isinstance(g, PolygonGeometry):
        return Polygon(
            [_to_scene(c, g.coord_type, coordinate_system) for c in g.coordinates]
        )
    raise TypeError(f"Unknown geometry type for zone '{zone.zone_id}': {type(g)}")


def collect_exclusion_zones(config, target: str) -> list:
    """Every ``ExclusionZone`` in ``config`` that keeps ``target`` out.

    The ``exclusion_zone`` shorthand on ``user_assets`` and ``xml_scenes`` becomes
    an ordinary circle or box zone centred on the object.
    """
    from ..core.config import BoxGeometry, CircleGeometry, ExclusionZone

    def _object_zone(zone_id, center, coord_type, zone):
        if zone.radius is not None:
            geometry = CircleGeometry(
                center=center, coord_type=coord_type, radius=zone.radius
            )
        else:
            geometry = BoxGeometry(
                center=center,
                coord_type=coord_type,
                width=zone.size[0],
                height=zone.size[1],
            )
        return ExclusionZone(zone_id=zone_id, geometry=geometry, excludes=zone.excludes)

    zones = list(config.exclusion_zones)
    zones += [
        _object_zone(
            f"asset_{a.object_id}", a.coordinate, a.coord_type, a.exclusion_zone
        )
        for a in config.user_assets
        if a.exclusion_zone is not None
    ]
    zones += [
        _object_zone(
            f"xml_scene_{x.object_id_prefix or x.xml_path.upath.stem}",
            x.base_coordinate,
            x.coord_type,
            x.exclusion_zone,
        )
        for x in config.xml_scenes
        if x.exclusion_zone is not None
    ]
    return [z for z in zones if target in z.excludes]


def resolve_exclusion_zones(zones, coordinate_system) -> list[ResolvedExclusionZone]:
    """Turn ``ExclusionZone`` configs into scene-coordinate geometry.

    A zone that fails to convert is skipped with a warning.
    """
    result: list[ResolvedExclusionZone] = []
    for zone in zones:
        try:
            geometry = _zone_geometry(zone, coordinate_system)
        except Exception as e:
            logging.warning(
                "Failed to process exclusion zone '%s': %s", zone.zone_id, e
            )
            continue
        result.append(
            ResolvedExclusionZone(zone.zone_id, geometry, frozenset(zone.excludes))
        )
        logging.info("Processed exclusion zone '%s'", zone.zone_id)
    return result


def exclusion_mask(
    geoms: Sequence[BaseGeometry] | np.ndarray,
    zones: Iterable[ResolvedExclusionZone],
    *,
    label: str = "Exclusion",
) -> np.ndarray:
    """Boolean keep-mask: False where a geometry intersects any zone.

    ``intersects`` is boundary-safe (a point on a zone edge, or a footprint
    straddling it, is excluded). Empty inputs keep everything.
    """
    from shapely.strtree import STRtree

    geoms = np.asarray(geoms, dtype=object)
    zones = list(zones)
    keep = np.ones(len(geoms), dtype=bool)
    if len(geoms) == 0 or not zones:
        return keep

    tree = STRtree([z.geometry for z in zones])
    hit_idx, _ = tree.query(geoms, predicate="intersects")
    keep[hit_idx] = False

    excluded = int((~keep).sum())
    logging.info(
        "%s exclusion: kept %d, excluded %d (%.1f%%) across %d zone(s)",
        label,
        len(geoms) - excluded,
        excluded,
        100.0 * excluded / len(geoms),
        len(zones),
    )
    return keep
