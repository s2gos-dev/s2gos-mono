"""Way infrastructure resource: fetches OSM way (road and railway) data and saves a sidecar."""

import json
import logging

from upath import UPath

from ..core.frame import SceneFrame
from ..processors.ways import (
    fetch_osm_data,
    parse_ways,
    ways_to_sidecar,
)


def process_ways(frame: SceneFrame, *, ways_cfg, size_km: float) -> UPath:
    """Fetch or load way data, parse it to segments and save the sidecar JSON.

    Returns:
        Path to the ways sidecar, which holds no ways when none are in the AOI.
    """
    bbox_west, bbox_south, bbox_east, bbox_north = frame.aoi_polygon(size_km).bounds

    osm_data = fetch_osm_data(ways_cfg, bbox_south, bbox_west, bbox_north, bbox_east)
    parsed = parse_ways(
        osm_data, ways_cfg, frame.coordinate_system, frame.scene_bounds(size_km)
    )

    sidecar_path = frame.data_dir / "ways.json"
    with open(str(sidecar_path), "w") as f:
        json.dump(ways_to_sidecar(parsed), f)

    materials = sorted({w.material for w in parsed})
    logging.info(
        "Ways sidecar saved: %s (%d segments, %d materials: %s)",
        sidecar_path,
        len(parsed),
        len(materials),
        ", ".join(materials),
    )
    return sidecar_path
