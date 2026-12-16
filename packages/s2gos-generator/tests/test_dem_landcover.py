from unittest.mock import MagicMock

import numpy as np
import pytest
import xarray as xr
from s2gos_utils.setting.paths import to_pathref
from upath import UPath

from s2gos_generator.dataset import Zarr
from s2gos_generator.processors.terrain_data import (
    DEMProcessor,
    LandCoverProcessor,
    cell_edges,
    regrid_to_projection,
)
from s2gos_generator.utils import create_aoi_polygon


@pytest.fixture
def frame(tmp_path):
    frame = MagicMock()
    frame.data_dir = tmp_path
    frame.meshes_dir = tmp_path
    frame.scene_name = "test_scene"
    frame.center_lat = 45.0
    frame.center_lon = 15.0
    return frame


class TestProcessDem:
    def test_writes_named_zarr(self, frame, monkeypatch):
        from s2gos_generator.resources.dem import process_dem

        mock_processor = MagicMock()
        monkeypatch.setattr(
            "s2gos_generator.resources.dem.DEMProcessor",
            MagicMock(return_value=mock_processor),
        )

        result = process_dem(
            frame,
            name="dem_buffer_s_30.0m",
            size_km=10.0,
            resolution_m=30.0,
            dataset=None,
            fillna_value=0.0,
            flatten_dem=False,
        )

        expected = frame.data_dir / "dem_buffer_s_30.0m.zarr"
        assert result == expected
        assert mock_processor.generate_dem.call_args.kwargs["output_path"] == expected


class TestProcessLandcover:
    def test_writes_named_zarr(self, frame, monkeypatch):
        from s2gos_generator.resources.landcover import process_landcover

        mock_processor = MagicMock()
        monkeypatch.setattr(
            "s2gos_generator.resources.landcover.LandCoverProcessor",
            MagicMock(return_value=mock_processor),
        )

        result = process_landcover(
            frame,
            name="landcover_s_30.0m",
            size_km=10.0,
            resolution_m=30.0,
            dataset=None,
        )

        expected = frame.data_dir / "landcover_s_30.0m.zarr"
        assert result == expected
        assert (
            mock_processor.generate_landcover.call_args.kwargs["output_path"]
            == expected
        )


class TestGenerateTargetMesh:
    def test_success_workflow(self, frame, tmp_path, monkeypatch):
        from s2gos_generator.resources.mesh import generate_target_mesh

        mock_generator = MagicMock()
        monkeypatch.setattr(
            "s2gos_generator.resources.mesh.MeshGenerator",
            MagicMock(return_value=mock_generator),
        )
        dem_dataset = MagicMock()
        elevation = object()
        dem_dataset.__getitem__.return_value = elevation
        mock_open_zarr = MagicMock(return_value=dem_dataset)
        monkeypatch.setattr(
            "s2gos_generator.resources.mesh.xr.open_zarr", mock_open_zarr
        )
        monkeypatch.setattr("s2gos_generator.resources.mesh.expand_mapper", lambda p: p)

        dem = tmp_path / "dem.zarr"
        result = generate_target_mesh(
            frame, size_km=10.0, refinement=None, handle_dem_nans="fill", dem=dem
        )
        expected = frame.meshes_dir / "test_scene_terrain.ply"

        assert result == expected
        mock_open_zarr.assert_called_once_with(dem)
        dem_dataset.__getitem__.assert_called_once_with("elevation")
        assert mock_generator.dem_to_mesh.call_args.args[0] is elevation
        mock_generator.add_uv_coordinates.assert_called_once()
        assert mock_generator.save_mesh.call_args.args[1] == expected


def test_regridded_dem_edges_match_unclipped_source(tmp_path):
    lat0, lon0, size_km = 43.7, 10.3, 5.0
    lat = np.arange(lat0 + 0.1, lat0 - 0.1, -1 / 3600)
    lon = np.arange(lon0 - 0.1, lon0 + 0.1, 1 / 3600)
    elevation = np.random.default_rng(0).uniform(0.0, 100.0, (len(lat), len(lon)))
    source = xr.Dataset(
        {"elevation": (("lat", "lon"), elevation)}, coords={"lat": lat, "lon": lon}
    )
    source.to_zarr(tmp_path / "src.zarr")

    processor = DEMProcessor(
        Zarr(name="dem", path=to_pathref(str(tmp_path / "src.zarr")))
    )
    dem = processor.generate_dem(
        create_aoi_polygon(lat0, lon0, size_km),
        UPath(tmp_path / "out.zarr"),
        fillna_value=None,
        target_resolution_m=30.0,
        center_lat=lat0,
        center_lon=lon0,
        aoi_size_km=size_km,
    )
    x = cell_edges(size_km * 1000.0, 30.0)
    expected = regrid_to_projection(source, x, x, lat0, lon0)

    np.testing.assert_array_equal(dem.x.values[[0, -1]], [-2500.0, 2500.0])
    np.testing.assert_allclose(dem["elevation"].values, expected["elevation"].values)


def test_dem_spans_the_area_edge_to_edge_and_landcover_tiles_it():
    """7 m does not divide 1 km, so both use 143 cells of 1000/143 m."""
    size_m, n = 1000.0, 143
    edges = cell_edges(size_m, 7.0)

    dem_x = DEMProcessor(MagicMock()).sample_coords(edges)
    landcover_x = LandCoverProcessor(MagicMock()).sample_coords(edges)

    np.testing.assert_array_equal(dem_x[[0, -1]], [-500.0, 500.0])
    np.testing.assert_allclose(np.diff(dem_x), size_m / n)
    np.testing.assert_allclose(
        landcover_x, -500.0 + (np.arange(n) + 0.5) * size_m / n, atol=1e-9
    )
