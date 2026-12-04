import numpy as np
import pytest
import trimesh
import xarray as xr

from s2gos_generator.processors.terrain_mesh import MeshGenerator
from s2gos_generator.processors.terrain_mesh.builder import grid_faces
from s2gos_generator.processors.terrain_mesh.surround import build_buffer_strips_mesh


@pytest.fixture
def generator():
    return MeshGenerator()


@pytest.fixture
def clean_3x3_dem():
    elevation = np.ones((3, 3), dtype=float)
    return xr.DataArray(
        elevation,
        dims=["y", "x"],
        coords={"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 2.0]},
    )


def test_grid_faces_minimal_2x2():
    np.testing.assert_array_equal(grid_faces(2, 2), [[0, 1, 3], [0, 3, 2]])


class TestDemToMesh:
    def test_clean_3x3_dem_vertex_and_face_count(self, generator, clean_3x3_dem):
        mesh = generator.dem_to_mesh(clean_3x3_dem)
        assert len(mesh.vertices) == 9
        assert len(mesh.faces) == 8

    def test_nan_removes_affected_faces_and_vertices(self, generator):
        elevation = np.ones((3, 3), dtype=float)
        elevation[0, 0] = np.nan
        da = xr.DataArray(
            elevation,
            dims=["y", "x"],
            coords={"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 2.0]},
        )
        mesh = generator.dem_to_mesh(da)
        assert len(mesh.faces) == 6
        assert len(mesh.vertices) == 8

    def test_raises_on_bad_dims(self, generator):
        elevation = np.ones((3, 3), dtype=float)
        da = xr.DataArray(elevation, dims=["row", "col"])
        with pytest.raises(ValueError):
            generator.dem_to_mesh(da)

    def test_lon_lat_dims_accepted(self, generator):
        elevation = np.ones((3, 3), dtype=float)
        da = xr.DataArray(
            elevation,
            dims=["lat", "lon"],
            coords={"lon": [0.0, 1.0, 2.0], "lat": [0.0, 1.0, 2.0]},
        )
        mesh = generator.dem_to_mesh(da)
        assert isinstance(mesh, trimesh.Trimesh)


def test_buffer_strips_fill_the_ring_and_join_the_target(generator):
    bx = np.arange(-600.0, 601.0, 30.0)
    buffer_dem = xr.DataArray(
        np.sin(bx[:, None] / 97.0) * 40.0 + np.cos(bx[None, :] / 61.0) * 25.0,
        dims=["y", "x"],
        coords={"x": bx, "y": bx[::-1]},
    )
    tx = np.arange(-200.0, 201.0, 20.0)
    target_dem = xr.DataArray(
        np.random.default_rng(0).uniform(0.0, 100.0, (len(tx), len(tx))),
        dims=["y", "x"],
        coords={"x": tx, "y": tx},
    )
    target = generator.dem_to_mesh(target_dem)
    buffer = build_buffer_strips_mesh(buffer_dem, target.vertices)
    assert len(np.unique(buffer.vertices, axis=0)) == len(buffer.vertices)

    flat = trimesh.Trimesh(buffer.vertices * [1, 1, 0], buffer.faces, process=False)
    assert flat.area == pytest.approx((bx[-1] - bx[0]) ** 2 - (tx[-1] - tx[0]) ** 2)
    assert np.all(buffer.face_normals[:, 2] > 0)

    joined = trimesh.util.concatenate([target, buffer])
    joined.merge_vertices(merge_tex=True, merge_norm=True)
    edges, counts = np.unique(joined.edges_sorted, axis=0, return_counts=True)
    open_vertices = joined.vertices[np.unique(edges[counts == 1])]
    assert np.allclose(np.abs(open_vertices[:, :2]).max(axis=1), 600.0)
