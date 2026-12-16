"""Tests for the cached DAG executor: keys, stored outputs and invalidation."""

import json

import pytest
from s2gos_utils.coordinates import CoordinateSystem
from upath import UPath

from s2gos_generator.core.cache import (
    MANIFEST_VERSION,
    CacheManifest,
    DAGExecutor,
    decode_output,
    encode_output,
)
from s2gos_generator.core.frame import SceneFrame
from s2gos_generator.core.resource_registry import ResourceRegistry


@pytest.fixture
def frame(tmp_path):
    out = UPath(tmp_path / "scene")
    (out / "data").mkdir(parents=True)
    return SceneFrame(
        scene_name="s",
        center_lat=45.0,
        center_lon=15.0,
        output_dir=out,
        data_dir=out / "data",
        meshes_dir=out / "meshes",
        textures_dir=out / "textures",
        coordinate_system=CoordinateSystem(center_lat=45.0, center_lon=15.0),
    )


class Calls:
    """Resource functions that record which of them ran."""

    def __init__(self):
        self.ran = []

    def source(self, frame, *, value):
        self.ran.append("source")
        path = frame.data_dir / f"source_{value}.txt"
        path.write_text(str(value))
        return path

    def derived(self, frame, *, scale, source):
        self.ran.append("derived")
        path = frame.data_dir / "derived.txt"
        path.write_text(str(int(source.read_text()) * scale))
        return {"file": path, "scale": scale, "parts": [source, path]}

    def other(self, frame, *, value):
        self.ran.append("other")
        return value


def _registry(calls, value=1, scale=2) -> ResourceRegistry:
    r = ResourceRegistry()
    r.register("source", calls.source, params={"value": value})
    r.register(
        "derived", calls.derived, params={"scale": scale}, inputs={"source": "source"}
    )
    r.register("other", calls.other, params={"value": "x"})
    return r


class TestExecution:
    def test_inputs_and_params_reach_the_function(self, frame):
        calls = Calls()
        results = DAGExecutor(_registry(calls, value=3, scale=5)).execute(frame)
        assert results["derived"]["file"].read_text() == "15"
        assert results["derived"]["scale"] == 5
        assert results["other"] == "x"

    def test_failure_names_the_resource(self, frame):
        def boom(frame):
            raise ValueError("kaboom")

        r = ResourceRegistry()
        r.register("target_dem", boom)
        with pytest.raises(RuntimeError, match="target_dem"):
            DAGExecutor(r).execute(frame)


class TestCache:
    def test_second_run_is_all_hits_with_identical_outputs(self, frame):
        calls = Calls()
        first = DAGExecutor(_registry(calls)).execute(frame)
        calls.ran.clear()
        second = DAGExecutor(_registry(calls)).execute(frame)
        assert calls.ran == []
        assert second == first

    def test_param_change_reruns_resource_and_downstream_only(self, frame):
        calls = Calls()
        DAGExecutor(_registry(calls)).execute(frame)
        calls.ran.clear()
        DAGExecutor(_registry(calls, value=7)).execute(frame)
        assert calls.ran == ["source", "derived"]

        calls.ran.clear()
        DAGExecutor(_registry(calls, value=7, scale=3)).execute(frame)
        assert calls.ran == ["derived"]

    def test_replacing_the_function_invalidates(self, frame):
        calls = Calls()
        DAGExecutor(_registry(calls)).execute(frame)

        def replacement(frame, *, value):
            return "replaced"

        r = _registry(calls)
        r.register("other", replacement, params={"value": "x"})
        calls.ran.clear()
        results = DAGExecutor(r).execute(frame)
        assert results["other"] == "replaced"
        assert calls.ran == []

    def test_version_bump_invalidates(self, frame):
        calls = Calls()
        DAGExecutor(_registry(calls)).execute(frame)
        r = _registry(calls)
        r.get_resource("other").version = "2"
        calls.ran.clear()
        DAGExecutor(r).execute(frame)
        assert calls.ran == ["other"]

    def test_missing_output_file_is_a_miss(self, frame):
        calls = Calls()
        results = DAGExecutor(_registry(calls)).execute(frame)
        results["derived"]["file"].unlink()
        calls.ran.clear()
        DAGExecutor(_registry(calls)).execute(frame)
        assert calls.ran == ["derived"]

    def test_none_output_is_an_error(self, frame):
        r = ResourceRegistry()
        r.register("empty", lambda frame: None)
        with pytest.raises(RuntimeError, match="'empty' returned None"):
            DAGExecutor(r).execute(frame)

    def test_unhashable_param_is_an_error(self, frame):
        r = ResourceRegistry()
        r.register("odd", lambda frame, *, thing: 1, params={"thing": object()})
        with pytest.raises(ValueError, match="'odd' has a param that can't be hashed"):
            DAGExecutor(r).execute(frame)

    def test_failure_keeps_earlier_entries(self, frame):
        calls = Calls()

        def boom(frame, *, source):
            raise ValueError("kaboom")

        r = _registry(calls)
        r.register("derived", boom, inputs={"source": "source"})
        with pytest.raises(RuntimeError):
            DAGExecutor(r).execute(frame)

        calls.ran.clear()
        DAGExecutor(_registry(calls)).execute(frame)
        assert "source" not in calls.ran

    def test_use_cache_false_reruns_everything(self, frame):
        calls = Calls()
        DAGExecutor(_registry(calls)).execute(frame)
        calls.ran.clear()
        DAGExecutor(_registry(calls)).execute(frame, use_cache=False)
        assert calls.ran == ["source", "derived", "other"]

    def test_manifest_stores_paths_relative_to_the_scene(self, frame):
        DAGExecutor(_registry(Calls())).execute(frame)
        manifest = json.loads(CacheManifest(frame.output_dir).manifest_path.read_text())
        assert manifest["manifest_version"] == MANIFEST_VERSION
        assert manifest["resources"]["source"]["output"] == {
            "__path__": "data/source_1.txt"
        }


def test_output_round_trip(frame):
    output = {
        "file": frame.data_dir / "a.txt",
        "files": [frame.data_dir / "b.txt"],
        "name": "data/a.txt",
        "count": 3,
        "missing": None,
    }
    encoded = json.loads(json.dumps(encode_output(output, frame.output_dir)))
    assert decode_output(encoded, frame.output_dir) == output
