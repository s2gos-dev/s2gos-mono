import pytest

from s2gos_generator.core.resource_registry import ResourceRegistry


def _NOOP(frame, **inputs):
    return None


def _add(r: ResourceRegistry, id: str, deps: list, func=_NOOP) -> None:
    """Register ``id`` reading each of ``deps`` as an input of the same name."""
    r.register(id, func, inputs={d: d for d in deps})


def _make_core_registry() -> ResourceRegistry:
    """Build a registry with the standard core pipeline resources."""
    r = ResourceRegistry()
    _add(r, "aoi", [])
    _add(r, "target_dem", ["aoi"])
    _add(r, "target_landcover", ["aoi"])
    _add(r, "target_mesh", ["target_dem"])
    _add(r, "target_texture", ["target_landcover"])
    _add(r, "scene_description", ["target_mesh", "target_texture"])
    return r


class TestResourceRegistration:
    def test_register_and_retrieve(self):
        r = ResourceRegistry()
        func = lambda frame, dep_a: "ok"  # noqa: E731
        r.register("my_resource", func, params={"k": 1}, inputs={"dep_a": "a"})
        res = r.get_resource("my_resource")
        assert res.id == "my_resource"
        assert res.dependencies == ["a"]
        assert res.params == {"k": 1}
        assert res.func is func

    def test_register_overwrites_duplicate_id(self):
        r = ResourceRegistry()
        r.register("x", lambda frame: "first")
        r.register("x", lambda frame: "second")
        res = r.get_resource("x")
        assert res.func(None) == "second"

    def test_get_unknown_id_raises(self):
        r = ResourceRegistry()
        with pytest.raises(ValueError, match="not found"):
            r.get_resource("unknown")

    def test_get_resource_list(self):
        r = ResourceRegistry()
        _add(r, "a", [])
        _add(r, "b", ["a"])
        resource_list = r.get_resource_list()
        assert len(resource_list) == 2
        ids = {res.id for res in resource_list}
        assert ids == {"a", "b"}


class TestExecutionOrder:
    def test_single_resource(self):
        r = ResourceRegistry()
        _add(r, "solo", [])
        assert r.get_execution_order() == ["solo"]

    def test_linear_chain(self):
        r = ResourceRegistry()
        _add(r, "a", [])
        _add(r, "b", ["a"])
        _add(r, "c", ["b"])
        order = r.get_execution_order()
        assert order == ["a", "b", "c"]

    def test_parallel_roots(self):
        r = ResourceRegistry()
        _add(r, "a", [])
        _add(r, "b", [])
        _add(r, "c", ["a", "b"])
        order = r.get_execution_order()
        assert order.index("a") < order.index("c")
        assert order.index("b") < order.index("c")

    def test_diamond_dependency(self):
        r = ResourceRegistry()
        _add(r, "a", [])
        _add(r, "b", ["a"])
        _add(r, "c", ["a"])
        _add(r, "d", ["b", "c"])
        order = r.get_execution_order()
        assert order.count("d") == 1
        assert order[-1] == "d"
        assert order.index("a") < order.index("b")
        assert order.index("a") < order.index("c")

    def test_complex_pipeline_shape(self):
        r = _make_core_registry()
        order = r.get_execution_order()
        assert order[0] == "aoi"
        assert order[-1] == "scene_description"


class TestCycleDetection:
    def test_self_cycle_raises(self):
        r = ResourceRegistry()
        _add(r, "a", ["a"])
        with pytest.raises(ValueError, match="Circular"):
            r.get_execution_order()

    def test_two_node_cycle_raises(self):
        r = ResourceRegistry()
        _add(r, "a", ["b"])
        _add(r, "b", ["a"])
        with pytest.raises(ValueError, match="Circular"):
            r.get_execution_order()

    def test_three_node_cycle_raises(self):
        r = ResourceRegistry()
        _add(r, "a", ["c"])
        _add(r, "b", ["a"])
        _add(r, "c", ["b"])
        with pytest.raises(ValueError, match="Circular"):
            r.get_execution_order()

    def test_indirect_cycle_raises(self):
        # Cycle in the middle: B→C→D→B while A is a root
        r = ResourceRegistry()
        _add(r, "a", [])
        _add(r, "b", ["a", "d"])  # B depends on A and D
        _add(r, "c", ["b"])  # C depends on B
        _add(r, "d", ["c"])  # D depends on C → creates B→C→D→B
        with pytest.raises(ValueError, match="Circular"):
            r.get_execution_order()


class TestMissingDependencies:
    def test_missing_dependency_raises(self):
        r = ResourceRegistry()
        _add(r, "a", ["x"])
        with pytest.raises(ValueError, match="Missing"):
            r.get_execution_order()

    def test_missing_upstream_dep_raises(self):
        r = ResourceRegistry()
        _add(r, "a", ["x"])
        _add(r, "b", ["a"])
        with pytest.raises(ValueError, match="Missing"):
            r.get_execution_order()
