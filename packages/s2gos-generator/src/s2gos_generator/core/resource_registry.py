from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List


@dataclass
class Resource:
    """One step of the generation DAG.

    ``func`` is called as ``func(frame, **params, **inputs)``, where each entry of
    ``inputs`` maps a parameter name of ``func`` to the id of the resource whose
    output it receives. ``params`` must be JSON-serialisable through pydantic.

    ``func`` returns paths to the files it wrote, plain values, or lists and dicts
    of those, empty when there is nothing to produce. It raises on failure and
    never returns ``None``.

    ``version`` is part of the cache key: bump it when the function's output
    changes for the same arguments.
    """

    id: str
    func: Callable[..., Any]
    params: Dict[str, Any] = field(default_factory=dict)
    inputs: Dict[str, str] = field(default_factory=dict)
    version: str = ""

    @property
    def dependencies(self) -> List[str]:
        """Ids of the resources this one reads."""
        return list(self.inputs.values())


class ResourceRegistry:
    """Registry for managing resource definitions."""

    def __init__(self):
        self.resources: Dict[str, Resource] = {}

    def register(
        self,
        id: str,
        func: Callable[..., Any],
        *,
        params: Dict[str, Any] | None = None,
        inputs: Dict[str, str] | None = None,
        version: str = "",
    ) -> None:
        """Register a resource, replacing any resource with the same id."""
        self.resources[id] = Resource(id, func, params or {}, inputs or {}, version)

    def get_resource(self, id: str) -> Resource:
        """Get a resource by ID."""
        if id not in self.resources:
            raise ValueError(f"Resource '{id}' not found")
        return self.resources[id]

    def get_resource_list(self) -> List[Resource]:
        """Get all registered resources."""
        return list(self.resources.values())

    def get_execution_order(self) -> List[str]:
        """Get resources in dependency order using topological sort with cycle detection."""
        visited = set()
        temp_visited = set()
        result = []

        def visit(resource_id: str):
            if resource_id in temp_visited:
                raise ValueError(
                    f"Circular dependency detected involving: {resource_id}"
                )
            if resource_id in visited:
                return

            temp_visited.add(resource_id)

            if resource_id not in self.resources:
                raise ValueError(f"Missing dependency: {resource_id}")

            resource = self.resources[resource_id]

            for dep in resource.dependencies:
                if dep not in self.resources:
                    raise ValueError(f"Missing dependency: {dep} for {resource_id}")
                visit(dep)

            temp_visited.remove(resource_id)
            visited.add(resource_id)
            result.append(resource_id)

        for resource_id in self.resources:
            if resource_id not in visited:
                visit(resource_id)

        return result
