"""DAG execution with an on-disk cache keyed on each resource's arguments."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, Optional

from pydantic_core import PydanticSerializationError, to_jsonable_python
from upath import UPath

from .frame import SceneFrame
from .resource_registry import Resource, ResourceRegistry

try:
    from ..._version import get_version as _get_version
except Exception:
    _get_version = None

# Bump when the key or manifest layout changes, forces a full rebuild.
MANIFEST_VERSION = 2


def get_version() -> Optional[str]:
    """Return the current generator package version, or ``None`` if unavailable."""
    if _get_version is None:
        return None
    try:
        return _get_version()
    except Exception:
        return None


class CacheManifest:
    """Manages the on-disk JSON manifest at ``<output_dir>/.cache/manifest.json``."""

    def __init__(self, output_dir: UPath) -> None:
        self.cache_dir = output_dir / ".cache"
        self.manifest_path = self.cache_dir / "manifest.json"

    def load(self) -> dict:
        """Load and validate the manifest.  Returns ``{}`` on any failure."""
        if not self.manifest_path.exists():
            return {}

        try:
            with self.manifest_path.open("r") as f:
                data = json.load(f)
        except Exception as exc:
            logging.warning("Failed to read cache manifest: %s", exc)
            return {}

        if data.get("manifest_version") != MANIFEST_VERSION:
            logging.info(
                "Cache manifest version mismatch (%s vs %s) — rebuilding",
                data.get("manifest_version"),
                MANIFEST_VERSION,
            )
            return {}

        current = get_version()
        if current is not None and data.get("generator_version") != current:
            logging.info(
                "Generator version changed (%s → %s) — rebuilding",
                data.get("generator_version"),
                current,
            )
            return {}

        return data

    def save(self, data: dict) -> None:
        """Atomically write *data* to disk."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_dir / "_manifest_tmp.json"
        try:
            with tmp.open("w") as f:
                json.dump(data, f, indent=2, default=str)
            tmp.rename(self.manifest_path)
        except Exception as exc:
            logging.warning("Failed to save cache manifest: %s", exc)
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass

    def clear(self) -> None:
        """Remove the entire ``.cache`` directory."""
        if self.cache_dir.exists():
            shutil.rmtree(str(self.cache_dir))


def resource_key(
    resource: Resource, frame: SceneFrame, input_keys: Dict[str, str]
) -> str:
    """Cache key of ``resource``: its function, version, frame, params and inputs.

    ``input_keys`` holds the keys of already-keyed resources, so a change
    upstream changes every key below it. Params must be JSON-serialisable
    through pydantic, anything else raises ``PydanticSerializationError``.
    """
    func = resource.func
    payload = {
        "func": f"{func.__module__}.{func.__qualname__}",
        "version": resource.version,
        "frame": frame.identity,
        "params": to_jsonable_python(resource.params),
        "inputs": {name: input_keys[dep] for name, dep in resource.inputs.items()},
    }
    canonical = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


_PATH_TAG = "__path__"


def encode_output(value: Any, root: UPath) -> Any:
    """JSON form of an output, with paths stored relative to ``root``."""
    if isinstance(value, os.PathLike):
        path = UPath(value)
        try:
            return {_PATH_TAG: str(path.relative_to(root))}
        except ValueError:
            return {_PATH_TAG: str(path)}
    if isinstance(value, dict):
        return {k: encode_output(v, root) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_output(v, root) for v in value]
    return value


def decode_output(value: Any, root: UPath) -> Any:
    """Inverse of :func:`encode_output`."""
    if isinstance(value, dict):
        if set(value) == {_PATH_TAG}:
            return root / value[_PATH_TAG]
        return {k: decode_output(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_output(v, root) for v in value]
    return value


def output_paths(value: Any) -> Iterator[UPath]:
    """Every path in an output."""
    if isinstance(value, os.PathLike):
        yield UPath(value)
    elif isinstance(value, dict):
        for v in value.values():
            yield from output_paths(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from output_paths(v)


class DAGExecutor:
    """Runs a registry's resources in dependency order, skipping cached ones.

    A resource is a cache hit when its key matches the manifest and every path
    in its stored output exists. A resource returns a value or raises, so a
    ``None`` output is an error. The manifest is saved after each executed
    resource.
    """

    def __init__(self, registry: ResourceRegistry):
        self.registry = registry

    def execute(self, frame: SceneFrame, use_cache: bool = True) -> Dict[str, Any]:
        """Run every resource and return ``{resource_id: output}``.

        Args:
            frame: The scene frame passed to every resource.
            use_cache: When ``False``, run everything and rewrite the manifest.
        """
        manifest = CacheManifest(frame.output_dir)
        data = manifest.load() if use_cache else {}
        data["manifest_version"] = MANIFEST_VERSION
        data["generator_version"] = get_version() or "unknown"
        entries: dict = data.setdefault("resources", {})
        results: Dict[str, Any] = {}
        keys: Dict[str, str] = {}

        for resource_id in self.registry.get_execution_order():
            resource = self.registry.get_resource(resource_id)
            try:
                key = keys[resource_id] = resource_key(resource, frame, keys)
            except PydanticSerializationError as exc:
                raise ValueError(
                    f"Resource '{resource_id}' has a param that can't be hashed: {exc}"
                ) from exc

            cached = self._cached_output(entries.get(resource_id), key, frame)
            if cached is not None:
                logging.info("Cache hit: %s (skipping)", resource_id)
                results[resource_id] = cached
                continue

            logging.info("Executing: %s", resource_id)
            inputs = {name: results[dep] for name, dep in resource.inputs.items()}
            try:
                output = resource.func(frame, **resource.params, **inputs)
            except Exception as exc:
                raise RuntimeError(f"Resource '{resource_id}' failed: {exc}") from exc
            if output is None:
                raise RuntimeError(f"Resource '{resource_id}' returned None")
            results[resource_id] = output
            entries[resource_id] = {
                "key": key,
                "output": encode_output(output, frame.output_dir),
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }
            manifest.save(data)

        return results

    @staticmethod
    def _cached_output(entry: Optional[dict], key: str, frame: SceneFrame) -> Any:
        if entry is None or entry.get("key") != key:
            return None
        output = decode_output(entry["output"], frame.output_dir)
        if not all(path.exists() for path in output_paths(output)):
            return None
        return output
