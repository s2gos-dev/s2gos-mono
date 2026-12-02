from wraptile.services.local import LocalService

from .registry import registry

service = LocalService(
    title="MIRROR Standard Tier Service",
    description="S2GOS standard-tier process server: browse precalculated results",
    process_registry=registry,
)
