from wraptile.services.local import LocalService

from .free_tier import registry

service = LocalService(
    title="MIRROR Standard Tier Service",
    description="S2GOS standard-tier process server: browse precalculated results",
    process_registry=registry,
)
