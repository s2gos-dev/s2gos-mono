"""Spectral matching configuration.

Optionally re-textures selected landcover classes by matching clustered Sentinel-2
reflectance to a library of candidate materials (Spectral Angle Mapper, optionally
weighted with brightness). See
[SpectralMatchingConfig][s2gos_generator.core.config.material_match.SpectralMatchingConfig].
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator
from s2gos_utils.io.paths import PathRef
from s2gos_utils.io.resolver import resolver

# Sentinel-2 band centre wavelengths (nm). Only these 10 m and 20 m bands are supported.
S2_BAND_WAVELENGTHS_NM: dict[str, float] = {
    "B02": 490.0,  # Blue
    "B03": 560.0,  # Green
    "B04": 665.0,  # Red
    "B05": 705.0,  # Red edge 1
    "B06": 740.0,  # Red edge 2
    "B07": 783.0,  # Red edge 3
    "B08": 842.0,  # NIR
    "B8A": 865.0,  # Narrow NIR
    "B11": 1610.0,  # SWIR 1
    "B12": 2190.0,  # SWIR 2
}


class SpectralMatchingConfig(BaseModel):
    """Spectral matching of selected landcover classes.

    Presence (non-``None``) on
    [SceneGenConfig][s2gos_generator.core.config.scene.SceneGenConfig] enables the
    feature. For each listed landcover class the generator fetches Sentinel-2
    reflectance, k-means clusters the pixels of that class, and matches each cluster
    to the best-fitting **diffuse** material from ``material_library`` by
    Spectral Angle Mapper, optionally blended with a brightness term
    (``sam_weight``), painting those richer materials into the selection
    texture instead of a single flat index.

    Copernicus credentials are resolved by ``credential_id`` through the
    settings/secrets credential provider (``.secrets.yaml``), never embedded here.
    """

    landcover_classes: List[int] = Field(
        ...,
        min_length=1,
        description="ESA WorldCover class codes to diversify (e.g. [30, 60]).",
    )
    material_library: PathRef = Field(
        ...,
        description=(
            "Path to a materials.json-style file. Only its 'diffuse' entries are "
            "used as candidate materials for spectral matching."
        ),
    )
    clusters_per_class: int = Field(
        4,
        ge=1,
        le=64,
        description="Number of k-means clusters per diversified landcover class.",
    )
    acquisition_date: str = Field(
        ...,
        description="Anchor acquisition date 'YYYY-MM-DD' for the Sentinel-2 composite.",
    )
    search_window_days: int = Field(
        80,
        ge=0,
        description=(
            "± days around acquisition_date to search for usable scenes. Also the "
            "composite's cost bound: every candidate day in the window may be "
            "loaded while coverage stays below min_coverage. Wide windows can "
            "composite imagery from a different season than the anchor date."
        ),
    )
    max_cloud_cover: float = Field(
        70.0,
        ge=0.0,
        le=100.0,
        description=(
            "Coarse granule-level pre-filter: maximum eo:cloud_cover (percent), "
            "reported for the whole Sentinel-2 granule (~110 km across), not for "
            "the AOI. Per-pixel cloud screening is done by scl_exclude, so this "
            "only needs to drop near-overcast granules; a passing granule costs "
            "at most one cheap 20 m SCL read before any reflectance is fetched."
        ),
    )
    scl_exclude: Optional[List[int]] = Field(
        default_factory=lambda: [1, 3, 8, 9, 10],
        description=(
            "Sentinel-2 SCL classes masked out per pixel before compositing: "
            "by default 1 saturated/defective, 3 cloud shadow, 8/9 medium/high-"
            "probability cloud, 10 thin cirrus. SCL nodata (0) is always masked, "
            "so an empty list screens nodata only. Set to null to skip loading "
            "the SCL band altogether, disabling per-pixel screening."
        ),
    )
    min_coverage: float = Field(
        0.99,
        gt=0.0,
        le=1.0,
        description=(
            "Fraction of the scene grid that must carry reflectance before "
            "compositing stops. Pixels left uncovered keep their base landcover "
            "material. Values close to 1.0 can be expensive in cloudy regions."
        ),
    )
    bands: List[str] = Field(
        default_factory=lambda: list(S2_BAND_WAVELENGTHS_NM),
        description="Sentinel-2 10 m and 20 m bands used for matching.",
    )
    stac_url: str = Field(
        "https://stac.dataspace.copernicus.eu/v1",
        description="STAC catalog endpoint.",
    )
    credential_id: Optional[str] = Field(
        None,
        description=(
            "Id of an s3 credential (in .secrets.yaml / settings) used to read the "
            "Copernicus 'eodata' bucket. None falls back to ambient AWS_* env vars."
        ),
    )
    random_seed: Optional[int] = Field(
        None,
        ge=0,
        description="Seed for reproducible k-means clustering.",
    )
    max_sam_angle_deg: Optional[float] = Field(
        None,
        gt=0.0,
        le=90.0,
        description=(
            "If set, only candidates within this spectral angle of a cluster are "
            "considered, and clusters with none keep their base landcover material "
            "instead of a spectral match (quality gate)."
        ),
    )
    sam_weight: float = Field(
        1.0,
        ge=0.0,
        le=1.0,
        description=(
            "Share of spectral angle (shape) in the match distance. 1.0 is pure SAM. "
            "Lower values blend in a normalised Euclidean distance, which also "
            "separates materials of the same shape but different brightness."
        ),
    )

    @field_validator("material_library")
    @classmethod
    def _validate_library_exists(cls, v):
        path = resolver.resolve(v)
        if not path.exists():
            raise ValueError(f"material_library does not exist: {v}")
        return v

    @field_validator("acquisition_date")
    @classmethod
    def _validate_date(cls, v):
        from datetime import datetime

        try:
            datetime.strptime(v, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError(
                f"acquisition_date must be 'YYYY-MM-DD', got {v!r}"
            ) from exc
        return v

    @field_validator("scl_exclude")
    @classmethod
    def _validate_scl_exclude(cls, v):
        if v is None:
            return v
        bad = [c for c in v if not 0 <= c <= 11]
        if bad:
            raise ValueError(f"scl_exclude classes must be in 0..11, got {bad}")
        return sorted(set(v))

    @field_validator("bands")
    @classmethod
    def _validate_bands(cls, v):
        if not v:
            raise ValueError("bands must list at least one Sentinel-2 band")
        unknown = [b for b in v if b not in S2_BAND_WAVELENGTHS_NM]
        if unknown:
            raise ValueError(
                f"Unsupported Sentinel-2 band(s) {unknown}; "
                f"supported: {sorted(S2_BAND_WAVELENGTHS_NM)}"
            )
        if len(set(v)) != len(v):
            raise ValueError(f"Duplicate bands in {v}")
        return v
