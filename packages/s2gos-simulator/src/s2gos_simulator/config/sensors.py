from __future__ import annotations

import math
from enum import Enum
from typing import (
    Any,
    Dict,
    List,
    Literal,
    NamedTuple,
    Optional,
    Tuple,
    Union,
)

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)
from pyproj import Transformer
from s2gos_utils.coordinates import CoordinateSystem

from .instruments import (
    CHIME_SRF,
    INSTRUMENTS,
    HyperspectralInstrument,
    Instrument,
)
from .spectral import SpectralRegion, SpectralResponse, SRFType, WavelengthGrid
from .viewing import (
    AngularFromOriginViewing,
    AngularViewing,
    DistantViewing,
    HemisphericalViewing,
    LookAtViewing,
    ViewingType,
)


class PlatformType(str, Enum):
    """Observation platform types."""

    SATELLITE = "satellite"
    GROUND = "ground"


class GroundInstrumentType(str, Enum):
    """Enum for ground instrument types for robustness."""

    HYPSTAR = "hypstar"
    PERSPECTIVE_CAMERA = "perspective_camera"
    IRRADIANCEMETER = "irradiancemeter"
    FISHEYE_CAMERA = "fisheye_camera"
    RADIANCEMETER = "radiancemeter"


# Reference disk of an irradiancemeter: radius, lift of the disk off the sensor
# position along its normal (keeps back-to-back pairs apart) and distance of the ray origin
# from that position. Centimetres, as Eradiate's single-precision modes resolve ~2 mm
# at 10 km from the scene origin.
IRRADIANCEMETER_DISK_RADIUS_M = 0.01
IRRADIANCEMETER_DISK_LIFT_M = 0.01
IRRADIANCEMETER_STANDOFF_M = 0.1
# White disks closer than this reflect light onto each other (~1 % at 0.1 m)
IRRADIANCEMETER_MIN_SEPARATION_M = 0.5


class PostProcessingOptions(BaseModel):
    """Post-processing pipeline options for ground sensors.

    Controls spatial averaging, SRF convolution and RGB output.
    """

    apply_srf: bool = Field(default=True, description="Apply Gaussian SRF convolution")
    spatial_averaging: bool = Field(
        default=False,
        description=(
            "Average over spatial dimensions (x_index, y_index). For HYPSTAR and "
            "fisheye_camera results, the mean over the image circle"
        ),
    )
    spatial_statistic: Literal["mean", "median"] = Field(
        default="mean", description="Statistic for spatial averaging"
    )
    generate_rgb_image: bool = Field(
        default=False,
        description=(
            "Generate RGB visualization before spatial averaging. "
            "Requires at least 3 wavelengths covering RGB range (440-660nm). "
            "Image saved as {sensor_id}_rgb.png in output directory."
        ),
    )
    rgb_wavelengths: Tuple[float, float, float] = Field(
        default=(660.0, 550.0, 440.0),
        description="Target wavelengths (nm) for RGB channels (red, green, blue)",
    )
    rgb_brightness_factor: float = Field(
        default=1.8,
        gt=0.0,
        description="Brightness multiplier for RGB visualization",
    )


class FisheyeLens(BaseModel):
    """Lens of a fisheye camera, passed to Eradiate's ``fisheye`` measure.

    Pixel quantities are expressed at ``calibration_resolution``, which defaults to
    the film resolution. Unset fields fall back to Eradiate's defaults: the optical
    centre at the film centre and the image circle inscribed in the film.
    """

    projection_model: Literal[
        "equidistant", "equisolid", "stereographic", "orthographic", "polynomial"
    ] = Field(
        default="equisolid",
        description="Radial mapping from the angle to the optical axis to image radius",
    )
    lens_coefficients: Optional[List[float]] = Field(
        default=None,
        description=(
            "Polynomial coefficients [c0, c1, ...] of rho(theta) = c0*theta + "
            "c1*theta**2 + ..., theta in radians (polynomial model only)"
        ),
    )
    center_x: Optional[float] = Field(
        default=None,
        description="Optical centre x in pixels from the left edge of the image",
    )
    center_y: Optional[float] = Field(
        default=None,
        description="Optical centre y in pixels from the top edge of the image",
    )
    image_circle_radius: Optional[float] = Field(
        default=None, gt=0.0, description="Image circle radius in pixels"
    )
    calibration_resolution: Optional[Tuple[int, int]] = Field(
        default=None,
        description="Resolution (width, height) the pixel quantities are given at",
    )


class BaseSensor(BaseModel):
    """Base sensor configuration."""

    id: Optional[str] = Field(
        None, description="Unique sensor identifier (auto-generated if not provided)"
    )
    platform_type: PlatformType = Field(..., description="Platform type identifier")
    viewing: ViewingType = Field(..., description="Viewing geometry configuration")
    produces: List[Literal["radiance", "irradiance", "hdrf", "brf", "bhr"]] = Field(
        ["radiance"],
        description="List of radiative quantities to be produced by this sensor configuration",
    )
    samples_per_pixel: int = Field(
        64, ge=1, description="Number of Monte Carlo samples per pixel."
    )
    noise_model: Optional[Dict[str, Any]] = Field(
        None, description="Noise model configuration"
    )


class ProjectedGrid(BaseModel):
    """Pixel lattice of a projected tile, e.g. a Sentinel-2 MGRS tile in UTM."""

    crs: str = Field(..., description="CRS of the tile, e.g. 'EPSG:32733'")
    origin: Tuple[float, float] = Field(
        ..., description="(x, y) of the tile's upper-left corner in `crs`"
    )

    @classmethod
    def utm(cls, lat: float, lon: float) -> ProjectedGrid:
        """WGS 84 UTM zone of a point, with the lattice through the zone's origin."""
        zone = int((lon + 180.0) // 6.0) % 60 + 1
        return cls(
            crs=f"EPSG:{(32600 if lat >= 0 else 32700) + zone}", origin=(0.0, 0.0)
        )

    def snapped_bounds(
        self,
        lat: float,
        lon: float,
        size: Tuple[float, float],
        step: Tuple[float, float],
    ) -> Dict[str, float]:
        """Rectangle of `size` (width, height) centered on a point, in `crs` units,
        with its upper-left corner moved to the nearest node of the `step` lattice."""
        x, y = Transformer.from_crs("EPSG:4326", self.crs, always_xy=True).transform(
            lon, lat
        )
        width, height = size
        x0, y0 = self.origin
        xmin = x0 + round((x - width / 2 - x0) / step[0]) * step[0]
        ymax = y0 + round((y + height / 2 - y0) / step[1]) * step[1]
        return {"xmin": xmin, "xmax": xmin + width, "ymin": ymax - height, "ymax": ymax}


class SceneRectangle(NamedTuple):
    """Sensor footprint in scene coordinates (meters).

    Attributes:
        center: (x, y) of the footprint center
        size: (width, height) along the footprint's own axes
        rotation: Counter-clockwise angle (degrees) from the scene x axis to the
            footprint's x axis, the Eradiate azimuth convention
    """

    center: Tuple[float, float]
    size: Tuple[float, float]
    rotation: float = 0.0

    @property
    def up(self) -> Tuple[float, float, float]:
        """Unit vector of the footprint's north in scene coordinates."""
        angle = math.radians(self.rotation)
        return (-math.sin(angle), math.cos(angle), 0.0)

    def pixel_center(self, row, col, resolution: Tuple[int, int]):
        """Scene (x, y) of the center of pixel (row, col) of a film.

        Row 0 is the footprint's first row and col 0 its first column, north and west
        when the footprint is not rotated.

        ``row`` and ``col`` may be integers or arrays of them.
        """
        width, height = resolution
        u = ((col + 0.5) / width - 0.5) * self.size[0]
        v = (0.5 - (row + 0.5) / height) * self.size[1]
        angle = math.radians(self.rotation)
        cos, sin = math.cos(angle), math.sin(angle)
        return (
            self.center[0] + u * cos - v * sin,
            self.center[1] + u * sin + v * cos,
        )


class SatelliteSensor(BaseSensor):
    """Satellite sensor: an instrument looking at a target footprint.

    A multispectral instrument is simulated as one measure per band, a hyperspectral one
    as a single measure over its spectral response.
    """

    model_config = ConfigDict(extra="forbid")

    platform_type: Literal[PlatformType.SATELLITE] = Field(
        PlatformType.SATELLITE, description="Platform type (always 'satellite')"
    )
    viewing: AngularViewing = Field(
        ..., description="Viewing geometry (zenith/azimuth angles)"
    )
    instrument: Union[str, Instrument] = Field(
        ...,
        description=(
            "Key of a built-in instrument in INSTRUMENTS (e.g. 'sentinel_2a-msi', "
            "'chime-hsi'), or a custom instrument"
        ),
    )
    bands: Optional[List[str]] = Field(
        None,
        description=(
            "Bands to simulate, each as its own measure. Defaults to every band of a "
            "multispectral instrument. Leave unset for a hyperspectral instrument"
        ),
    )
    band_viewing: Dict[str, AngularViewing] = Field(
        default_factory=dict,
        description=(
            "Per-band viewing geometry overriding 'viewing' (e.g. the per-band "
            "angles of a real Sentinel-2 acquisition)"
        ),
    )
    film_resolution: Optional[Tuple[PositiveInt, PositiveInt]] = Field(
        None,
        description=(
            "Pixel grid (width, height) applied to every band. Defaults to each "
            "band's native GSD, in which case target_size_km must be a whole "
            "multiple of it. Required when the instrument has no GSD"
        ),
    )
    target_center_lat: float = Field(
        ..., description="Target center latitude in WGS84 decimal degrees"
    )
    target_center_lon: float = Field(
        ..., description="Target center longitude in WGS84 decimal degrees"
    )
    target_size_km: Union[PositiveFloat, Tuple[PositiveFloat, PositiveFloat]] = Field(
        ...,
        description=(
            "Target area size: float for square (km), tuple for rectangular "
            "(width_km, height_km). In the projected grid's units when there is one, "
            "otherwise ground kilometers along the grid axes"
        ),
    )
    output_format: Optional[Literal["eopf"]] = Field(
        None,
        description=(
            "'eopf' writes the bands as one EOPF L1C store (Sentinel-2 MSI only), "
            "georeferenced on the `projected_grid` and orthorectified. Unset, each "
            "band is saved as its own dataset"
        ),
    )
    grid: Optional[ProjectedGrid] = Field(
        None,
        description=(
            "Tile the footprint is aligned to: its upper-left corner moves to the "
            "nearest node of the coarsest band's pixel lattice. Every band must then "
            "be at its native GSD"
        ),
    )
    grid_rotation: float = Field(
        0.0,
        description=(
            "Counter-clockwise rotation of the pixel grid from north-up in degrees "
            "(Eradiate azimuth), for a grid that is not projected. Columns point along "
            "azimuth grid_rotation and rows along grid_rotation - 90. Must stay 0 with "
            "a `projected_grid`, which sets the rotation itself"
        ),
    )
    orthorectified: bool = Field(
        False,
        description=(
            "Whether the pixel grid lies on the terrain, at the mean height over the "
            "footprint, as for Sentinel-2 L1C and SLSTR L1B. Otherwise it lies at "
            "z = 0, standing in for the ellipsoid, as for OLCI L1B. Always True for "
            "output_format='eopf'"
        ),
    )
    for_reference_only: bool = Field(
        default=False,
        description=(
            "If True, this sensor is used for geometry specification only "
            "(e.g., for PixelHDRF/PixelBRF coordinate mapping) and will NOT be simulated. "
            "Use this when you already have satellite data and only need the sensor's "
            "geometry (lat/lon, resolution, viewing angles) for pixel index mapping. "
            "The sensor remains accessible for coordinate queries but is excluded from "
            "Eradiate measure translation."
        ),
    )

    @field_validator("instrument")
    @classmethod
    def check_instrument_key(cls, v):
        if isinstance(v, str) and v not in INSTRUMENTS:
            raise ValueError(
                f"Unknown instrument {v!r}. Available: {sorted(INSTRUMENTS)}"
            )
        return v

    @model_validator(mode="after")
    def validate_and_set_defaults(self):
        """Check the bands against the instrument and fill in the defaults."""
        if self.is_hyperspectral:
            self._check_hyperspectral()
        else:
            self._resolve_bands()
        self._set_defaults()
        for band in self.measured_bands:
            self.band_film_resolution(band)  # raises if the grid doesn't fit
        if self.output_format == "eopf":
            self._check_eopf()
            self.orthorectified = True
        if self.grid is not None:
            self._check_native_pixels()
        if self.projected_grid is not None and self.grid_rotation != 0.0:
            raise ValueError(
                f"Sensor '{self.id}' has a projected grid, which sets its rotation: "
                "leave grid_rotation at 0"
            )
        return self

    def _check_eopf(self):
        if self.spec.name != "msi":
            raise ValueError(
                f"output_format='eopf' needs a Sentinel-2 MSI instrument, sensor "
                f"'{self.id}' has '{self.spec.name}'"
            )

    def _check_native_pixels(self):
        for band in self.measured_bands:
            gsd = (
                self.spec.gsd_m
                if self.is_hyperspectral
                else self.spec.bands[band].gsd_m
            )
            if gsd is None or not all(
                math.isclose(size, gsd) for size in self.pixel_size_m(band)
            ):
                raise ValueError(
                    f"Sensor '{self.id}' has a grid, so band {band!r} must be at its "
                    f"native GSD ({gsd} m): leave film_resolution unset"
                )

    def _check_hyperspectral(self):
        if self.bands is not None or self.band_viewing:
            raise ValueError(
                f"Hyperspectral instrument '{self.spec.name}' takes no bands or "
                "band_viewing"
            )

    def _resolve_bands(self):
        known = list(self.spec.bands)
        if self.bands is None:
            self.bands = known
        if not self.bands or len(set(self.bands)) != len(self.bands):
            raise ValueError(f"'bands' must be non-empty and unique, got {self.bands}")
        unknown = [band for band in self.bands if band not in known]
        if unknown:
            raise ValueError(
                f"Bands {unknown} are not bands of instrument '{self.spec.name}'. "
                f"Valid bands: {known}"
            )
        outside = sorted(set(self.band_viewing) - set(self.bands))
        if outside:
            raise ValueError(f"band_viewing has bands not in 'bands': {outside}")

    def _set_defaults(self):
        for viewing in [self.viewing, *self.band_viewing.values()]:
            if viewing.target is None:
                viewing.target = [0.0, 0.0, 0.0]
        if self.id is None:
            zenith = int(self.viewing.zenith)
            view = f"oblique{zenith}" if zenith > 0 else "nadir"
            self.id = f"{self.spec.platform}_{self.spec.name}_{view}".replace("-", "_")

    @property
    def spec(self) -> Instrument:
        """The instrument: the `INSTRUMENTS` entry for a key, else the inline one."""
        if isinstance(self.instrument, str):
            return INSTRUMENTS[self.instrument]
        return self.instrument

    @property
    def is_hyperspectral(self) -> bool:
        """Whether the sensor is one measure over its instrument's spectral response."""
        return isinstance(self.spec, HyperspectralInstrument)

    @property
    def srf(self) -> Optional[SRFType]:
        """Spectral response applied after the simulation (hyperspectral only)."""
        return self.spec.srf if self.is_hyperspectral else None

    @property
    def measured_bands(self) -> List[Optional[str]]:
        """Band of each measure: `bands`, or a single None for a hyperspectral sensor."""
        return [None] if self.is_hyperspectral else self.bands

    def _footprint_m(self) -> Tuple[float, float]:
        if isinstance(self.target_size_km, (int, float)):
            return self.target_size_km * 1000, self.target_size_km * 1000
        width_km, height_km = self.target_size_km
        return width_km * 1000, height_km * 1000

    @property
    def projected_grid(self) -> Optional[ProjectedGrid]:
        """Projected grid of the footprint: `grid`, else for an 'eopf' sensor the UTM
        zone of the target, as EOPF products are always in UTM like real L1C tiles.
        None otherwise.
        """
        if self.grid is not None:
            return self.grid
        if self.output_format == "eopf":
            return ProjectedGrid.utm(self.target_center_lat, self.target_center_lon)
        return None

    def grid_bounds(self) -> Dict[str, float]:
        """Footprint in the `projected_grid` CRS, upper-left corner on the coarsest band's lattice.

        Raises:
            ValueError: if the sensor has no `projected_grid`
        """
        grid = self.projected_grid
        if grid is None:
            raise ValueError(
                f"Sensor '{self.id}' has no projected grid: set grid or "
                "output_format='eopf'"
            )
        sizes = [self.pixel_size_m(band) for band in self.measured_bands]
        return grid.snapped_bounds(
            self.target_center_lat,
            self.target_center_lon,
            self._footprint_m(),
            (max(s[0] for s in sizes), max(s[1] for s in sizes)),
        )

    def target_rectangle(self, coords: CoordinateSystem) -> SceneRectangle:
        """Footprint in scene coordinates.

        Without a `projected_grid` it is centered on the target and rotated by
        `grid_rotation`. With one it is the `grid_bounds` rectangle, turned by the angle
        between grid north and the scene's north and scaled from grid to scene meters,
        so its pixels follow the grid's.
        """
        grid = self.projected_grid
        if grid is None:
            return SceneRectangle(
                center=coords.latlon_to_scene(
                    self.target_center_lat, self.target_center_lon
                ),
                size=self._footprint_m(),
                rotation=self.grid_rotation,
            )
        b = self.grid_bounds()
        lon, lat = Transformer.from_crs(
            grid.crs, "EPSG:4326", always_xy=True
        ).transform(
            [b["xmin"], b["xmax"], b["xmax"], b["xmin"]],
            [b["ymin"], b["ymin"], b["ymax"], b["ymax"]],
        )
        ll, lr, ur, ul = (
            np.array(coords.latlon_to_scene(la, lo)) for la, lo in zip(lat, lon)
        )
        x_axis = (lr - ll + ur - ul) / 2
        y_axis = (ul - ll + ur - lr) / 2
        return SceneRectangle(
            center=tuple((ll + lr + ur + ul) / 4),
            size=(float(np.hypot(*x_axis)), float(np.hypot(*y_axis))),
            rotation=math.degrees(math.atan2(x_axis[1], x_axis[0])),
        )

    def resolve_band(self, band: Optional[str] = None) -> Optional[str]:
        """The given band, the only band when none is given, or None if hyperspectral.

        Raises:
            ValueError: if a band is given to a hyperspectral sensor, the band is not
                one of `bands`, or none is given for a multi-band sensor.
        """
        if self.is_hyperspectral and band is not None:
            raise ValueError(f"Hyperspectral sensor '{self.id}' has no bands")
        if self.is_hyperspectral:
            return None
        if band is None and len(self.bands) > 1:
            raise ValueError(f"Sensor '{self.id}' has bands {self.bands}, specify one")
        if band is None:
            return self.bands[0]
        if band not in self.bands:
            raise ValueError(f"Sensor '{self.id}' has no band {band!r} ({self.bands})")
        return band

    def band_film_resolution(self, band: Optional[str] = None) -> Tuple[int, int]:
        """Pixel grid (width, height) of a band: `film_resolution`, else its native GSD.

        Raises:
            ValueError: if no GSD is known, or the footprint is not a whole multiple
                of it.
        """
        if self.film_resolution is not None:
            return self.film_resolution
        gsd = self.spec.gsd_m if self.is_hyperspectral else self.spec.bands[band].gsd_m
        if gsd is None:
            raise ValueError(
                f"film_resolution is required for sensor '{self.id}': instrument "
                f"'{self.spec.name}' has no native GSD for band {band!r}"
            )
        footprint_m = self._footprint_m()
        film = tuple(round(size / gsd) for size in footprint_m)
        if not all(math.isclose(n * gsd, size) for n, size in zip(film, footprint_m)):
            raise ValueError(
                f"Footprint {self.target_size_km} km is not a whole multiple of "
                f"band {band!r}'s {gsd:g} m GSD"
            )
        return film

    def band_srf(self, band: Optional[str] = None) -> SRFType:
        """SRF of a measure: the hyperspectral instrument's, else the band's."""
        return self.spec.srf if self.is_hyperspectral else self.spec.bands[band].srf

    def viewing_for(self, band: Optional[str] = None) -> AngularViewing:
        """Viewing geometry of a band: its `band_viewing` override, else `viewing`."""
        return self.band_viewing.get(band, self.viewing)

    def band_measure_id(self, band: Optional[str] = None) -> str:
        """Id of a measure: `<id>_<band>`, or the sensor id for a hyperspectral sensor.

        A band's results keep their name whichever other bands are simulated.
        """
        return self.id if self.is_hyperspectral else f"{self.id}_{band}"

    def pixel_size_m(self, band: Optional[str] = None) -> Tuple[float, float]:
        """Pixel size (x, y) of a band in meters.

        In the projected grid's units when there is one, otherwise on the ground along
        the grid axes.
        """
        width_m, height_m = self._footprint_m()
        width, height = self.band_film_resolution(band)
        return width_m / width, height_m / height


class GroundSensor(BaseSensor):
    """Ground sensor configuration.

    An ``irradiancemeter`` measures the irradiance on a flat collector with an ideal
    cosine response: its viewing origin is the collector position and its pointing
    direction is the collector normal, so ``AngularFromOriginViewing(zenith=0)``
    faces the sky (downwelling irradiance) and ``zenith=180`` faces the ground
    (reflected flux). Its ``srf`` sets the spectral response, e.g. "par" for PAR
    (400-700 nm) in W m-2. With a ``band`` SRF in ckd mode the result also holds
    ``band_irradiance``, the irradiance integrated over the band in W m-2.
    """

    platform_type: Literal[PlatformType.GROUND] = Field(
        PlatformType.GROUND, description="Platform type (always 'ground')"
    )
    instrument: GroundInstrumentType = Field(..., description="Ground instrument type")
    viewing: Union[
        LookAtViewing, AngularFromOriginViewing, HemisphericalViewing, DistantViewing
    ] = Field(..., description="Viewing geometry")
    fov: Optional[float] = Field(
        None,
        description=(
            "Field of view in degrees (for camera-like instruments: HYPSTAR, "
            "perspective_camera, fisheye_camera). For HYPSTAR and fisheye_camera, the "
            "full angle of the circular FOV, or for a polynomial lens the full angle "
            "its calibration was fitted over"
        ),
    )
    resolution: Optional[List[int]] = Field(
        None,
        description="Film resolution [width, height] (for camera-like instruments: HYPSTAR, perspective_camera, fisheye_camera)",
    )
    lens: Optional[FisheyeLens] = Field(
        None,
        description="Fisheye lens (fisheye_camera only), Eradiate defaults when unset",
    )
    post_processing: Optional[PostProcessingOptions] = Field(
        None,
        description="Post-processing pipeline options (spatial averaging, SRF, circular mask, etc.)",
    )
    srf: Optional[SRFType] = Field(None, description="Spectral response function")

    @field_validator("srf", mode="before")
    @classmethod
    def resolve_srf_preset(cls, v):
        presets = {
            "hypstar": HYPSTAR_SRF,
            "chime": CHIME_SRF,
            "par": PAR_SRF,
        }
        return presets.get(v, v) if isinstance(v, str) else v

    @model_validator(mode="before")
    @classmethod
    def set_instrument_defaults(cls, data: Any) -> Any:
        import logging

        logger = logging.getLogger(__name__)

        if not isinstance(data, dict):
            return data

        inst = data.get("instrument")
        is_hypstar = inst == GroundInstrumentType.HYPSTAR or inst == "HYPSTAR"

        if inst == GroundInstrumentType.IRRADIANCEMETER:
            # CKD needs at least 32 samples per 10 nm bin, this covers a 300-2390 nm
            # band with a 4x margin
            data.setdefault("samples_per_pixel", 32768)

        if is_hypstar:
            if data.get("fov") is None:
                logger.warning("HYPSTAR sensor missing 'fov'. Defaulting to 5.0°")
                data["fov"] = 5.0

            if data.get("resolution") is None:
                logger.warning(
                    "HYPSTAR sensor missing 'resolution'. Defaulting to [32, 32]"
                )
                data["resolution"] = [32, 32]

            if data.get("post_processing") is None:
                data["post_processing"] = PostProcessingOptions(spatial_averaging=True)

            if data.get("srf") is None:
                data["srf"] = SpectralResponse(
                    type="gaussian",
                    spectral_regions=HYPSTAR_SPECTRAL_REGIONS,
                )

        return data

    @model_validator(mode="after")
    def validate_compatibility_and_id(self):
        pointing_instruments = [
            GroundInstrumentType.HYPSTAR,
            GroundInstrumentType.PERSPECTIVE_CAMERA,
            GroundInstrumentType.FISHEYE_CAMERA,
            GroundInstrumentType.IRRADIANCEMETER,
        ]

        if self.instrument in pointing_instruments:
            if not isinstance(self.viewing, (LookAtViewing, AngularFromOriginViewing)):
                raise ValueError(
                    f"'{self.instrument.value}' requires a pointing view "
                    f"('directional' or 'angular_from_origin'), not '{self.viewing.type}'."
                )

        if (
            self.lens is not None
            and self.instrument != GroundInstrumentType.FISHEYE_CAMERA
        ):
            raise ValueError(
                f"'lens' is only used by 'fisheye_camera', not '{self.instrument.value}'."
            )

        if self.instrument == GroundInstrumentType.IRRADIANCEMETER:
            self._validate_irradiancemeter()

        if self.id is None:
            if hasattr(self.viewing, "origin"):
                self.id = (
                    f"ground_{self.instrument.value}_{int(self.viewing.origin[2])}m"
                )
            elif isinstance(self.viewing, DistantViewing):
                self.id = f"ground_{self.instrument.value}_distant"
            else:
                self.id = f"ground_{self.instrument.value}"

        return self

    def _validate_irradiancemeter(self):
        unused = [
            name
            for name in ("fov", "resolution", "lens", "post_processing")
            if getattr(self, name) is not None
        ]
        if unused:
            raise ValueError(f"Irradiancemeter '{self.id}' takes no {unused}")
        if (
            self.viewing.terrain_relative_height
            and self.viewing.relative_to_asset is None
            and self.viewing.origin[2] < IRRADIANCEMETER_STANDOFF_M
        ):
            raise ValueError(
                f"Irradiancemeter '{self.id}' must sit at least {IRRADIANCEMETER_STANDOFF_M} m "
                f"above the terrain, got {self.viewing.origin[2]} m"
            )

    @property
    def faces_up(self) -> bool:
        """Whether the sensor points straight up (a horizontal, sky-facing collector)."""
        view = self.viewing
        if isinstance(view, AngularFromOriginViewing):
            return view.zenith == 0.0
        if isinstance(view, LookAtViewing):
            dx, dy, dz = (t - o for t, o in zip(view.target, view.origin))
            return dx == 0.0 and dy == 0.0 and dz > 0.0
        return False


PAR_SRF = SpectralResponse(
    type="band",
    wavelengths=[399.99, 400.0, 700.0, 700.01],
    values=[0.0, 1.0, 1.0, 0.0],
)


# HYPSTAR (HYPERNETS Land Network) spectral characteristics
# - VNIR detector (Si): 380–1000 nm, FWHM ≈ 3 nm
# - SWIR detector (InGaAs): 1000–1680 nm, FWHM ≈ 10 nm
HYPSTAR_SPECTRAL_REGIONS = [
    SpectralRegion(name="VNIR", wmin_nm=380.0, wmax_nm=1000.0, fwhm_nm=3.0),
    SpectralRegion(name="SWIR", wmin_nm=1000.0, wmax_nm=1680.0, fwhm_nm=10.0),
]

HYPSTAR_SRF = SpectralResponse(
    type="gaussian",
    spectral_regions=HYPSTAR_SPECTRAL_REGIONS,
)


def create_hypstar_sensor(
    viewing: Union[LookAtViewing, AngularFromOriginViewing],
    fov: float = 5.0,
    resolution: tuple[int, int] = (32, 32),
    reference_file: Optional[str] = None,
    wavelength_variable: str = "wavelength",
    sensor_id: Optional[str] = None,
    **kwargs,
) -> GroundSensor:
    """Create a HYPSTAR ground sensor.

    HYPSTAR (HYPERNETS Land Network) specifications:
    - VNIR detector (Si): 380–1000 nm, FWHM ≈ 3 nm
    - SWIR detector (InGaAs): 1000–1680 nm, FWHM ≈ 10 nm
    - 5° circular radiance FOV, rendered as an equisolid fisheye

    When reference_file is provided, SRF post-processing outputs wavelengths
    from that file (for direct comparison against real HYPSTAR observations).
    Without it, simulation wavelengths are used.

    Args:
        viewing: Pointing configuration (LookAtViewing or AngularFromOriginViewing)
        fov: Field of view in degrees. Default 5.0 (HYPSTAR default)
        resolution: Film resolution [width, height]. Default (32, 32)
        reference_file: Path to HYPERNETS L2A NetCDF file. If provided, SRF
            post-processing will output at the file's wavelength grid.
        wavelength_variable: Variable name for wavelengths in reference file
        sensor_id: Optional sensor ID. Auto-generated if not provided
        **kwargs: Additional GroundSensor parameters

    Returns:
        GroundSensor configured for HYPSTAR simulation
    """
    output_grid = None
    if reference_file is not None:
        output_grid = WavelengthGrid(
            mode="from_file",
            file_path=reference_file,
            wavelength_variable=wavelength_variable,
        )

    srf = SpectralResponse(
        type="gaussian",
        spectral_regions=HYPSTAR_SPECTRAL_REGIONS,
        output_grid=output_grid,
    )

    kwargs.setdefault(
        "post_processing",
        PostProcessingOptions(spatial_averaging=True, generate_rgb_image=True),
    )

    return GroundSensor(
        id=sensor_id,
        instrument=GroundInstrumentType.HYPSTAR,
        viewing=viewing,
        fov=fov,
        resolution=list(resolution),
        srf=srf,
        **kwargs,
    )
