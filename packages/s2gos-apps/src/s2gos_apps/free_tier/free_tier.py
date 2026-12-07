"""The S2GOS standard tier demo: browse precalculated results."""

import logging
import os
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, NamedTuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from s2gos_utils.coordinates import CoordinateSystem
from s2gos_utils.io import PathRef, exists, open_dataset, to_upath
from shapely import to_wkt

from .plots import _band_centres
from .registry import registry

logger = logging.getLogger(__name__)

#: The precalculated results on OVH Object Storage, read through credential ``s3ovh``.
_DEFAULT_BASE = "s3://s2gos-output/free_tier_v2"
_DEFAULT_CID = "s3ovh"

# The default cid belongs to the default base only: overriding S2GOS_DEMO_RESULTS
# (e.g. with a local ``precalculated_results`` folder) drops it unless set explicitly.
RESULTS_BASE: str = os.environ.get("S2GOS_DEMO_RESULTS") or _DEFAULT_BASE
RESULTS_CID: str | None = os.environ.get("S2GOS_DEMO_RESULTS_CID") or (
    None if os.environ.get("S2GOS_DEMO_RESULTS") else _DEFAULT_CID
)

_Site = Literal["PNP", "Gobabeb", "Frascati", "Pisa", "Jaén"]
_Season = Literal["December", "June"]
_Instrument = Literal["msi", "hypstar", "RGB camera"]
_AerosolDataset = Literal[
    "sixsv-continental",
    "sixsv-maritime",
    "sixsv-urban",
    "sixsv-desert",
    "sixsv-biomass_burning",
    "sixsv-stratospheric",
    "govaerts_2021-continental-extrapolated",
    "govaerts_2021-desert-extrapolated",
]


class ReferenceSite(NamedTuple):
    """One reference site: its results folder, display name, ROI and overpasses."""

    folder: str
    name: str
    lat: float
    lon: float
    size_km: float
    #: Name prefix of the simulated Sentinel-2 L1C product per season, which carries the
    #: UTC sensing time of the tile the sun was computed for.
    overpasses: dict[str, str]


#: Every reference site. Product prefixes are the names of the precalculated Sentinel-2
#: L1C products, which carry the UTC sensing time of each overpass.
SITES: dict[str, ReferenceSite] = {
    "Gobabeb": ReferenceSite(
        folder="gobabeb",
        name="Gobabeb",
        lat=-23.6015417,
        lon=15.1258696,
        size_km=10.0,
        overpasses={
            "June": "S2B_MSIL1C_20250622T091711",
            "December": "S2B_MSIL1C_20251219T091708",
        },
    ),
    "Frascati": ReferenceSite(
        folder="frascati",
        name="Frascati",
        lat=41.8210,
        lon=12.5700,
        size_km=20.0,
        overpasses={
            "June": "S2A_MSIL1C_20250620T100925",
            "December": "S2A_MSIL1C_20251227T100932",
        },
    ),
    "Pisa": ReferenceSite(
        folder="pisa",
        name="Pisa",
        lat=43.7320,
        lon=10.3500,
        size_km=15.0,
        overpasses={
            "June": "S2A_MSIL1C_20250623T101857",
            "December": "S2B_MSIL1C_20251213T101840",
        },
    ),
    "Jaén": ReferenceSite(
        folder="jaen",
        name="Jaén",
        lat=37.78802,
        lon=-3.778123,
        size_km=10.0,
        overpasses={
            "June": "S2B_MSIL1C_20250621T111051",
            "December": "S2B_MSIL1C_20251218T111048",
        },
    ),
    "PNP": ReferenceSite(
        folder="pnp",
        name="Patagonia NP",
        lat=-46.9097,
        lon=-72.4500,
        size_km=10.0,
        overpasses={
            "June": "S2B_MSIL1C_20250628T144555",
            "December": "S2A_MSIL1C_20241225T144554",
        },
    ),
}

# The polygon the GUI's map shows for each site: the *same* square the scene was generated
# over, from the same function the generator derives it with.
ROI_WKT: dict[str, str] = {
    key: to_wkt(
        CoordinateSystem(site.lat, site.lon).create_scene_polygon(site.size_km),
        rounding_precision=6,
    )
    for key, site in SITES.items()
}


def _results(site: ReferenceSite, season: str) -> dict[str, dict]:
    """The results of one overpass, keyed by instrument."""
    root, product = f"{site.folder}/{season.lower()}", site.overpasses[season]
    acquired = datetime.strptime(product.split("_")[2], "%Y%m%dT%H%M%S").isoformat()
    results = {
        "msi": {
            "dataset": f"{root}/MSI/{product}_{site.folder}_msi.zarr",
            "title": f"{site.name} - Sentinel-2 MSI",
            "acquired": acquired,
        },
        "RGB camera": {
            "dataset": f"{root}/camera/aerial_camera.zarr",
            "image": f"{root}/camera/aerial_camera_rgb.png",
            "title": f"{site.name} - oblique aerial RGB camera",
            "acquired": acquired,
        },
    }
    if site.folder == "gobabeb":
        results["hypstar"] = {
            "dataset": f"{root}/hypstar/hypstar_series_01_hcrf_series_01.zarr",
            "title": f"{site.name} - HYPSTAR HCRF",
            "acquired": acquired,
        }
    return results


#: Every wired result, keyed by the exact (site, season, instrument) the form submits.
#: Paths are relative to RESULTS_BASE, laid out as ``examples/free_demo_precalculated.py``
#: packages them: ``<site>/<season>/<MSI|camera|hypstar>/``.
RESULTS: dict[tuple[str, str, str], dict] = {
    (key, season, instrument): entry
    for key, site in SITES.items()
    for season in site.overpasses
    for instrument, entry in _results(site, season).items()
}


def resolve(relative: str, media_type: str | None = None) -> PathRef:
    """A table path against RESULTS_BASE, optionally tagged with its media type."""
    return PathRef(
        str(to_upath(RESULTS_BASE) / relative), cid=RESULTS_CID, type=media_type
    )


def lookup(site: str, season: str, instrument: str) -> dict:
    """The RESULTS entry for one combination.

    Raises:
        ValueError: if the combination is not wired, listing those that are.
    """
    entry = RESULTS.get((site, season, instrument))
    if entry is None:
        wired = ", ".join(f"{s}/{e}/{i}" for s, e, i in sorted(RESULTS))
        raise ValueError(
            f"No precalculated result for {site}/{season}/{instrument}. "
            f"Available: {wired}."
        )
    return entry


_LOCKED_NOTE = "Not available in MIRROR's standard tier."


def _field(
    title: str,
    description: str,
    order: int,
    *,
    locked: bool = False,
    visible: str | None = None,
    widget: str | None = None,
    layout: str | None = None,
) -> Any:
    """A form field with its GUI hints.

    Args:
        title: Form label.
        description: Help text.
        order: Position among its siblings.
        locked: Grey the field out, noting it is not in the standard tier. Locking a group
            locks every field inside it.
        visible: Expression over the form values that shows the field while true.
        widget: GUI widget, such as ``"map"``.
        layout: How a group lays out its fields, such as ``"row"``.
    """
    hints = {
        "x-ui-order": order,
        "x-ui-disabled": locked,
        "x-ui-visible": visible,
        "x-ui-widget": widget,
        "x-ui-layout": layout,
    }
    return Field(
        title=title,
        description=f"{description} {_LOCKED_NOTE}" if locked else description,
        json_schema_extra={key: value for key, value in hints.items() if value},
    )


def _roi_field(site: str) -> Any:
    """A read-only map of one site's ROI, shown only while that site is picked."""
    return _field(
        "Region of interest",
        f"The {site} ROI.",
        15,
        locked=True,
        visible=f"site === '{site}'",
        widget="map",
    )


class _Group(BaseModel):
    """A titled block of form fields.

    procodile inlines a nested model's schema over the field holding it, so the class
    docstring would replace that field's help text in the GUI. It is dropped here.
    """

    model_config = ConfigDict(
        json_schema_extra=lambda schema: schema.pop("description", None)
    )


class Atmosphere(_Group):
    """The scene's atmosphere, as in ``AtmosphereConfig``."""

    molecular_profile: Annotated[
        Literal["CAMS driven", "AFGL US standard"],
        _field("Molecular profile", "Thermophysical profile of the gases.", 10),
    ] = "CAMS driven"
    aerosol_dataset: Annotated[
        _AerosolDataset, _field("Aerosol dataset", "Aerosol optical properties.", 20)
    ] = "sixsv-continental"
    aerosol_optical_thickness: Annotated[
        float, _field("Aerosol optical thickness", "Of the aerosol layer.", 30)
    ] = 0.1


class Scene(_Group):
    """What is simulated, as in the generator's ``SceneGenConfig``.

    Only ``site`` and ``season`` are read. The rest shows what the full service
    configures.
    """

    site: Annotated[_Site, _field("Site", "Reference site to show.", 10)] = "Gobabeb"
    roi_pnp: Annotated[str, _roi_field("PNP")] = ROI_WKT["PNP"]
    roi_gobabeb: Annotated[str, _roi_field("Gobabeb")] = ROI_WKT["Gobabeb"]
    roi_frascati: Annotated[str, _roi_field("Frascati")] = ROI_WKT["Frascati"]
    roi_pisa: Annotated[str, _roi_field("Pisa")] = ROI_WKT["Pisa"]
    roi_jaen: Annotated[str, _roi_field("Jaén")] = ROI_WKT["Jaén"]
    season: Annotated[_Season, _field("Season", "Local season at the site.", 20)] = (
        "December"
    )
    atmosphere: Annotated[
        Atmosphere,
        _field("Atmosphere", "Gases and aerosols above the scene.", 30, locked=True),
    ] = Atmosphere()


class Illumination(_Group):
    """Sun position, as in the simulator's ``DirectionalIllumination``."""

    time_december: Annotated[
        datetime,
        _field(
            "Date and time (UTC)",
            "Sets the sun position.",
            10,
            visible="$root.scene.season === 'December'",
        ),
    ] = datetime(2024, 12, 21, 13, tzinfo=timezone.utc)
    time_june: Annotated[
        datetime,
        _field(
            "Date and time (UTC)",
            "Sets the sun position.",
            11,
            visible="$root.scene.season === 'June'",
        ),
    ] = datetime(2024, 6, 21, 13, tzinfo=timezone.utc)


class Viewing(_Group):
    """Sensor viewing direction, as in the simulator's ``AngularViewing``."""

    zenith: Annotated[float, _field("Zenith (°)", "Viewing zenith angle.", 10)] = 0.0
    azimuth: Annotated[float, _field("Azimuth (°)", "Viewing azimuth angle.", 20)] = 0.0


class Sensor(_Group):
    """The simulated instrument, as in the simulator's ``SatelliteSensor``."""

    instrument: Annotated[
        _Instrument, _field("Instrument", "Simulated instrument.", 10)
    ] = "msi"
    viewing: Annotated[
        Viewing,
        _field(
            "Viewing",
            "Viewing direction.",
            20,
            locked=True,
            visible="instrument === 'msi'",
            layout="row",
        ),
    ] = Viewing()
    bands: Annotated[
        list[str],
        _field(
            "Bands",
            "Any of B1-B12 and B8A, at their native 10, 20 or 60 m resolution.",
            30,
            locked=True,
            visible="instrument === 'msi'",
        ),
    ] = ["B2", "B3", "B4", "B8"]
    samples_per_pixel: Annotated[
        int,
        _field(
            "Samples per pixel",
            "Monte Carlo samples, trading noise for time.",
            40,
            locked=True,
        ),
    ] = 4


class Simulation(_Group):
    """How it is observed, as in the simulator's ``SimulationConfig``.

    Only ``sensor.instrument`` is read. The rest shows what the full service
    configures.
    """

    illumination: Annotated[
        Illumination,
        _field("Illumination", "Date and time of the sun.", 10, locked=True),
    ] = Illumination()
    sensor: Annotated[Sensor, _field("Sensor", "The simulated instrument.", 20)] = (
        Sensor()
    )


@registry.process(
    id="observation-simulation-demo",
    title="Reference-site observation simulations (standard tier)",
    description=(
        "Returns pre-computed S2GOS radiative-transfer simulation results for one of "
        "five reference sites (Gobabeb, Frascati, Pisa, Jaén, Patagonia NP), a season "
        "(December or June) and an instrument (Sentinel-2 MSI, HYPSTAR-XR, or an "
        "oblique aerial RGB camera). No new simulation is run and the region of interest "
        "is fixed per site: this is a browse-only demonstration of what the full, paid S2GOS "
        "service produces, offered as the standard-tier entry point. "
    ),
    outputs={
        "dataset": Field(
            description=(
                "Simulation result as a Zarr store, openable with xarray. Sentinel-2 MSI "
                "is an EOPF-like L1C product, with one group per resolution under "
                "measurements/reflectance."
            )
        ),
        "image": Field(
            description="Rendered image. Only the RGB camera produces one; null otherwise."
        ),
        "metadata": Field(
            description=(
                "What was requested and what was served (site, season, instrument, "
                "acquisition time, dataset facts)."
            )
        ),
    },
)
def free_tier(
    scene: Annotated[
        Scene, _field("Scene", "Where and when, as in the scene configuration.", 10)
    ] = Scene(),
    simulation: Annotated[
        Simulation,
        _field(
            "Simulation", "How it is observed, as in the simulation configuration.", 20
        ),
    ] = Simulation(),
) -> tuple[PathRef, PathRef | None, dict]:
    """Serve precalculated results for various ROIs, instruments and seasons."""
    scene = Scene.model_validate(scene)
    simulation = Simulation.model_validate(simulation)
    site, season = scene.site, scene.season
    instrument = simulation.sensor.instrument
    entry = lookup(site, season, instrument)

    dataset = _checked_ref(entry, entry["dataset"])
    image_ref: PathRef | None = (
        resolve(entry["image"], "image/png") if entry.get("image") else None
    )
    if image_ref is not None and _is_local(image_ref) and not exists(image_ref):
        logger.warning("Image missing, continuing without it: %s", image_ref.href)
        image_ref = None

    logger.info("Reading %s", dataset.href)
    ds = open_dataset(dataset, engine="zarr")
    try:
        facts = _product_facts(ds) if instrument == "msi" else _dataset_facts(ds)
    finally:
        ds.close()

    metadata = {
        "site": site,
        "season": season,
        "instrument": instrument,
        "roi_wkt": ROI_WKT.get(site),
        "title": entry["title"],
        "acquired": entry["acquired"],
        **facts,
        "dataset_href": dataset.href,
        "image_href": image_ref.href if image_ref else None,
    }
    return dataset, image_ref, metadata


def _checked_ref(entry: dict, relative: str) -> PathRef:
    """Resolve one table path, insisting a local store actually exists."""
    ref = resolve(relative)
    if _is_local(ref) and not exists(ref):
        # The details go to the server log only: the message below reaches API clients
        # (job status), so it names no storage path or configuration.
        logger.error(
            "%r points at %r, which does not exist. Check RESULTS_BASE (currently %r), "
            "or set S2GOS_DEMO_RESULTS.",
            entry["title"],
            ref.href,
            RESULTS_BASE,
        )
        raise FileNotFoundError(
            f"The precalculated result '{entry['title']}' is not available at the moment."
        )
    return ref


def _product_facts(ds) -> dict:
    """Summarise an MSI product from its root ``other_metadata``, for the ``metadata``
    output. SAA goes back from the Sentinel-2 convention (from north, clockwise) to the
    Eradiate one of the other results (from east, counter-clockwise)."""
    other = ds.attrs["other_metadata"]
    saa = other.get("mean_sun_azimuth_angle_in_deg_for_all_bands_all_detectors")
    return {
        "sensor_id": other.get("sensor_id"),
        "created_at": other.get("created_at"),
        "sza": other.get("mean_sun_zenith_angle_in_deg_for_all_bands_all_detectors"),
        "saa": (90.0 - saa) % 360.0 if saa is not None else None,
        "bands": _band_centres(other),
    }


def _is_local(ref) -> bool:
    """Whether ``exists()`` is meaningful for this ref: http(s) always answers False."""
    return to_upath(ref).protocol not in ("http", "https")


def _dataset_facts(ds) -> dict:
    """Summarise an opened result store, for the ``metadata`` output."""
    wavelengths = np.asarray(ds["w"]).ravel() if "w" in ds else np.array([])
    return {
        "sensor_id": ds.attrs.get("sensor_id"),
        "created_at": ds.attrs.get("created_at"),
        "sza": _first(ds, "sza"),
        "saa": _first(ds, "saa"),
        "n_wavelengths": int(wavelengths.size),
        "wavelength_min_nm": float(wavelengths.min()) if wavelengths.size else None,
        "wavelength_max_nm": float(wavelengths.max()) if wavelengths.size else None,
        "variables": sorted(str(name) for name in ds.data_vars),
        "dimensions": {str(k): int(v) for k, v in ds.sizes.items()},
    }


def _first(ds, name: str) -> float | None:
    """First element of a coordinate, as a plain float (or None if absent)."""
    values = np.asarray(ds[name]).ravel() if name in ds else np.array([])
    return float(values[0]) if values.size else None


__all__ = [
    "ROI_WKT",
    "RESULTS",
    "SITES",
    "free_tier",
    "lookup",
    "resolve",
]
