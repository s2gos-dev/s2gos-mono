"""The S2GOS free tier demo: browse precalculated results."""

import logging
import os
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, NamedTuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from s2gos_utils.coordinates import CoordinateSystem
from s2gos_utils.io import PathRef, exists, open_dataset, to_upath
from shapely import to_wkt

from .registry import registry

logger = logging.getLogger(__name__)

#: The precalculated results on OVH Object Storage, read through credential ``s3ovh``.
_DEFAULT_BASE = "s3://s2gos-output/free_tier"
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

#: The 13 MSI bands, spelled as in the store names.
_MSI_BANDS = ("1", "2", "3", "4", "5", "6", "7", "8", "8a", "9", "10", "11", "12")


class ReferenceSite(NamedTuple):
    """One reference site: its results folder, display name, ROI and overpasses."""

    folder: str
    name: str
    lat: float
    lon: float
    size_km: float
    #: UTC sensing time of the Sentinel-2 overpass simulated, per season.
    overpasses: dict[str, str]


#: Every reference site. Overpass times are from
#: ``scripts/s2_overpass_true_color/overpasses.json``.
SITES: dict[str, ReferenceSite] = {
    "Gobabeb": ReferenceSite(
        folder="gobabeb",
        name="Gobabeb",
        lat=-23.6015417,
        lon=15.1258696,
        size_km=10.0,
        overpasses={"June": "2025-06-22T08:45", "December": "2025-12-19T08:52"},
    ),
    "Frascati": ReferenceSite(
        folder="frascati",
        name="Frascati",
        lat=41.8210,
        lon=12.5700,
        size_km=20.0,
        overpasses={"June": "2025-06-20T10:00", "December": "2025-12-27T10:04"},
    ),
    "Pisa": ReferenceSite(
        folder="pisa",
        name="Pisa",
        lat=43.7320,
        lon=10.3500,
        size_km=15.0,
        overpasses={"June": "2025-06-23T10:10", "December": "2025-12-13T10:13"},
    ),
    "Jaén": ReferenceSite(
        folder="jaen",
        name="Jaén",
        lat=37.78802,
        lon=-3.778123,
        size_km=10.0,
        overpasses={"June": "2025-06-21T10:56", "December": "2025-12-18T11:03"},
    ),
    "PNP": ReferenceSite(
        folder="pnp",
        name="Patagonia NP",
        lat=-46.9097,
        lon=-72.4500,
        size_km=10.0,
        overpasses={"June": "2025-06-28T14:27", "December": "2024-12-25T14:27"},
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
    root = f"{site.folder}/{season.lower()}"
    acquired = site.overpasses[season]
    results = {
        "msi": {
            "bands": {
                f"B{band.upper()}": f"{root}/MSI/{site.folder}_sentinel2_s2-{band}.zarr"
                for band in _MSI_BANDS
            },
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


_LOCKED_NOTE = "Not available in MIRROR's free tier."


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
        locked: Grey the field out, noting it is not in the free tier. Locking a group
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
    title="Reference-site observation simulations (free tier)",
    description=(
        "Returns pre-computed S2GOS radiative-transfer simulation results for one of "
        "five reference sites (Gobabeb, Frascati, Pisa, Jaén, Patagonia NP), a season "
        "(December or June) and an instrument (Sentinel-2 MSI, HYPSTAR-XR, or an "
        "oblique aerial RGB camera). No new simulation is run and the region of interest "
        "is fixed per site: this is a browse-only demonstration of what the full, paid S2GOS "
        "service produces, offered as the free-tier entry point. "
    ),
    outputs={
        "dataset": Field(
            description="Simulation result as a Zarr store, openable with xarray."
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
) -> tuple[PathRef | dict, PathRef | None, dict]:
    """Serve precalculated results for various ROIs, instruments and seasons."""
    scene = Scene.model_validate(scene)
    simulation = Simulation.model_validate(simulation)
    site, season = scene.site, scene.season
    instrument = simulation.sensor.instrument
    entry = lookup(site, season, instrument)

    bands = entry.get("bands")
    refs = (
        {band: _checked_ref(entry, path) for band, path in bands.items()}
        if bands
        else _checked_ref(entry, entry["dataset"])
    )

    image_ref: PathRef | None = (
        resolve(entry["image"], "image/png") if entry.get("image") else None
    )
    if image_ref is not None and _is_local(image_ref) and not exists(image_ref):
        logger.warning("Image missing, continuing without it: %s", image_ref.href)
        image_ref = None

    # Facts common to every band are read from one store; B4 by preference, only so that
    # the same one is reported run to run.
    reference = (
        refs
        if isinstance(refs, PathRef)
        else refs.get("B4") or next(iter(refs.values()))
    )

    logger.info("Reading %s", reference.href)
    ds = open_dataset(reference)
    try:
        metadata = {
            "site": site,
            "season": season,
            "instrument": instrument,
            "roi_wkt": ROI_WKT.get(site),
            "title": entry["title"],
            "acquired": entry["acquired"],
            **_dataset_facts(ds),
            "dataset_href": reference.href,
            "image_href": image_ref.href if image_ref else None,
        }
    finally:
        ds.close()

    if bands:
        metadata["bands"] = {band: _band_centre(ref) for band, ref in refs.items()}

    return refs, image_ref, metadata


def _checked_ref(entry: dict, relative: str) -> PathRef:
    """Resolve one table path, insisting a local store actually exists."""
    ref = resolve(relative)
    if _is_local(ref) and not exists(ref):
        raise FileNotFoundError(
            f"'{entry['title']}' points at {ref.href!r}, which does not exist. "
            f"Check RESULTS_BASE (currently {RESULTS_BASE!r}), or set S2GOS_DEMO_RESULTS."
        )
    return ref


def _read(ref, *names) -> tuple:
    """Named variables from one store, as plain arrays, leaving nothing open."""
    ds = open_dataset(_as_ref(ref))
    try:
        return tuple(np.asarray(ds[name], dtype=float) for name in names)
    finally:
        ds.close()


def _band_centre(ref) -> float:
    """A band's SRF-weighted centre wavelength in nm, from the store's ``w_srf``."""
    return float(_read(ref, "w_srf")[0].ravel()[0])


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


def _as_ref(value):
    """Coerce to a ``PathRef``. A job's results arrive as OGC ``Link``s, object or dict,
    which carry the path but are not path-like."""
    if value is None or isinstance(value, PathRef):
        return value
    if isinstance(value, dict):
        return PathRef.model_validate(value)
    href = getattr(value, "href", None)
    return PathRef(str(href)) if href is not None else value


def _caption(metadata: dict) -> str:
    """One line of acquisition facts, for the foot of a figure."""
    sza, saa = metadata.get("sza"), metadata.get("saa")
    bands = metadata.get("bands") or {}
    bits = [
        f"SZA {sza:.1f}°" if sza is not None else None,
        f"SAA {saa:.1f}°" if saa is not None else None,
        f"bands {', '.join(sorted(bands, key=bands.get))} "
        f"({min(bands.values()):.0f}-{max(bands.values()):.0f} nm)"
        if bands
        else None,
        f"run {metadata['created_at'][:19]}" if metadata.get("created_at") else None,
    ]
    return "   |   ".join(bit for bit in bits if bit)


def _annotate(fig, metadata: dict, subtitle: str = ""):
    """Put the run's title above a figure and its acquisition facts below."""
    title = metadata.get("title", "Precalculated result")
    if metadata.get("acquired"):
        title += f" -- {metadata['acquired'].replace('T', ' ')} UTC"
    fig.suptitle(f"{title}\n{subtitle}" if subtitle else title, fontsize=12)
    caption = _caption(metadata)
    if caption:
        fig.supxlabel(caption, fontsize=8, color="#444444")


_BAND_COLOURS = {"B2": "#1f77b4", "B3": "#2ca02c", "B4": "#d62728", "B8": "#7f2704"}


def _unwrap(outputs, name: str) -> tuple:
    """The named output and its metadata, given any of: the client's ``JobResults``,
    its ``.root`` dict, a plain ``free_tier()`` result dict, or just the one output
    named here.

    Every plotter takes any of these, so callers never need to remember which form a
    particular plotter wants.
    """
    root = getattr(outputs, "root", None)
    if isinstance(root, dict):
        outputs = root
    if isinstance(outputs, dict) and "metadata" in outputs:
        return outputs.get(name), outputs["metadata"]
    return outputs, {}


def _band_refs(dataset) -> dict:
    """Coerce a ``{band: ref}`` mapping, rejecting anything that is not banded."""
    if not isinstance(dataset, dict) or not dataset or "href" in dataset:
        raise ValueError(
            "plot_bands() and true_color() need a banded result: a {band: reference} "
            "mapping, as an msi run returns. This one wires a single store."
        )
    return {band: _as_ref(ref) for band, ref in dataset.items()}


def _band_maps(outputs) -> list[tuple[str, float, "np.ndarray"]]:
    """``(band, centre_nm, brf_srf map)`` per band, in wavelength order."""
    dataset, metadata = _unwrap(outputs, "dataset")
    centres = metadata.get("bands") or {}
    maps = []
    for band, ref in _band_refs(dataset).items():
        w_srf, brf = _read(ref, "w_srf", "brf_srf")
        centre = centres.get(band) or float(w_srf.ravel()[0])
        maps.append((band, centre, _north_up(brf.squeeze())))
    return sorted(maps, key=lambda row: row[1])


def plot_bands(outputs, figsize=None, columns: int = 4):
    """Draw the ``brf_srf`` map of every band, one panel per band.

    Each band has its own stretch and colorbar, since their ranges differ by orders of
    magnitude (B10 cirrus sits near zero) and their grids by GSD (10, 20 or 60 m).

    Args:
        outputs: A free-tier result -- JobResults, its .root dict, or just the dataset mapping.
        figsize: Figure size in inches. Defaults to 4 inches per panel.
        columns: Panels per row.
    """
    import matplotlib.pyplot as plt

    _, metadata = _unwrap(outputs, "dataset")
    maps = _band_maps(outputs)

    ncols = min(columns, len(maps))
    nrows = -(-len(maps) // ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize or (4 * ncols, 4 * nrows),
        layout="constrained",
        squeeze=False,
    )

    for axis, (band, centre, values) in zip(axes.ravel(), maps):
        low, high = np.nanpercentile(values, [2, 98])
        shown = axis.imshow(values, cmap="gray", vmin=low, vmax=high)
        axis.set_title(
            f"{band} ({centre:.0f} nm)   mean {np.nanmean(values):.3f}",
            fontsize=10,
            color=_BAND_COLOURS.get(band, "#333333"),
        )
        fig.colorbar(shown, ax=axis, shrink=0.8, label="BRF")
    for axis in axes.ravel():
        axis.axis("off")

    _annotate(fig, metadata)


def _north_up(array):
    """Flip a ``y_index``-indexed map for display: row 0 is the southern edge of the
    grid, while ``imshow`` draws row 0 at the top."""
    return array[::-1]


# Sentinel Hub's "L1C True Color Optimized" evalscript, transcribed from
# https://custom-scripts.sentinel-hub.com/sentinel-2/l1c_optimized/
_MAX_R = 3.0  # max reflectance
_MID_R = 0.13
_SAT = 1.3
_GAMMA = 2.3
_G_OFF = 0.01
#: Minimum Rayleigh scattering removed before the tone curve, per band.
_RAYLEIGH = {"B4": 0.013, "B3": 0.024, "B2": 0.041}


def _adj(a, tx: float = _MID_R, ty: float = 1.0, max_c: float = _MAX_R):
    """Contrast enhancement with highlight compression (the script's ``adj``)."""
    ar = np.clip(a / max_c, 0.0, 1.0)
    return (
        ar
        * (ar * (tx / max_c + ty - 1.0) - ty)
        / (ar * (2.0 * tx / max_c - 1.0) - tx / max_c)
    )


def _composite(refs: dict):
    """Stack B4/B3/B2 ``brf_srf`` into a ``(y, x, 3)`` sRGB array in [0, 1].

    Applies Sentinel Hub's L1C-optimized rendering: Rayleigh removal, highlight-
    compressing contrast enhancement, offset gamma, saturation boost, sRGB transfer.

    Raises:
        ValueError: if any of the three visible bands is missing.
    """
    missing = [band for band in ("B4", "B3", "B2") if band not in refs]
    if missing:
        raise ValueError(
            f"A true-colour composite needs B4, B3 and B2; this result has "
            f"{sorted(refs)} and is missing {missing}."
        )

    channels = [
        _read(refs[band], "brf_srf")[0].squeeze() - _RAYLEIGH[band]
        for band in ("B4", "B3", "B2")
    ]

    rgb = _adj(_north_up(np.stack(channels, axis=-1)))
    # adjGamma: gamma with a small offset, renormalised to [0, 1].
    off_pow = _G_OFF**_GAMMA
    rgb = (np.power(rgb + _G_OFF, _GAMMA) - off_pow) / (
        (1.0 + _G_OFF) ** _GAMMA - off_pow
    )
    # satEnh: pull each channel away from the pixel's own mean.
    rgb = np.clip(
        rgb.mean(axis=-1, keepdims=True) * (1.0 - _SAT) + rgb * _SAT, 0.0, 1.0
    )
    # sRGB: linear light to display. The clip inside the original transfer function is
    # dropped -- the line above already left every value in [0, 1].
    display = np.where(
        rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.power(rgb, 0.41666666666) - 0.055
    )
    return np.clip(display, 0.0, 1.0)


def true_color(outputs, figsize=(8, 8)):
    """Draw a banded result as a true-colour composite: B4/B3/B2 as red/green/blue.

    Args:
        outputs: A free-tier result -- JobResults, its .root dict, or just the dataset mapping.
        figsize: Figure size in inches.
    """
    import matplotlib.pyplot as plt

    dataset, metadata = _unwrap(outputs, "dataset")
    rgb = _composite(_band_refs(dataset))

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.imshow(rgb)
    ax.axis("off")
    _annotate(fig, metadata, "true colour (B4/B3/B2)")


def _valid_hcrf(hcrf):
    """Blank samples above 1.0. In a saturated water-vapour band the surface irradiance
    goes to zero and ``HCRF = pi * L / E_boa`` runs away, reaching 222 at Gobabeb; NaN
    breaks the drawn line there rather than flattening the rest of the spectrum."""
    return np.where(hcrf > 1.0, np.nan, hcrf)


def plot_hypstar(outputs, figsize=(9, 4.5)):
    """Draw a HYPSTAR result: hemispherical-conical reflectance against wavelength.

    Args:
        outputs: A free-tier result -- JobResults, its .root dict, or just the dataset reference.
        figsize: Figure size in inches.
    """
    import matplotlib.pyplot as plt

    dataset, metadata = _unwrap(outputs, "dataset")
    if isinstance(dataset, dict) and "href" not in dataset:
        raise ValueError(
            f"plot_hypstar() needs a single-store result; this one is banded "
            f"({sorted(dataset)}). Use plot_bands() or true_color() instead."
        )
    w, hcrf = _read(_as_ref(dataset), "w", "hcrf")

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.plot(w.ravel(), _valid_hcrf(hcrf.squeeze()), color="#1f77b4", lw=1.2)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("HCRF")
    ax.set_xlim(w.min(), w.max())
    ax.set_ylim((0.0, 0.8))
    ax.grid(alpha=0.3, linestyle="--")
    _annotate(fig, metadata, "HCRF spectrum")


def show_rgb_image(outputs, figsize=(12, 6.75)):
    """Draw the rendered image of an RGB camera result.

    Args:
        outputs: A free-tier result -- JobResults, its .root dict, or just the image reference.
        figsize: Figure size in inches, 16:9 to match the camera film.
    """
    import matplotlib.pyplot as plt

    image, metadata = _unwrap(outputs, "image")
    ref = _as_ref(image)
    if ref is None:
        raise ValueError(
            "show_rgb_image() needs a whole free-tier result or its image reference, "
            "and only the RGB camera runs render an image."
        )

    with to_upath(ref).open("rb") as stream:
        picture = plt.imread(stream, format="png")

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.imshow(picture)
    ax.axis("off")
    _annotate(fig, metadata, "rendered image")


__all__ = [
    "ROI_WKT",
    "RESULTS",
    "SITES",
    "free_tier",
    "lookup",
    "plot_bands",
    "plot_hypstar",
    "resolve",
    "show_rgb_image",
    "true_color",
]
