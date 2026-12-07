"""Plotters for standard-tier results. Kept apart from the process so that a notebook
importing them does not load procodile, which turns logging up to INFO on import."""

import numpy as np
import xarray as xr
from s2gos_utils.io import PathRef
from s2gos_utils.setting.credentials import get_credential
from s2gos_utils.setting.credentials.exceptions import CredentialNotFoundError
from upath import UPath

#: How to read the precalculated results without credentials. The objects under
#: s3://s2gos-output/free_tier_v2/ are public-read on OVH; OVH rejects unsigned
#: path-style requests, hence virtual-host addressing.
ANONYMOUS_S3 = {
    "anon": True,
    "endpoint_url": "https://s3.de.io.cloud.ovh.net",
    "config_kwargs": {"s3": {"addressing_style": "virtual"}},
}

#: The stores are zarr v2 with consolidated metadata. Saying so keeps zarr 3 from
#: probing for a v3 zarr.json first: reading anonymously, a missing key answers 403,
#: not 404, and the probe fails (see example/reading_standard_tier_results.md).
_ZARR_OPTIONS = {"engine": "zarr", "zarr_format": 2, "consolidated": True}


def _has_credential(ref: PathRef) -> bool:
    if not ref.cid:
        return False
    try:
        return get_credential(ref.cid) is not None
    except CredentialNotFoundError:
        return False


def _upath(ref: PathRef) -> UPath:
    """The path to read ``ref`` from: with its credential where one is configured,
    otherwise, for S3, anonymously from the public copy."""
    if ref.href.startswith("s3://") and not _has_credential(ref):
        return UPath(ref.href, **ANONYMOUS_S3)
    return ref.upath


def _mapper(ref: PathRef):
    """A key-value mapper on ``ref``, for xarray's zarr engine."""
    path = _upath(ref)
    return path.fs.get_mapper(path.path)


def _as_ref(value):
    """Coerce to a ``PathRef``. A job's results arrive as OGC ``Link``s, object or dict,
    which carry the path but are not path-like."""
    if value is None or isinstance(value, PathRef):
        return value
    if isinstance(value, dict):
        return PathRef.model_validate(value)
    href = getattr(value, "href", None)
    return PathRef(str(href)) if href is not None else value


def _read(ref, *names) -> tuple:
    """Named variables from one store, as plain arrays, leaving nothing open."""
    ds = xr.open_dataset(_mapper(_as_ref(ref)), **_ZARR_OPTIONS)
    try:
        return tuple(np.asarray(ds[name], dtype=float) for name in names)
    finally:
        ds.close()


def _band_centres(other_metadata: dict) -> dict[str, float]:
    """Centre wavelength in nm per band, keyed ``B2`` … ``B8A``, from an MSI product's
    ``band_description``."""
    return {
        f"B{key.lstrip('0')}": entry["central_wavelength"]
        for key, entry in other_metadata["band_description"].items()
    }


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


def _product(dataset) -> tuple[dict[str, "xr.DataArray"], dict[str, float]]:
    """The reflectance of every band of an MSI product, keyed ``B2`` … ``B8A``, each on
    its own grid and north-up, and the bands' centre wavelengths in nm."""
    tree = xr.open_datatree(_mapper(_as_ref(dataset)), **_ZARR_OPTIONS)
    try:
        reflectance = tree["measurements/reflectance"]
    except KeyError:
        raise ValueError(
            "plot_bands() and true_color() need a Sentinel-2 MSI result, an EOPF-like "
            "L1C product. This one is another instrument's dataset."
        ) from None
    bands = {
        f"B{name[1:].lstrip('0').upper()}": group[name]
        for group in reflectance.children.values()
        for name in group.data_vars
    }
    return bands, _band_centres(tree.attrs["other_metadata"])


def _band_maps(outputs) -> list[tuple[str, float, "np.ndarray"]]:
    """``(band, centre_nm, reflectance map)`` per band, in wavelength order."""
    dataset, _ = _unwrap(outputs, "dataset")
    bands, centres = _product(dataset)
    maps = [
        (band, centres[band], np.asarray(values, dtype=float))
        for band, values in bands.items()
    ]
    return sorted(maps, key=lambda row: row[1])


def plot_bands(outputs, figsize=None, columns: int = 4):
    """Draw the TOA reflectance map of every band, one panel per band.

    Each band has its own stretch and colorbar, since their ranges differ by orders of
    magnitude (B10 cirrus sits near zero) and their grids by GSD (10, 20 or 60 m).

    Args:
        outputs: A standard-tier result -- JobResults, its .root dict, or just the dataset reference.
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
        fig.colorbar(shown, ax=axis, shrink=0.8, label="TOA reflectance")
    for axis in axes.ravel():
        axis.axis("off")

    _annotate(fig, metadata)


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


def _composite(bands: dict):
    """Stack B4/B3/B2 reflectance into a ``(y, x, 3)`` sRGB array in [0, 1].

    Applies Sentinel Hub's L1C-optimized rendering: Rayleigh removal, highlight-
    compressing contrast enhancement, offset gamma, saturation boost, sRGB transfer.

    Raises:
        ValueError: if any of the three visible bands is missing.
    """
    missing = [band for band in ("B4", "B3", "B2") if band not in bands]
    if missing:
        raise ValueError(
            f"A true-colour composite needs B4, B3 and B2. This result has "
            f"{sorted(bands)} and is missing {missing}."
        )

    channels = [
        np.asarray(bands[band], dtype=float) - _RAYLEIGH[band]
        for band in ("B4", "B3", "B2")
    ]

    rgb = _adj(np.stack(channels, axis=-1))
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
    """Draw a Sentinel-2 MSI result as a true-colour composite: B4/B3/B2 as red/green/blue.

    Args:
        outputs: A standard-tier result -- JobResults, its .root dict, or just the dataset reference.
        figsize: Figure size in inches.
    """
    import matplotlib.pyplot as plt

    dataset, metadata = _unwrap(outputs, "dataset")
    rgb = _composite(_product(dataset)[0])

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.imshow(rgb)
    ax.axis("off")
    _annotate(fig, metadata, "true colour (B4/B3/B2)")


def _valid_hcrf(hcrf):
    """Blank samples above 1.0. In a saturated water-vapour band the surface irradiance
    goes to zero and ``HCRF = pi * L / E_boa`` runs away, reaching 222 at Gobabeb. NaN
    breaks the drawn line there rather than flattening the rest of the spectrum."""
    return np.where(hcrf > 1.0, np.nan, hcrf)


def plot_hypstar(outputs, figsize=(9, 4.5)):
    """Draw a HYPSTAR result: hemispherical-conical reflectance against wavelength.

    Args:
        outputs: A standard-tier result -- JobResults, its .root dict, or just the dataset reference.
        figsize: Figure size in inches.
    """
    import matplotlib.pyplot as plt

    dataset, metadata = _unwrap(outputs, "dataset")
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
        outputs: A standard-tier result -- JobResults, its .root dict, or just the image reference.
        figsize: Figure size in inches, 16:9 to match the camera film.
    """
    import matplotlib.pyplot as plt

    image, metadata = _unwrap(outputs, "image")
    ref = _as_ref(image)
    if ref is None:
        raise ValueError(
            "show_rgb_image() needs a whole standard-tier result or its image reference, "
            "and only the RGB camera runs render an image."
        )

    with _upath(ref).open("rb") as stream:
        picture = plt.imread(stream, format="png")

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.imshow(picture)
    ax.axis("off")
    _annotate(fig, metadata, "rendered image")


__all__ = ["plot_bands", "plot_hypstar", "show_rgb_image", "true_color"]
