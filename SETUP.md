# Setup on a new machine

Everything needed to run `examples/san_rossore_icos.py` from scratch on Linux or macOS.

## 1. Install pixi

[Pixi](https://pixi.sh) manages the Python environment.

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

Open a new shell, then check `pixi --version` prints a version.

## 2. Clone the repository

```bash
git clone --branch icos_san_rossore_v2 git@github.com:s2gos-dev/s2gos-mono.git
cd s2gos-mono
```

The example lives on the `icos_san_rossore_v2` branch, not `main`.

## 3. Build the environment

```bash
pixi install --frozen -e dev
```

`--frozen` installs exactly what `pixi.lock` records.

## 4. Install eradiate's atmosphere data

```bash
pixi run --frozen -e dev eradiate-init
```

Downloads the absorption, aerosol, solar-irradiance and instrument response datasets into
`~/.cache/eradiate` (`~/Library/Caches/eradiate` on macOS, set `ERADIATE_DATA_PATH` to put
them elsewhere). Once per machine.

## 5. Get the scene bundle

Download `san_rossore_icos_bundle.tar.gz` from sharepoint.

It holds every scene input that is not in git: DEM and landcover tiles, building
footprints, the tower, the nine TLS forest zones, the tree models, the material spectra and
the solar ephemeris.

## 6. Unpack the bundle

```bash
pixi run --frozen -e dev python scripts/setup_scene_bundle.py /path/to/san_rossore_icos_bundle.tar.gz
```

Unpacks the data into `s2gos_data/` and writes `s2gos_settings.yaml` pointing at it. Both
are git-ignored. An existing settings file is kept as `s2gos_settings.yaml.backup`.

## 7. Run the example

```bash
pixi run --frozen -e dev python examples/san_rossore_icos.py
```

Needs network on the first run, for the roads from Overpass. The `RUN_*` switches at
the top of the script choose which simulations run. Output lands in `san_rossore_icos/`: the
generated scene, `sim_output/dhp/` (DHP images), `sim_output/views/` (RGB views),
`sim_output/par/` (PAR irradiance, `par_in` and `par_out`, or `irradiance_550nm/` with
`PAR_FULL_BAND = False`), `sim_output/sentinel2_L01_20240111/` and so on (one Sentinel-2 EOPF
L1C product per line of `examples/geometries_s2_s2a_decim.txt`) and
`sim_output/sentinel3_L01_20240111/` and so on (one Sentinel-3 OLCI acquisition per line of
`examples/geometries_s3_decim.txt`).

## Troubleshooting

- **`pixi install` complains the lock file is out of date** — keep `--frozen` and pull the
  latest `pixi.lock` rather than re-solving.
- **`... not found in any search path`** — `s2gos_settings.yaml` does not point at the
  bundle. Re-run step 6.
- **eradiate reports a missing resource or absorption database** — re-run step 4.
- **The road download fails or times out** — Overpass is a shared public service that
  refuses or throttles requests when busy. Wait a few minutes and run again.
- **`Eradiate not available — skipping simulation`** — you are not in the `dev`
  environment. Use `-e dev` as in step 7.
