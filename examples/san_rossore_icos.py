"""San Rossore ICOS tower: DHP images, RGB views, PAR flux and Sentinel-2 and -3 acquisitions.

Generates a scene centred on the tower, then runs the simulations switched on below:

- DHP: hemispherical photos from the ground under a constant (uniform) sky, in mono.
- Views: an isometric and a top-down RGB view under the sun, in mono.
- PAR: irradiance above and below the canopy at the tower, over 400-700 nm in ckd or at
  one wavelength in mono.
- Sentinel-2: MSI L1C acquisitions over the target, one per line of its geometry file, in
  ckd.
- Sentinel-3: OLCI acquisitions over the target, one per line of its geometry file, in ckd.

mono renders a few single wavelengths. ckd integrates over whole instrument bands, which
is slower and gives the band values a real sensor would measure.

Setup: see SETUP.md. Run: pixi run --frozen -e dev python examples/san_rossore_icos.py
"""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from s2gos_apps.sim_util import top_down_perspective_sensor
from s2gos_generator.core.config import (
    AerosolDataset,
    BoxGeometry,
    BufferConfig,
    BuildingsConfig,
    ExclusionZone,
    MeshRefinementConfig,
    MolecularAtmosphereConfig,
    ParticleLayerConfig,
    ThermophysicalConfig,
    UniformDistribution,
    VegetationPlacementConfig,
    VegetationSpecies,
    WaysConfig,
    XmlSceneConfig,
    create_scene_config,
)
from s2gos_generator.core.config.vegetation import WayExclusionConfig
from s2gos_generator.core.pipeline import SceneGenerationPipeline
from s2gos_simulator.backends.eradiate.backend import (
    ERADIATE_AVAILABLE,
    EradiateBackend,
)
from s2gos_simulator.config import (
    AngularFromOriginViewing,
    AngularViewing,
    ConstantIllumination,
    DirectionalIllumination,
    FisheyeLens,
    GroundInstrumentType,
    GroundSensor,
    LookAtViewing,
    PostProcessingOptions,
    SatelliteSensor,
    SimulationConfig,
    SpectralResponse,
)
from upath import UPath

# Settings, this is the part you normally edit
# What to simulate, see the list at the top.
RUN_DHP = True
RUN_VIEWS = True
RUN_PAR = True
RUN_SENTINEL2 = True
RUN_SENTINEL3 = True

# Scene size, as full side lengths of squares centred on the tower. The target is the
# detailed part: 10 m DEM and landcover, 2.5 m material map, vegetation and buildings.
# The buffer is coarse 100 m terrain around it that fills the view to the horizon.
TARGET_KM = 10.0
BUFFER_KM = 30.0
RESOLUTION_M = 10.0
RANDOM_SEED = 13
OUTPUT_DIR = "./san_rossore_icos"

# PAR: True integrates 400-700 nm in ckd mode (W m-2). False simulates the single
# wavelength below in mono mode (W m-2 nm-1), much faster.
PAR_FULL_BAND = True
PAR_MONO_WAVELENGTH_NM = 550.0

OBS_DATE = datetime(2024, 6, 21, 12, 0, 0)  # UTC, the sun of the views and PAR

# Sentinel-2 and Sentinel-3 take their sun and view from their geometry file, one
# simulation per line: sun zenith, sun azimuth, view zenith, view azimuth in degrees
# (azimuths clockwise from north) and the date as DYYYYMMDD.
EXAMPLES_DIR = Path(__file__).parent
S2_GEOMETRIES = EXAMPLES_DIR / "geometries_s2_s2a_decim.txt"
S3_GEOMETRIES = EXAMPLES_DIR / "geometries_s3_decim.txt"
# Line numbers to run, from 1. None runs every line, [1] tries a change on one.
S2_LINES = None
S3_LINES = None

# Sentinel-2A MSI, written as one EOPF L1C product per line.
S2_BANDS = ["2", "3", "4", "8"]  # the 10 m bands
# Samples per pixel. In ckd too few stop with "cannot distribute N samples ... must be
# at least M", then set it to at least M. The same holds for S3_SPP.
S2_SPP = 1200
# Footprint side, up to TARGET_KM, a whole multiple of the pixel size of every band
# chosen (10, 20 or 60 m).
S2_TARGET_KM = 10.0

# Sentinel-3A OLCI, each band saved as its own dataset.
S3_BANDS = None  # None is all 21
S3_TARGET_KM = 9.9  # a whole number of 300 m OLCI pixels inside the target
S3_SPP = 1200

# Render cost: 1.0 -> 6000x4000 (full), 0.25 -> 1500x1000 (preview), 0.1 -> smoke test.
FISHEYE_SCALE = 0.5
FISHEYE_SPP = 4
CAMERA_SPP = 16  # the two RGB views

# The TLS forest: 9 zones of 100 m tiling 300 x 300 m around the tower, ZE is the
# central plot. Drop zones to save memory.
# FOREST_ZONES = ["ZA", "ZB", "ZC", "ZD", "ZE", "ZF", "ZG", "ZH", "ZI"]
FOREST_ZONES = ["ZE"]
FOREST_EXTENT_M = 300.0
# Lifts the TLS ground at the tower (-1.58 m in the TLS frame) onto the DEM.
FOREST_ELEVATION_OFFSET = 1.58
# -0.933 if the TLS axes are UTM 32N grid rather than true north (unconfirmed).
FOREST_ROTATION_Z = 0.0

# Where things are at the site
# The ICOS tower is the scene origin: scene metres are metres east and north of it.
TOWER_LAT, TOWER_LON = 43.732022, 10.290910
# Centre of plot CP01 in the TLS frame (UTM 32N minus the TLS origin 603967 E, 4842923 N),
# east and north in metres. The TLS sits at the scene origin unrotated, so these are scene x and y.
# Matched by eye against the 2026-11-04 photos, moving it moves all nine cameras.
CP01_TLS = (-35.49, 2.71)
DHP_LENS_HEIGHT = 1.3  # lens top above the ground, ICOS protocol

# Calibrated DHP lens: rho(theta) = A*theta + B*theta**2, optical centre and image
# circle in pixels at CALIBRATION_RESOLUTION. Pixels outside the image circle are black.
CALIBRATION_RESOLUTION = (6000, 4000)
DHP_LENS = FisheyeLens(
    projection_model="polynomial",
    lens_coefficients=[0.7195, -0.0637],  # Lens A, Lens B
    center_x=3017,  # Lens X
    center_y=1989,  # Lens Y
    image_circle_radius=1643,  # Maximum Radius
    calibration_resolution=CALIBRATION_RESOLUTION,
)

# The nine DHP points of a circular ICOS plot (Appendix C of the ICOS forest
# instructions): (number, name, east, north) in metres from the plot centre.
DHP_OFFSETS = [
    (1, "center", 0.0, 0.0),
    (2, "north", 0.0, 21.21),
    (3, "north_east", 10.61, 10.61),
    (4, "east", 21.21, 0.0),
    (5, "south_east", 10.61, -10.61),
    (6, "south", 0.0, -21.21),
    (7, "south_west", -10.61, -10.61),
    (8, "west", -21.21, 0.0),
    (9, "north_west", -10.61, 10.61),
]

# PAR collectors on the tower's sensor arm, in metres in the tower's own frame: z is up
# from the tower base, and the tower is turned 180 deg, so +y points south.
TOWER_ASSET = "san_rossore_tower_san_rossore_tower"
PAR_IN_OFFSET = [0.017, 8.305, 25.407]  # facing up: incoming
PAR_OUT_OFFSET = [0.017, 8.305, 24.367]  # facing down: reflected by the stand

# Tree models from the Wytham Woods library, each tree picks one at random. The shrubs
# are the smallest of them scaled down.
WYTHAM_TREES = [
    f"tree_{tid}.xml"
    for tid in (
        "8109",
        "8110",
        "654b",
        "1713",
        "8193",
        "8075a",
        "8057b",
        "8056",
        "2024b",
        "1016",
        "46",
        "118",
        "8149b",
        "8097",
    )
]
WYTHAM_SHRUB = "tree_2024b.xml"


# Scene generation
def generate_scene():
    """Generate the scene, or reuse the cached one. Returns its description and folder."""
    tower_lonlat = (TOWER_LON, TOWER_LAT)
    config = create_scene_config(
        scene_name="san_rossore_icos",
        center_lat=TOWER_LAT,
        center_lon=TOWER_LON,
        aoi_size_km=TARGET_KM,
        output_dir=OUTPUT_DIR,
        data_overrides={"material_config_path": "materials.json"},
        dem_resolution_m=RESOLUTION_M,
        landcover_resolution_m=RESOLUTION_M,
    )
    config.ways = WaysConfig(
        enabled=True,
        source="overpass",
        mesh_gradient_threshold=0.3,
    )
    config.buildings = BuildingsConfig(
        material={"concrete": 0.5, "brick": 0.1, "cement_cinder": 0.4},
        pitched_roof_proportion=0.95,
        roof_material="shingle",
        base_skirt_m=4.0,
    )
    config.mesh_refinement = MeshRefinementConfig(
        decimation_depth=2,
        decimation_tolerance_m=0.1,
    )
    # Material map of the target. The landcover is 10 m, so a finer map only sharpens
    # class edges, and memory grows with the square: 1 m takes 6 times as much as 2.5 m.
    config.texture_resolution_m = 2.5
    config.buffer = BufferConfig(size_km=BUFFER_KM)

    config.xml_scenes.append(
        XmlSceneConfig(
            xml_path="san_rossore_tower.xml",
            base_coordinate=tower_lonlat,
            coord_type="geographic",
            elevation_offset=0.1,
            rotation_z=180,
        )
    )

    config.vegetation_placement = VegetationPlacementConfig(
        enabled=True,
        landcover_species_mapping={
            10: [  # Treecover
                VegetationSpecies(
                    name="trees",
                    asset_xml_paths=WYTHAM_TREES,
                    density_per_hectare=155,
                    scale_min=0.8,
                    scale_max=1.4,
                )
            ],
            20: [  # Shrubland
                VegetationSpecies(
                    name="shrubs",
                    asset_xml_paths=[WYTHAM_SHRUB],
                    density_per_hectare=40.0,
                    scale_min=0.4,
                    scale_max=0.8,
                )
            ],
        },
        way_exclusion=WayExclusionConfig(enabled=True, buffer_m=1.2),
        density_variation=0.5,
        min_spacing=0.1,
        max_instances_per_pixel=2500,
        spillover_max_distance_m=50.0,
        spillover_compatibility={  # ESA WorldCover classes
            30: 0.9,  # grassland
            20: 0.5,  # shrubland
            60: 0.5,  # bare or sparse vegetation
            100: 0.5,  # moss and lichen
        },
        random_seed=RANDOM_SEED,
    )

    # The TLS forest, one rayshade scene per zone, all in the tower-centred TLS frame.
    config.xml_scenes.extend(
        XmlSceneConfig(
            xml_path=f"sr_rayshade_{zone}.xml",
            base_coordinate=tower_lonlat,
            coord_type="geographic",
            elevation_offset=FOREST_ELEVATION_OFFSET,
            rotation_z=FOREST_ROTATION_Z,
            fix_blender_coords=False,
        )
        for zone in FOREST_ZONES
    )

    # Keep procedural vegetation and buildings out of the measured forest.
    config.exclusion_zones = [
        ExclusionZone(
            zone_id="tls_forest",
            geometry=BoxGeometry(
                center=tower_lonlat,
                coord_type="geographic",
                width=FOREST_EXTENT_M,
                height=FOREST_EXTENT_M,
            ),
        )
    ]

    config.set_atmosphere_heterogeneous(
        molecular_config=MolecularAtmosphereConfig(
            thermoprops=ThermophysicalConfig(
                identifier="afgl_1986-us_standard",
            ),
        ),
        particle_layers=[
            ParticleLayerConfig(
                aerosol_dataset=AerosolDataset.SIXSV_CONTINENTAL,
                optical_thickness=0.1,
                altitude_bottom=1000.0,
                altitude_top=1500.0,
                distribution=UniformDistribution(),
            )
        ],
    )

    pipeline = SceneGenerationPipeline(config)
    pipeline.visualize_dag()
    scene_description = pipeline.run()
    print(f"Scene generated: {config.scene_output_dir}")
    print(f"  objects: {len(scene_description.objects)}")
    return scene_description, config.scene_output_dir


# The simulations, one function each
def sun(date: datetime) -> DirectionalIllumination:
    """The sun over the tower at a UTC date."""
    return DirectionalIllumination.from_date_and_location(date, TOWER_LAT, TOWER_LON)


def dhp_simulation() -> SimulationConfig:
    """The DHP grid of plot CP01, 1.3 m above the ground, under a constant sky."""
    fx, fy = CP01_TLS
    resolution = [round(n * FISHEYE_SCALE) for n in CALIBRATION_RESOLUTION]
    return SimulationConfig(
        name="san_rossore_icos_dhp",
        illumination=ConstantIllumination(),
        sensors=[
            GroundSensor(
                id=f"fisheye_{dhp_no}_{name}",
                instrument=GroundInstrumentType.FISHEYE_CAMERA,
                viewing=LookAtViewing(
                    origin=[fx + dx, fy + dy, DHP_LENS_HEIGHT],
                    target=[fx + dx, fy + dy, 500.0],  # straight up
                    up=[0, 1, 0],
                    terrain_relative_height=True,  # origin z is above the DEM
                ),
                srf=SpectralResponse(type="delta", wavelengths=[440.0, 550.0, 660.0]),
                lens=DHP_LENS,
                resolution=resolution,
                samples_per_pixel=FISHEYE_SPP,
                post_processing=PostProcessingOptions(
                    apply_srf=False, generate_rgb_image=True
                ),
            )
            for dhp_no, name, dx, dy in DHP_OFFSETS
        ],
        backend_hints={"eradiate": {"mode": "mono"}},
    )


def views_simulation() -> SimulationConfig:
    """An isometric view of the tower from the south-west and a nadir view of the target."""
    top_down = top_down_perspective_sensor(
        TARGET_KM, fov=45, spp=CAMERA_SPP, resolution=[1280, 1280]
    )
    top_down.id = "top_down"
    return SimulationConfig(
        name="san_rossore_icos_views",
        illumination=sun(OBS_DATE),
        sensors=[
            GroundSensor(
                id="isometric",
                instrument=GroundInstrumentType.PERSPECTIVE_CAMERA,
                viewing=LookAtViewing(
                    origin=[-120.0, -120.0, 120.0],
                    target=[0.0, 0.0, 10.0],  # the tower
                    up=[0, 0, 1],
                    terrain_relative_height=True,
                ),
                srf=SpectralResponse(type="delta", wavelengths=[440.0, 550.0, 660.0]),
                fov=40,
                resolution=[1280, 720],
                samples_per_pixel=CAMERA_SPP,
                post_processing=PostProcessingOptions(
                    apply_srf=False, generate_rgb_image=True
                ),
            ),
            top_down,
        ],
        backend_hints={"eradiate": {"mode": "mono"}},
    )


def par_simulation() -> SimulationConfig:
    """Irradiancemeters on the tower arm: facing up reads the incoming flux, facing
    down the flux reflected by the stand below."""
    if PAR_FULL_BAND:
        srf, mode = "par", "ckd"
    else:
        srf = SpectralResponse(type="delta", wavelengths=[PAR_MONO_WAVELENGTH_NM])
        mode = "mono"

    def collector(sensor_id: str, offset: list, zenith: float) -> GroundSensor:
        return GroundSensor(
            id=sensor_id,
            instrument=GroundInstrumentType.IRRADIANCEMETER,
            viewing=AngularFromOriginViewing(
                origin=offset, zenith=zenith, relative_to_asset=TOWER_ASSET
            ),
            srf=srf,
        )

    return SimulationConfig(
        name="san_rossore_icos_par",
        illumination=sun(OBS_DATE),
        sensors=[
            collector("par_in", PAR_IN_OFFSET, zenith=0.0),
            collector("par_out", PAR_OUT_OFFSET, zenith=180.0),
        ],
        backend_hints={"eradiate": {"mode": mode}},
    )


def acquisitions(path: Path, lines: list[int] | None):
    """(name, sun, view) per line of a geometry file, the azimuths converted from
    clockwise from north to Eradiate's counter-clockwise from east."""
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip() or (lines is not None and number not in lines):
            continue
        sza, saa, vza, vaa, date = line.split()
        # Morning overpass time, the Sentinel-2 product needs the sun above the horizon
        date = datetime.strptime(date, "D%Y%m%d").replace(hour=10, tzinfo=timezone.utc)
        illumination = DirectionalIllumination(
            zenith=float(sza),
            azimuth=(90.0 - float(saa)) % 360.0,
            irradiance_datetime=date,  # scales the irradiance by the Earth-Sun distance
        )
        view = AngularViewing(zenith=float(vza), azimuth=(90.0 - float(vaa)) % 360.0)
        yield f"L{number:02d}_{date:%Y%m%d}", illumination, view


def sentinel2_simulation(
    name: str, illumination: DirectionalIllumination, view: AngularViewing
) -> SimulationConfig:
    """A Sentinel-2A MSI acquisition centred on the tower, for one geometry line."""
    return SimulationConfig(
        name=f"san_rossore_icos_sentinel2_{name}",
        illumination=illumination,
        sensors=[
            SatelliteSensor(
                instrument="sentinel_2a-msi",
                bands=S2_BANDS,
                viewing=view,
                target_center_lat=TOWER_LAT,
                target_center_lon=TOWER_LON,
                target_size_km=S2_TARGET_KM,
                samples_per_pixel=S2_SPP,
                output_format="eopf",
            )
        ],
        backend_hints={"eradiate": {"mode": "ckd"}},
    )


def sentinel3_simulation(
    name: str, illumination: DirectionalIllumination, view: AngularViewing
) -> SimulationConfig:
    """A Sentinel-3A OLCI acquisition centred on the tower, for one geometry line. The
    pixel grid lies at z = 0, standing in for the ellipsoid like OLCI L1B."""
    return SimulationConfig(
        name=f"san_rossore_icos_sentinel3_{name}",
        illumination=illumination,
        sensors=[
            SatelliteSensor(
                instrument="sentinel_3a-olci",
                bands=S3_BANDS,
                viewing=view,
                target_center_lat=TOWER_LAT,
                target_center_lon=TOWER_LON,
                target_size_km=S3_TARGET_KM,
                samples_per_pixel=S3_SPP,
            )
        ],
        backend_hints={"eradiate": {"mode": "ckd"}},
    )


def _simulate(sim_config, scene_description, scene_dir, output_dir) -> None:
    EradiateBackend(sim_config).run_simulation(
        scene_description, scene_dir=scene_dir, output_dir=output_dir
    )


def run(name: str, sim_config, scene_description, scene_dir) -> None:
    """Run one simulation in a fresh process, which returns all its memory on exit.

    Mitsuba frees a loaded scene only when its process exits. The process is started
    with "spawn", a clean interpreter, as this one already runs threads.
    """
    print()
    print("=" * 60)
    print(f"Simulation: {name}")
    print("=" * 60)
    output_dir = UPath(OUTPUT_DIR) / "sim_output" / name
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        pool.submit(
            _simulate, sim_config, scene_description, scene_dir, output_dir
        ).result()
    print(f"Output: {output_dir}")


def simulations():
    """(name, config) of every simulation switched on."""
    if RUN_DHP:
        yield "dhp", dhp_simulation()
    if RUN_VIEWS:
        yield "views", views_simulation()
    if RUN_PAR:
        name = "par" if PAR_FULL_BAND else f"irradiance_{PAR_MONO_WAVELENGTH_NM:g}nm"
        yield name, par_simulation()
    if RUN_SENTINEL2:
        for name, illumination, view in acquisitions(S2_GEOMETRIES, S2_LINES):
            yield f"sentinel2_{name}", sentinel2_simulation(name, illumination, view)
    if RUN_SENTINEL3:
        for name, illumination, view in acquisitions(S3_GEOMETRIES, S3_LINES):
            yield f"sentinel3_{name}", sentinel3_simulation(name, illumination, view)


def main() -> None:
    # Built before anything runs, so a bad setting fails at once.
    configs = list(simulations())

    print("=" * 60)
    print("Scene generation")
    print("=" * 60)
    scene_description, scene_dir = generate_scene()

    if not ERADIATE_AVAILABLE:
        print("\nEradiate not available — skipping simulation.")
        return

    for name, config in configs:
        run(name, config, scene_description, scene_dir)


if __name__ == "__main__":
    main()
