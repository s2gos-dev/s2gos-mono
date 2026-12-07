import math

import numpy as np
import pytest
import xarray as xr
from pyproj import Transformer
from s2gos_utils.coordinates import CoordinateSystem
from s2gos_utils.scene import SceneDescription

from s2gos_simulator.backends.eradiate.backend import EradiateBackend
from s2gos_simulator.backends.eradiate.eradiate_translator import (
    EradiateTranslator,
)
from s2gos_simulator.backends.eradiate.geometry_utils import (
    GeometryUtils,
    sanitize_sensor_id,
)
from s2gos_simulator.config import (
    BHRConfig,
    BRFConfig,
    DirectionalIllumination,
    FisheyeLens,
    GroundInstrumentType,
    GroundSensor,
    HCRFConfig,
    HDRFConfig,
    HemisphericalMeasurementLocation,
    PixelBHRConfig,
    PixelHDRFConfig,
    ProjectedGrid,
    SatelliteSensor,
    SimulationConfig,
    SpectralResponse,
)
from s2gos_simulator.config.sensors import IRRADIANCEMETER_STANDOFF_M
from s2gos_simulator.config.viewing import (
    AngularFromOriginViewing,
    AngularViewing,
    DistantViewing,
    LookAtViewing,
    RectangleTarget,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_sentinel_sensor(**kwargs):
    defaults = dict(
        id="test_sat",
        instrument="sentinel_2a-msi",
        bands=["2"],
        viewing=AngularViewing(zenith=0.0, azimuth=0.0),
        film_resolution=(10, 10),
        target_center_lat=-42.0,
        target_center_lon=-64.5,
        target_size_km=1.0,
    )
    defaults.update(kwargs)
    return SatelliteSensor(**defaults)


def _make_translator_for_sensor(sensor, illumination=None):
    illum = illumination or DirectionalIllumination(zenith=30.0, azimuth=135.0)
    config = SimulationConfig(
        name="test", illumination=illum, sensors=[sensor], measurements=[]
    )
    return EradiateTranslator(config, GeometryUtils())


TERRAIN_HEIGHT = 400.0


def _write_dem(scene, scene_dir, axis, elevation):
    scene.name, scene.resolution_m = "test", 10.0
    xr.Dataset(
        {"elevation": (("y", "x"), elevation)}, coords={"y": axis, "x": axis}
    ).to_zarr(str(scene_dir / "data" / "dem_test_10.0m.zarr"))
    return scene_dir


@pytest.fixture
def dem_scene_dir(minimal_scene, scene_dir):
    """Scene directory with a flat DEM at TERRAIN_HEIGHT."""
    axis = np.linspace(-20000.0, 20000.0, 5)
    return _write_dem(minimal_scene, scene_dir, axis, np.full((5, 5), TERRAIN_HEIGHT))


class TestSatelliteSensorTranslation:
    def test_translate_satellite_sensor_structure(
        self, translator, minimal_scene, dem_scene_dir
    ):
        sensor = _make_sentinel_sensor(
            id="sentinel.2a.test",  # specific ID to test sanitization
            viewing=AngularViewing(zenith=15.0, azimuth=90.0),
            film_resolution=(128, 64),
        )

        result = translator.translate_satellite_sensor(
            sensor, "2", minimal_scene, dem_scene_dir
        )

        assert result["type"] == "mpdistant"
        assert result["id"] == "sentinel_2a_test_2"

        assert result["construct"] == "from_angles"
        assert result["angles"] == [15.0, 90.0]

        assert result["film_resolution"] == (128, 64)

        target = result["target"]
        assert target["type"] == "rectangle"
        assert target["up"] == [0.0, 1.0, 0.0]
        assert target["xyz"] == [0.0, 0.0, 0.0]

    def test_grid_georeferences_the_footprint_without_eopf(
        self, translator, minimal_scene, dem_scene_dir
    ):
        """The tile grid turns the footprint to UTM north whatever the output format,
        and a sensor that is not orthorectified stays at z = 0."""
        grid = ProjectedGrid(crs="EPSG:32720", origin=(399960.0, 5400040.0))
        sensor = _make_sentinel_sensor(film_resolution=None, grid=grid)

        target = translator.translate_satellite_sensor(
            sensor, "2", minimal_scene, dem_scene_dir
        )["target"]

        angle = math.radians(1.0)
        assert target["up"] == pytest.approx(
            [math.sin(angle), math.cos(angle), 0.0], abs=1e-3
        )
        assert target["xyz"][2] == 0.0

    def test_rotated_orthorectified_footprint(
        self, translator, minimal_scene, dem_scene_dir
    ):
        """A swath grid rotated -30 deg (clockwise) has columns heading 120 deg and lies
        on the terrain."""
        import mitsuba as mi
        from eradiate.scenes.measure import Target

        sensor = _make_sentinel_sensor(
            target_size_km=(2.0, 1.0),
            film_resolution=(20, 10),
            grid_rotation=-30.0,
            orthorectified=True,
        )

        target = Target.convert(
            translator.translate_satellite_sensor(
                sensor, "2", minimal_scene, dem_scene_dir
            )["target"]
        )

        center = np.array(target.to_world @ mi.ScalarPoint3f(0.0, 0.0, 0.0))
        column_edge = np.array(target.to_world @ mi.ScalarPoint3f(1.0, 0.0, 0.0))
        column_edge -= center
        assert center[2] == pytest.approx(TERRAIN_HEIGHT)
        heading = math.degrees(math.atan2(column_edge[0], column_edge[1]))
        assert heading == pytest.approx(120.0)
        assert math.hypot(*column_edge[:2]) == pytest.approx(1000.0)

    def test_eopf_needs_sentinel2_msi(self):
        with pytest.raises(ValueError, match="Sentinel-2 MSI"):
            _make_sentinel_sensor(
                instrument="chime-hsi", bands=None, output_format="eopf"
            )

    def test_sentinel2_footprint_follows_utm_north(
        self, translator, minimal_scene, dem_scene_dir
    ):
        """At 42° S, 1.5° west of UTM zone 20's central meridian, grid north is 1° west of north."""
        sensor = _make_sentinel_sensor(output_format="eopf")
        target = translator.translate_satellite_sensor(
            sensor, "2", minimal_scene, dem_scene_dir
        )["target"]

        angle = math.radians(1.0)
        assert target["xyz"][2] == pytest.approx(TERRAIN_HEIGHT)
        assert target["up"] == pytest.approx(
            [math.sin(angle), math.cos(angle), 0.0], abs=1e-3
        )

    def test_satellite_footprint_at_mean_terrain_height(
        self, translator, minimal_scene, scene_dir
    ):
        """A 1 km footprint over a valley 600 m deep at its center averages 450 m.

        The footprint is turned 1° to UTM north and snapped to the 100 m pixels, which
        moves the mean by a few meters.
        """
        valley = np.full((5, 5), 600.0)
        valley[2, 2] = 0.0
        axis = np.array([-1000.0, -500.0, 0.0, 500.0, 1000.0])
        _write_dem(minimal_scene, scene_dir, axis, valley)

        target = translator.translate_satellite_sensor(
            _make_sentinel_sensor(output_format="eopf"), "2", minimal_scene, scene_dir
        )["target"]

        assert target["xyz"][2] == pytest.approx(450.0, abs=10.0)

    def test_satellite_sensor_on_grid_targets_tile_footprint(
        self, translator, minimal_scene, dem_scene_dir
    ):
        import mitsuba as mi
        from eradiate.scenes.measure import Target

        sensor = _make_sentinel_sensor(
            bands=["4"],
            film_resolution=None,
            target_size_km=10.0,
            grid=ProjectedGrid(crs="EPSG:32720", origin=(399960.0, 5400040.0)),
            output_format="eopf",
        )
        loc = minimal_scene.location
        coords = CoordinateSystem(loc["center_lat"], loc["center_lon"])
        tile = sensor.grid_bounds()
        to_lonlat = Transformer.from_crs("EPSG:32720", "EPSG:4326", always_xy=True)

        target = Target.convert(
            translator.translate_satellite_sensor(
                sensor, "4", minimal_scene, dem_scene_dir
            )["target"]
        )

        for local, corner in [
            ((-1, 1), (tile["xmin"], tile["ymax"])),
            ((1, 1), (tile["xmax"], tile["ymax"])),
            ((1, -1), (tile["xmax"], tile["ymin"])),
        ]:
            lon, lat = to_lonlat.transform(*corner)
            world = target.to_world @ mi.ScalarPoint3f(*local, 0.0)
            assert [world[0], world[1]] == pytest.approx(
                coords.latlon_to_scene(lat, lon), abs=0.5
            )

    def test_sensor_for_reference_only(
        self, directional_illumination, minimal_scene, scene_dir
    ):
        sensor = _make_sentinel_sensor(for_reference_only=True)

        config = SimulationConfig(
            name="test",
            illumination=directional_illumination,
            sensors=[sensor],
            measurements=[],
        )

        t = EradiateTranslator(config, GeometryUtils())
        measures = t.translate_sensors(minimal_scene, scene_dir)

        assert measures == []

    def test_sensor_selection(
        self, directional_illumination, minimal_scene, dem_scene_dir
    ):
        include_sensor = _make_sentinel_sensor(id="include")
        exclude_sensor = _make_sentinel_sensor(id="exclude")

        config = SimulationConfig(
            name="test",
            illumination=directional_illumination,
            sensors=[include_sensor, exclude_sensor],
            measurements=[],
        )

        t = EradiateTranslator(config, GeometryUtils())
        measures = t.translate_sensors(
            minimal_scene, dem_scene_dir, sensor_ids="include"
        )

        assert len(measures) == 1
        assert measures[0]["id"] == "include_2"

    def test_multiband_sensor_gives_one_measure_per_band(
        self, directional_illumination, minimal_scene, dem_scene_dir
    ):
        sensor = _make_sentinel_sensor(
            bands=["2", "8a", "1"],
            film_resolution=None,
            target_size_km=1.2,
            band_viewing={"8a": AngularViewing(zenith=5.0, azimuth=170.0)},
        )
        config = SimulationConfig(
            name="test",
            illumination=directional_illumination,
            sensors=[sensor],
            measurements=[],
        )

        measures = EradiateTranslator(config, GeometryUtils()).translate_sensors(
            minimal_scene, dem_scene_dir
        )

        assert [m["id"] for m in measures] == [
            "test_sat_2",
            "test_sat_8a",
            "test_sat_1",
        ]
        assert [m["film_resolution"] for m in measures] == [
            (120, 120),
            (60, 60),
            (20, 20),
        ]
        assert [m["angles"] for m in measures] == [[0.0, 0.0], [5.0, 170.0], [0.0, 0.0]]
        assert measures[1]["srf"] == "sentinel_2a-msi-8a"

    def test_translate_satellite_sensor_scene_missing_location_raises(
        self, translator, minimal_scene
    ):
        sensor = _make_sentinel_sensor()

        minimal_scene.location = {"center_lon": -64.5}
        with pytest.raises(ValueError, match="center_lat"):
            translator.translate_satellite_sensor(sensor, "2", minimal_scene, None)

        minimal_scene.location = {"center_lat": -42.0}
        with pytest.raises(ValueError, match="center_lon"):
            translator.translate_satellite_sensor(sensor, "2", minimal_scene, None)

    def test_satellite_sensor_pixel_size_calculation(self):
        s1 = _make_sentinel_sensor(film_resolution=(100, 100), target_size_km=1.0)
        px1, py1 = s1.pixel_size_m("2")
        assert px1 == pytest.approx(10.0)
        assert py1 == pytest.approx(10.0)

        s2 = _make_sentinel_sensor(
            film_resolution=(200, 100), target_size_km=(2.0, 1.0)
        )
        px2, py2 = s2.pixel_size_m("2")
        assert px2 == pytest.approx(10.0)
        assert py2 == pytest.approx(10.0)


class TestDistantViewingToMdistant:
    def _translate(self, translator, minimal_scene, scene_dir, viewing, sensor_id="ds"):
        return translator.translate_distant_viewing_to_mdistant(
            viewing=viewing,
            sensor_id=sensor_id,
            srf=None,
            spp=64,
            scene_description=minimal_scene,
            scene_dir=scene_dir,
        )

    def test_mdistant_nadir_defaults(self, translator, minimal_scene, scene_dir):
        viewing = DistantViewing(
            direction=[0, 0, 1],
            target=None,
            terrain_relative_height=False,
            ray_offset=None,
        )

        result = self._translate(translator, minimal_scene, scene_dir, viewing)

        assert result["construct"] == "from_angles"
        assert result["angles"] == pytest.approx([0.0, 0.0], abs=1e-10)
        assert result["target"] == pytest.approx([0.0, 0.0, 0.0])
        assert "ray_offset" not in result

    def test_mdistant_off_nadir_with_options(
        self, translator, minimal_scene, scene_dir
    ):
        sin45 = math.sin(math.radians(45))
        cos45 = math.cos(math.radians(45))

        viewing = DistantViewing(
            direction=[sin45, 0.0, cos45], terrain_relative_height=False, ray_offset=0.5
        )

        result = self._translate(translator, minimal_scene, scene_dir, viewing)

        assert result["angles"] == pytest.approx([45.0, 0.0], abs=1e-4)
        assert result["ray_offset"] == pytest.approx(0.5)

    def test_mdistant_rectangle_target(self, translator, minimal_scene, scene_dir):
        target = RectangleTarget(xmin=-50, xmax=50, ymin=-30, ymax=30, z=1.0)
        viewing = DistantViewing(target=target, terrain_relative_height=False)

        result = self._translate(translator, minimal_scene, scene_dir, viewing)

        # Assert the whole target dictionary structure
        assert result["target"] == {
            "type": "rectangle",
            "xmin": -50,
            "xmax": 50,
            "ymin": -30,
            "ymax": 30,
            "z": 1.0,
        }

    def test_mdistant_point_target(self, translator, minimal_scene, scene_dir):
        viewing = DistantViewing(
            target=[10.0, 20.0, 0.5], terrain_relative_height=False
        )

        result = self._translate(translator, minimal_scene, scene_dir, viewing)

        assert result["target"] == pytest.approx([10.0, 20.0, 0.5])


class TestGroundSensorTranslation:
    def _translate_ground(self, translator, sensor, minimal_scene, scene_dir):
        return translator.translate_ground_sensor(sensor, minimal_scene, scene_dir, {})

    def test_ground_radiancemeter_lookat(self, translator, minimal_scene, scene_dir):
        sensor = GroundSensor(
            id="rad",
            instrument=GroundInstrumentType.RADIANCEMETER,
            viewing=LookAtViewing(
                origin=[1, 2, 3], target=[5, 5, 0], terrain_relative_height=False
            ),
        )
        result = self._translate_ground(translator, sensor, minimal_scene, scene_dir)

        assert result["id"] == "rad"
        assert result["type"] == "radiancemeter"
        assert result["origin"] == pytest.approx([1, 2, 3])
        assert result["target"] == pytest.approx([5, 5, 0])

    def test_ground_perspective_camera(self, translator, minimal_scene, scene_dir):
        sensor = GroundSensor(
            id="cam",
            instrument=GroundInstrumentType.PERSPECTIVE_CAMERA,
            viewing=LookAtViewing(
                origin=[0, 0, 10],
                target=[0, 0, 0],
                up=[0, 1, 0],
                terrain_relative_height=False,
            ),
            fov=70.0,
            resolution=[512, 512],
        )
        result = self._translate_ground(translator, sensor, minimal_scene, scene_dir)

        assert result["id"] == "cam"
        assert result["type"] == "perspective"
        assert result["origin"] == pytest.approx([0, 0, 10])
        assert result["target"] == pytest.approx([0, 0, 0])
        assert result["up"] == pytest.approx([0, 1, 0])
        assert result["fov"] == pytest.approx(70.0)
        assert result["film_resolution"] == [512, 512]

    def test_ground_fisheye_camera(self, translator, minimal_scene, scene_dir):
        viewing = LookAtViewing(
            origin=[0, 0, 2],
            target=[0, 0, 10],
            up=[0, 1, 0],
            terrain_relative_height=False,
        )
        default = GroundSensor(
            id="fish", instrument=GroundInstrumentType.FISHEYE_CAMERA, viewing=viewing
        )
        result = self._translate_ground(translator, default, minimal_scene, scene_dir)

        assert result["type"] == "fisheye"
        assert result["fov"] == pytest.approx(180.0)
        assert result["film_resolution"] == [1024, 1024]
        assert result["up"] == pytest.approx([0, 1, 0])
        assert "projection_model" not in result

        lens = FisheyeLens(
            projection_model="polynomial",
            lens_coefficients=[0.62, 0.0, -0.02],
            center_x=512.3,
            center_y=509.8,
            image_circle_radius=500.0,
            calibration_resolution=(1024, 1024),
        )
        calibrated = GroundSensor(
            id="fish",
            instrument=GroundInstrumentType.FISHEYE_CAMERA,
            viewing=viewing,
            lens=lens,
        )
        result = self._translate_ground(
            translator, calibrated, minimal_scene, scene_dir
        )

        assert result["projection_model"] == "polynomial"
        assert result["lens_coefficients"] == [0.62, 0.0, -0.02]
        assert result["center_x"] == 512.3
        assert result["center_y"] == 509.8
        assert result["image_circle_radius"] == 500.0
        assert tuple(result["calibration_resolution"]) == (1024, 1024)

    def test_ground_hypstar(self, translator, minimal_scene, scene_dir):
        sensor = GroundSensor(
            id="hyp",
            instrument=GroundInstrumentType.HYPSTAR,
            viewing=LookAtViewing(
                origin=[0, 0, 1],
                target=[0, 0, 0],
                up=[0, 1, 0],
                terrain_relative_height=False,
            ),
        )
        result = self._translate_ground(translator, sensor, minimal_scene, scene_dir)

        assert result["id"] == "hyp"
        assert result["type"] == "fisheye"
        assert result["projection_model"] == "equisolid"
        assert result["srf"] == {"type": "uniform", "wmin": 380.0, "wmax": 1680.0}
        assert result["origin"] == pytest.approx([0, 0, 1])
        assert result["target"] == pytest.approx([0, 0, 0])
        assert result["up"] == pytest.approx([0, 1, 0])
        assert result["fov"] == pytest.approx(5.0)
        assert result["film_resolution"] == [32, 32]


def _irradiancemeter(sensor_id, zenith, origin=(5.0, -3.0, 2.0)):
    return GroundSensor(
        id=sensor_id,
        instrument=GroundInstrumentType.IRRADIANCEMETER,
        viewing=AngularFromOriginViewing(
            origin=list(origin), zenith=zenith, terrain_relative_height=True
        ),
        srf="par",
    )


class TestIrradiancemeterTranslation:
    @pytest.fixture
    def scene(self, minimal_scene, dem_scene_dir):
        return SceneDescription(
            name=minimal_scene.name,
            location=minimal_scene.location,
            resolution_m=minimal_scene.resolution_m,
        )

    def _translator(self, directional_illumination, *sensors):
        config = SimulationConfig(
            name="test", illumination=directional_illumination, sensors=list(sensors)
        )
        return EradiateTranslator(config, GeometryUtils())

    def test_downward_irradiancemeter_looks_up_at_its_disk(
        self, directional_illumination, scene, dem_scene_dir
    ):
        sensor = _irradiancemeter("irr.out", zenith=180.0)
        t = self._translator(directional_illumination, sensor)

        measure = t.translate_ground_sensor(sensor, scene, dem_scene_dir, {})
        (disk,) = t.irradiancemeter_disks(scene, dem_scene_dir).objects

        z = TERRAIN_HEIGHT + 2.0
        assert measure["type"] == "radiancemeter"
        assert measure["origin"] == pytest.approx([5.0, -3.0, z - 0.1])
        assert measure["target"] == pytest.approx([5.0, -3.0, z - 0.01])
        assert measure["srf"]["type"] == "band"
        assert disk["center"] == pytest.approx(measure["target"])
        assert disk["normal"] == pytest.approx([0.0, 0.0, -1.0])
        assert disk["object_id"] == "irradiancemeter_disk_irr_out"

    def test_back_to_back_pair_gets_separate_disks(
        self, directional_illumination, scene, dem_scene_dir
    ):
        t = self._translator(
            directional_illumination,
            _irradiancemeter("irr_in", zenith=0.0),
            _irradiancemeter("irr_out", zenith=180.0),
        )

        up, down = t.irradiancemeter_disks(scene, dem_scene_dir).objects

        assert up["center"][2] - down["center"][2] == pytest.approx(0.02)
        assert up["normal"] == pytest.approx([0.0, 0.0, 1.0])

    def test_coincident_irradiancemeters_share_a_disk(
        self, directional_illumination, scene, dem_scene_dir
    ):
        t = self._translator(
            directional_illumination,
            _irradiancemeter("irr_in", zenith=0.0),
            _irradiancemeter("par_in", zenith=0.0),
        )

        assert len(t.irradiancemeter_disks(scene, dem_scene_dir).objects) == 1

    def test_nearby_irradiancemeters_are_rejected(
        self, directional_illumination, scene, dem_scene_dir
    ):
        t = self._translator(
            directional_illumination,
            _irradiancemeter("up", zenith=0.0),
            _irradiancemeter("tilted", zenith=45.0),
        )

        with pytest.raises(ValueError, match="light each other|apart"):
            t.irradiancemeter_disks(scene, dem_scene_dir)

    def test_pixel_hdrf_and_bhr_share_a_reference_disk(
        self, make_config, scene, dem_scene_dir
    ):
        backend = EradiateBackend(
            make_config(
                measurements=[
                    PixelHDRFConfig(
                        id="ph", satellite_sensor_id="test_sat", pixel_indices=[(4, 4)]
                    ),
                    PixelBHRConfig(
                        id="pb", satellite_sensor_id="test_sat", pixel_indices=[(4, 4)]
                    ),
                ]
            )
        )
        backend._expand_pixel_measurement_configs(scene, dem_scene_dir)
        backend._auto_generate_sensors_for_measurements(scene)

        disks = backend.eradiate_translator.irradiancemeter_disks(
            scene, dem_scene_dir
        ).objects

        assert len(disks) == 1

    def test_tilted_irradiancemeter_faces_its_azimuth(
        self, directional_illumination, scene, dem_scene_dir
    ):
        sensor = GroundSensor(
            id="north_wall",
            instrument=GroundInstrumentType.IRRADIANCEMETER,
            viewing=AngularFromOriginViewing(
                origin=[0.0, 0.0, 450.0], zenith=90.0, azimuth=90.0
            ),
            srf="par",
        )
        t = self._translator(directional_illumination, sensor)

        (disk,) = t.irradiancemeter_disks(scene, dem_scene_dir).objects

        assert disk["normal"] == pytest.approx([0.0, 1.0, 0.0], abs=1e-12)
        assert disk["center"] == pytest.approx([0.0, 0.01, 450.0])

    def test_irradiancemeter_rejects_camera_fields(self):
        with pytest.raises(ValueError, match="takes no"):
            GroundSensor(
                id="p",
                instrument=GroundInstrumentType.IRRADIANCEMETER,
                viewing=AngularFromOriginViewing(origin=[0.0, 0.0, 2.0]),
                srf="par",
                fov=10.0,
            )

    def test_irradiancemeter_must_clear_the_terrain(self):
        with pytest.raises(ValueError, match="above the terrain"):
            _irradiancemeter("p", zenith=180.0, origin=(0.0, 0.0, 0.05))


class TestSensorAutoGeneration:
    def _make_hdrf_config(self, srf=None):
        return HDRFConfig(
            id="my_hdrf",
            instrument="radiancemeter",
            viewing=LookAtViewing(
                origin=[0.0, 0.0, 1.0],
                target=[0.0, 0.0, 0.0],
                terrain_relative_height=False,
            ),
            location=HemisphericalMeasurementLocation(
                target_x=0.0, target_y=0.0, target_z=0.0, terrain_relative_height=False
            ),
            reference_height_offset_m=0.1,
            srf=srf,
        )

    def _make_brf_config(self, srf=None):
        return BRFConfig(
            id="my_brf",
            viewing=AngularFromOriginViewing(
                origin=[0.0, 0.0, 1.0], zenith=0.0, azimuth=0.0
            ),
            srf=srf,
        )

    def test_generate_radiance_sensor_for_hdrf(self, translator):
        srf = SpectralResponse(type="uniform", wmin=400.0, wmax=900.0)
        hdrf = self._make_hdrf_config(srf=srf)
        sensor = translator.generate_radiance_sensor_for_hdrf(hdrf)

        assert sensor.id == "hdrf_radiance_my_hdrf"
        assert sensor.instrument == GroundInstrumentType.RADIANCEMETER
        assert sensor.srf == srf

    def test_generate_reference_irradiancemeter(self, translator, minimal_scene):
        srf = SpectralResponse(type="uniform", wmin=400.0, wmax=900.0)
        location = HemisphericalMeasurementLocation(
            target_x=3.0,
            target_y=4.0,
            target_z=0.0,
            height_offset_m=1.5,
            samples_per_pixel=8,
        )

        sensor = translator.generate_reference_irradiancemeter(
            "ref", location, 0.2, srf, minimal_scene
        )

        assert sensor.instrument == GroundInstrumentType.IRRADIANCEMETER
        assert sensor.faces_up
        assert sensor.viewing.origin == pytest.approx([3.0, 4.0, 1.7])
        assert sensor.viewing.terrain_relative_height
        assert sensor.srf == srf
        assert sensor.samples_per_pixel == 32768

    @pytest.mark.parametrize(
        "measurement",
        [
            HDRFConfig(
                id="m",
                instrument="radiancemeter",
                viewing=LookAtViewing(origin=[0.0, 0.0, 1.0], target=[0.0, 0.0, 0.0]),
                location=HemisphericalMeasurementLocation(
                    target_x=0.0, target_y=0.0, target_z=0.0
                ),
                reference_height_offset_m=0.1,
            ),
            BHRConfig(
                id="m",
                target_x=0.0,
                target_y=0.0,
                target_z=0.0,
                reference_height_offset_m=0.0,
            ),
        ],
        ids=["hdrf_default_location", "bhr_on_the_ground"],
    )
    def test_auto_generated_reference_clears_the_terrain(
        self, make_config, minimal_scene, measurement
    ):
        backend = EradiateBackend(make_config(measurements=[measurement]))

        backend._auto_generate_sensors_for_measurements(minimal_scene)

        sensor = backend.simulation_config.get_sensor(measurement.irradiance_sensor_id)
        assert sensor.instrument == GroundInstrumentType.IRRADIANCEMETER
        assert sensor.faces_up
        assert sensor.viewing.origin[2] == pytest.approx(IRRADIANCEMETER_STANDOFF_M)

    def _make_hcrf_config(self, srf=None):
        return HCRFConfig(
            id="my_hcrf",
            viewing=LookAtViewing(
                origin=[0.0, 0.0, 1.0],
                target=[0.0, 0.0, 0.0],
                terrain_relative_height=False,
            ),
            fov=70.0,
            film_resolution=(512, 512),
            platform_type="ground",
            location=HemisphericalMeasurementLocation(
                target_x=0.0, target_y=0.0, target_z=0.0, terrain_relative_height=False
            ),
            reference_height_offset_m=0.1,
            srf=srf,
        )

    def test_generate_camera_sensor_for_hcrf(self, translator):
        hcrf_config = self._make_hcrf_config()
        sensor = translator.generate_camera_sensor_for_hcrf(hcrf_config)
        assert sensor.id == "hcrf_camera_my_hcrf"
        assert sensor.instrument == GroundInstrumentType.PERSPECTIVE_CAMERA

    def test_generate_radiance_sensor_for_brf(self, translator):
        brf = self._make_brf_config()
        sensor = translator.generate_radiance_sensor_for_brf(brf)
        assert sensor.id == "brf_radiance_my_brf"
        assert sensor.instrument == GroundInstrumentType.RADIANCEMETER


class TestGeometryUtils:
    def test_sanitize_sensor_id(self):
        assert sanitize_sensor_id("hypstar_wl500.3nm") == "hypstar_wl500_3nm"
        assert sanitize_sensor_id("a.b.c") == "a_b_c"
        assert sanitize_sensor_id("no_dots_here") == "no_dots_here"
        assert sanitize_sensor_id(None) is None
        assert sanitize_sensor_id("") == ""

    def test_calculate_target_from_up(self):
        geo = GeometryUtils()
        view = AngularFromOriginViewing(
            origin=[0.0, 0.0, 10.0], zenith=0.0, azimuth=0.0
        )
        target, direction = geo.calculate_target_from_angles(view)
        assert target == pytest.approx([0.0, 0.0, 1010.0], abs=1e-6)
        assert direction == pytest.approx([0.0, 0.0, 1.0], abs=1e-10)

    def test_calculate_target_from_down(self):
        geo = GeometryUtils()
        view = AngularFromOriginViewing(
            origin=[0.0, 0.0, 10.0], zenith=180.0, azimuth=0.0
        )
        target, direction = geo.calculate_target_from_angles(view)
        assert target == pytest.approx([0.0, 0.0, -990.0], abs=1e-6)
        assert direction == pytest.approx([0.0, 0.0, -1.0], abs=1e-10)

    def test_calculate_target_from_angles_oblique(self):
        geo = GeometryUtils()
        view = AngularFromOriginViewing(
            origin=[0.0, 0.0, 0.0], zenith=45.0, azimuth=0.0
        )
        target, direction = geo.calculate_target_from_angles(view)
        assert target[0] > 0 and target[2] > 0
        assert np.linalg.norm(direction) == pytest.approx(1.0, abs=1e-10)


class TestTerrainRelativeAdjustment:
    def test_ground_sensor_terrain_relative_height_adjusts_z(
        self, translator, minimal_scene, scene_dir, monkeypatch
    ):
        monkeypatch.setattr(
            translator.geometry_utils,
            "query_terrain_elevation",
            lambda *args, **kwargs: 5.0,
        )
        sensor = GroundSensor(
            id="rad",
            instrument=GroundInstrumentType.RADIANCEMETER,
            viewing=LookAtViewing(
                origin=[0.0, 0.0, 1.0],
                target=[0.0, 0.0, 0.0],
                terrain_relative_height=True,
            ),
        )
        result = translator.translate_ground_sensor(
            sensor, minimal_scene, scene_dir, {}
        )

        assert result["origin"][2] == pytest.approx(6.0)
        assert result["target"][2] == pytest.approx(5.0)

    def test_angular_from_origin_terrain_relative_keeps_direction(
        self, translator, minimal_scene, scene_dir, monkeypatch
    ):
        # The target must be built from the terrain-adjusted origin, otherwise the
        # terrain elevation leaks into the pointing direction.
        monkeypatch.setattr(
            translator.geometry_utils,
            "query_terrain_elevation",
            lambda *args, **kwargs: 500.0,
        )
        zenith, azimuth = 120.0, 337.0
        sensor = GroundSensor(
            id="hyp",
            instrument=GroundInstrumentType.HYPSTAR,
            viewing=AngularFromOriginViewing(
                origin=[0.0, 0.0, 10.0],
                zenith=zenith,
                azimuth=azimuth,
                terrain_relative_height=True,
            ),
        )
        result = translator.translate_ground_sensor(
            sensor, minimal_scene, scene_dir, {}
        )

        assert result["origin"] == pytest.approx([0.0, 0.0, 510.0])
        direction = np.array(result["target"]) - np.array(result["origin"])
        direction /= np.linalg.norm(direction)
        zen, az = np.deg2rad(zenith), np.deg2rad(azimuth)
        expected = [np.sin(zen) * np.cos(az), np.sin(zen) * np.sin(az), np.cos(zen)]
        assert direction == pytest.approx(expected, abs=1e-9)

    def test_mdistant_point_target_terrain_adjusted(
        self, translator, minimal_scene, scene_dir, monkeypatch
    ):
        monkeypatch.setattr(
            translator.geometry_utils,
            "query_terrain_elevation",
            lambda *args, **kwargs: 10.0,
        )
        viewing = DistantViewing(target=[0.0, 0.0, 0.5], terrain_relative_height=True)
        result = translator.translate_distant_viewing_to_mdistant(
            viewing=viewing,
            sensor_id="test",
            srf=None,
            spp=64,
            scene_description=minimal_scene,
            scene_dir=scene_dir,
        )

        assert result["target"][2] == pytest.approx(10.5)
