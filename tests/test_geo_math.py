import math

import pytest

from geo_rails import geo_math, streetview


def test_step_north_and_east_are_25m():
    lat, lon = geo_math.step_along_bearing(51.58, -0.07, 0, 25)
    assert lat > 51.58
    assert geo_math.distance_m(51.58, -0.07, lat, lon) == pytest.approx(25, abs=0.2)
    east, east_lon = geo_math.step_along_bearing(51.58, -0.07, 90, 25)
    assert east == pytest.approx(51.58, abs=1e-6)
    assert east_lon > -0.07
    assert geo_math.distance_m(51.58, -0.07, east, east_lon) == pytest.approx(
        25, abs=0.3
    )


def test_step_backwards_and_wraparound():
    lat, lon = geo_math.step_along_bearing(51.58, -0.07, 0, -25)
    assert lat < 51.58
    _, wrapped = geo_math.step_along_bearing(0.0, 179.999, 90, 25)
    assert -180 <= wrapped <= 180


def test_bearing_between_is_clockwise():
    assert geo_math.bearing_between(51.58, -0.07, 51.581, -0.07) == pytest.approx(0)
    assert geo_math.bearing_between(51.58, -0.07, 51.58, -0.069) == pytest.approx(
        90, abs=0.01
    )
    assert geo_math.bearing_between(51.58, -0.07, 51.579, -0.07) == pytest.approx(
        180, abs=0.01
    )


@pytest.mark.parametrize(
    "args",
    [
        (91, 0, 0, 25),
        (0, 181, 0, 25),
        (float("nan"), 0, 0, 25),
        (0, 0, float("inf"), 25),
        (0, 0, 0, 200_000),
    ],
)
def test_step_rejects_bad_input(args):
    with pytest.raises(ValueError):
        geo_math.step_along_bearing(*args)


def test_streetview_reexports_step_helper():
    assert streetview.step_along_bearing(51.58, -0.07, 180, 25)[0] < 51.58


def test_distance_is_symmetric():
    a = geo_math.distance_m(51.58, -0.07, 51.59, -0.06)
    b = geo_math.distance_m(51.59, -0.06, 51.58, -0.07)
    assert a == pytest.approx(b, abs=1e-6)
    assert math.isfinite(a)
