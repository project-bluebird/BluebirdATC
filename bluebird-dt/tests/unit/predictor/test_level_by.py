import pytest

from bluebird_dt.core import Environment, Pos2D
from bluebird_dt.predictor import level_by


def test_project_fix_onto_segment_inside():
    projected = level_by.project_fix_onto_segment(Pos2D(lat=0.0, lon=0.0), Pos2D(lat=1.0, lon=0.0), Pos2D(0.4, 0.3))
    assert projected is not None
    assert projected.lat == pytest.approx(0.4)
    assert projected.lon == pytest.approx(0.0)


def test_project_fix_onto_segment_outside_returns_none():
    assert level_by.project_fix_onto_segment(Pos2D(0.0, 0.0), Pos2D(1.0, 0.0), Pos2D(1.5, 0.3)) is None


@pytest.mark.parametrize(
    "pos1, pos2, expected",
    [
        (Pos2D(lat=-1.0, lon=0.0), Pos2D(lat=1.0, lon=0.0), True),  # crosses the line lat = 0
        (Pos2D(lat=0.5, lon=0.0), Pos2D(lat=1.0, lon=0.0), False),  # stays on one side
        (Pos2D(lat=1.0, lon=-1.0), Pos2D(lat=1.0, lon=1.0), False),  # parallel to the line
    ],
)
def test_line_intersection_exists(pos1: Pos2D, pos2: Pos2D, expected: bool):
    line_start, line_end = Pos2D(lat=0.0, lon=-1.0), Pos2D(lat=0.0, lon=1.0)
    assert level_by.line_intersection_exists(pos1, pos2, line_start, line_end) is expected


def test_levelby_location_for_fix_on_filed_route(generate_simple_environment: Environment):
    environment = generate_simple_environment
    aircraft = environment.aircraft["AIR0"]
    location = level_by.levelby_location(aircraft, "WATER", environment.airspace.fixes)
    assert location == pytest.approx((0.0, 0.0))


def test_displacement_from_location_sign(generate_simple_environment: Environment):
    environment = generate_simple_environment
    aircraft = environment.aircraft["AIR0"]  # at FIRE (lat -1), heading north along the route
    ahead = level_by.displacement_from_location(aircraft, (0.0, 0.0))
    assert ahead == pytest.approx(60.0, abs=1.0)  # ~1 deg of latitude
