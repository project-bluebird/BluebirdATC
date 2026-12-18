"""Along-route distance to the sector exit window."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from bluebird_dt.core.pos2d import Pos2D

from bluebird_gymnasium.utils.geo_utils import distance_to_line_segment, opposite_sides_of_line
from bluebird_gymnasium.utils.simulator_utils import route_exit_leg, track_distance_to_exit_window

# a route S -> A -> B -> C running north along longitude 0.0 (0.1 deg = 6 nm).
PLACES = {
    "S": Pos2D(lat=-0.2, lon=0.0),
    "A": Pos2D(lat=0.0, lon=0.0),
    "B": Pos2D(lat=0.2, lon=0.0),
    "C": Pos2D(lat=0.4, lon=0.0),
}
ROUTE = ["S", "A", "B", "C"]
AIRSPACE = SimpleNamespace(fixes=SimpleNamespace(places=PLACES))
HALF_WIDTH = 10.0  # nm


def _window(centre: Pos2D) -> tuple[Pos2D, Pos2D]:
    """An exit window across the route (east-west), centred on `centre`."""
    return centre.forward(HALF_WIDTH, 270.0), centre.forward(HALF_WIDTH, 90.0)


def _east(pos: Pos2D, offset: float) -> Pos2D:
    return pos.forward(offset, 90.0) if offset else pos


def _distance(position: Pos2D, exit_pos: Pos2D, cached: bool = True) -> float:
    window = _window(exit_pos)
    exit_leg = route_exit_leg(exit_pos, window, ROUTE, AIRSPACE) if cached else None
    return track_distance_to_exit_window(position, ROUTE, AIRSPACE, window, exit_leg=exit_leg, exit_pos=exit_pos)


def test_distance_to_line_segment() -> None:
    window = _window(PLACES["B"])
    assert distance_to_line_segment(PLACES["A"], window) == pytest.approx(PLACES["A"].distance(PLACES["B"]), abs=0.01)
    # level with the window, beyond its east end
    beyond = PLACES["B"].forward(HALF_WIDTH + 5.0, 90.0)
    assert distance_to_line_segment(beyond, window) == pytest.approx(5.0, abs=0.01)


def test_opposite_sides_of_line() -> None:
    window = _window(PLACES["B"])
    assert opposite_sides_of_line(PLACES["C"], PLACES["A"], window)
    assert not opposite_sides_of_line(PLACES["S"], PLACES["A"], window)


def test_route_exit_leg_exit_at_and_between_fixes() -> None:
    at_fix = route_exit_leg(PLACES["B"], _window(PLACES["B"]), ROUTE, AIRSPACE)
    assert at_fix.inside_pos.distance(PLACES["B"]) == pytest.approx(1.0, abs=0.01)
    assert at_fix.inside_pos.lat < PLACES["B"].lat  # back along the leg, inside the window line
    assert at_fix.start_track_dist == pytest.approx(PLACES["S"].distance(PLACES["A"]), abs=0.01)
    assert at_fix.start_to_window == pytest.approx(PLACES["A"].distance(PLACES["B"]), abs=0.01)

    exit_pos = Pos2D(lat=0.3, lon=0.0)  # between B and C
    between = route_exit_leg(exit_pos, _window(exit_pos), ROUTE, AIRSPACE)
    assert between.start_track_dist == pytest.approx(PLACES["S"].distance(PLACES["B"]), abs=0.01)
    assert between.start_to_window == pytest.approx(PLACES["B"].distance(exit_pos), abs=0.01)


@pytest.mark.parametrize("offset", [0.0, 4.0, 8.0])
def test_crossing_leg_within_window_width_is_along_track(offset: float) -> None:
    """A ---- x ----> B (exit), x up to the window's half-width off the route."""
    along = Pos2D(lat=0.1, lon=0.0)
    assert _distance(_east(along, offset), PLACES["B"]) == pytest.approx(along.distance(PLACES["B"]), abs=0.05)


def test_crossing_leg_outside_window_width() -> None:
    """15 nm off the route: the distance to the window's nearest end."""
    along = Pos2D(lat=0.1, lon=0.0)
    expected = (along.distance(PLACES["B"]) ** 2 + (15.0 - HALF_WIDTH) ** 2) ** 0.5
    assert _distance(_east(along, 15.0), PLACES["B"]) == pytest.approx(expected, abs=0.05)


def test_earlier_leg_goes_along_the_centreline() -> None:
    """S -- x --> A ----> B (exit): x's centreline position -> A, then A -> window."""
    along = Pos2D(lat=-0.1, lon=0.0)
    expected = along.distance(PLACES["A"]) + PLACES["A"].distance(PLACES["B"])
    assert _distance(_east(along, 4.0), PLACES["B"]) == pytest.approx(expected, abs=0.05)


def test_past_the_window_is_zero() -> None:
    assert _distance(_east(Pos2D(lat=0.25, lon=0.0), 4.0), PLACES["B"]) == 0.0


def test_exit_between_fixes() -> None:
    """A ----> B -- x -- E ----> C: before B via B; after B straight to the window."""
    exit_pos = Pos2D(lat=0.3, lon=0.0)
    before_b = Pos2D(lat=0.1, lon=0.0)
    expected = before_b.distance(PLACES["B"]) + PLACES["B"].distance(exit_pos)
    assert _distance(before_b, exit_pos) == pytest.approx(expected, abs=0.05)

    after_b = Pos2D(lat=0.25, lon=0.0)
    assert _distance(_east(after_b, 4.0), exit_pos) == pytest.approx(after_b.distance(exit_pos), abs=0.05)


def test_routed_directly_past_the_crossing_leg() -> None:
    """Current route [C] from a direct-to position: the distance to the window."""
    start = Pos2D(lat=0.1, lon=0.0)
    window = _window(PLACES["B"])
    distance = track_distance_to_exit_window(
        start, ["C"], AIRSPACE, window, exit_pos=PLACES["B"], route_start_position=start
    )
    assert distance == pytest.approx(start.distance(PLACES["B"]), abs=0.05)


def test_cached_and_computed_exit_leg_agree() -> None:
    position = _east(Pos2D(lat=-0.1, lon=0.0), 4.0)
    assert _distance(position, PLACES["B"]) == pytest.approx(_distance(position, PLACES["B"], cached=False))


def test_exit_at_the_first_fix() -> None:
    """S (exit) ----> A: no leg before the window, but past it is still 0."""
    before = Pos2D(lat=-0.25, lon=0.0)
    assert _distance(before, PLACES["S"]) == pytest.approx(before.distance(PLACES["S"]), abs=0.05)
    assert _distance(Pos2D(lat=-0.1, lon=0.0), PLACES["S"]) == 0.0
