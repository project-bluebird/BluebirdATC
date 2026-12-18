from __future__ import annotations

import pytest
from bluebird_dt.core.pos2d import Pos2D

from bluebird_gymnasium.utils.geo_utils import (
    angle_diff,
    left_right_check,
    line_colinear,
    line_overlap,
    line_parallel,
)
from bluebird_gymnasium.utils.types import TurnDirection


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (0, 350, 10),
        (350, 0, 10),
        (355, 5, 10),
        (358, 2.5, 4.5),
        (359.8, 0.1, 0.3),
        (0, 360, 0),
        (10, 190, 180),
        (100, 110, 10),
        (90, 90, 0),
    ],
)
def test_angle_diff(a: float, b: float, expected: float):
    """`angle_diff` is the smaller angle between two bearings,
    including across north."""

    assert angle_diff(a, b) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("reference", "target", "expected"),
    [
        (355, 5, TurnDirection.RIGHT),
        (5, 355, TurnDirection.LEFT),
        (100, 110, TurnDirection.RIGHT),
        (110, 100, TurnDirection.LEFT),
        (90, 90, TurnDirection.NO_TURN),
        (90, 270, TurnDirection.RIGHT),  # 180 degree tie: right, as the simulator
        (270, 90, TurnDirection.RIGHT),
        (0, 360, TurnDirection.NO_TURN),  # angles outside [0, 360) are normalised
        (350, -5, TurnDirection.RIGHT),
        (370, 0, TurnDirection.LEFT),
    ],
)
def test_left_right_check(reference: float, target: float, expected: TurnDirection):
    """`left_right_check` gives the direction of the shorter
    turn, including across north."""

    assert left_right_check(reference, target) == expected


class _StubPoint:
    """A point whose bearings to other points come from a fixed table."""

    def __init__(self, name: str, bearings: dict[tuple[str, str], float]):
        self.name = name
        self._bearings = bearings

    def bearing_to(self, other: _StubPoint) -> float:
        return self._bearings[(self.name, other.name)]

    def distance(self, other: _StubPoint) -> float:
        return 0.0 if self.name == other.name else 1.0


def _points(bearings: dict[tuple[str, str], float]) -> dict[str, _StubPoint]:
    return {name: _StubPoint(name, bearings) for name in "ABCD"}


# Points A, C, B, D in that order along one north-running line, with bearings
# just either side of north (all within the default epsilon of 0.01 degrees).
NORTH_LINE_BEARINGS = {
    ("A", "B"): 359.995,
    ("C", "D"): 0.003,
    ("D", "C"): 180.003,
    ("A", "C"): 0.004,
    ("A", "D"): 0.002,
    ("B", "C"): 180.001,
    ("B", "D"): 359.998,
}


@pytest.mark.parametrize("line_2", ["CD", "DC"])
def test_line_colinear_across_north(line_2: str):
    """Lines either side of north are colinear, pointing either way."""

    p = _points(NORTH_LINE_BEARINGS)

    assert line_colinear((p["A"], p["B"]), (p[line_2[0]], p[line_2[1]]))


def test_line_overlap_across_north():
    """Overlapping lines either side of north (C lies between A and B) overlap."""

    p = _points(NORTH_LINE_BEARINGS)

    assert line_overlap((p["A"], p["B"]), (p["C"], p["D"]))


# three evenly spaced points along a great circle, heading north (a meridian)
# or east (the equator).
GREAT_CIRCLE_POINTS = {
    "north": (Pos2D(51.0, -1.0), Pos2D(51.1, -1.0), Pos2D(51.2, -1.0)),
    "east": (Pos2D(0.0, -1.0), Pos2D(0.0, -0.9), Pos2D(0.0, -0.8)),
}


@pytest.mark.parametrize("heading", ["north", "east"])
def test_lines_sharing_points(heading: str):
    """Lines that share end points are compared the same way whatever their heading."""

    a, b, c = GREAT_CIRCLE_POINTS[heading]

    # identical lines
    assert line_colinear((a, b), (a, b))
    assert line_overlap((a, b), (a, b))
    assert not line_parallel((a, b), (a, b))

    # same start, one line longer
    assert line_overlap((a, c), (a, b))

    # end of one line is the start of the other: a shared point is not an overlap
    assert line_colinear((a, b), (b, c))
    assert not line_overlap((a, b), (b, c))

    # a line of zero length has no direction
    assert not line_colinear((a, a), (a, b))
    assert not line_overlap((a, a), (a, b))
    assert not line_parallel((a, a), (a, b))
