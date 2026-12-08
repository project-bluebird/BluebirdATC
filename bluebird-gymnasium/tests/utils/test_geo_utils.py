from __future__ import annotations

import pytest

from bluebird_gymnasium.utils.geo_utils import angle_diff, left_right_check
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
    ],
)
def test_left_right_check(reference: float, target: float, expected: TurnDirection):
    """`left_right_check` gives the direction of the shorter
    turn, including across north."""

    assert left_right_check(reference, target) == expected


@pytest.mark.parametrize(("previous", "current", "expected"), [(355, 5, 10), (5, 355, -10), (100, 110, 10)])
def test_signed_heading_change(previous: float, current: float, expected: float):
    """the signed heading change used by the action parser."""

    assert angle_diff(previous, current) * left_right_check(previous, current) == pytest.approx(expected)
