from __future__ import annotations

import typing
from types import SimpleNamespace

import pytest

from bluebird_gymnasium.rewards.lateral_centreline_distance import (
    lateral_centreline_distance_exp,
    lateral_centreline_distance_linear,
    lateral_centreline_distance_quad,
    lateral_centreline_distance_shaped,
)
from bluebird_gymnasium.utils.types import TurnDirection

if typing.TYPE_CHECKING:
    from bluebird_gymnasium.envs.base import BaseEnv


def test_lateral_centreline_distance_linear(gym_env: BaseEnv):
    """Test `lateral_centreline_distance_linear` reward function."""

    tracked_aircraft = gym_env.get_tracked_aircraft_data()
    callsign = next(iter(tracked_aircraft.keys()))

    action = 0
    assert lateral_centreline_distance_linear(gym_env, callsign, action) <= 0.0


def test_lateral_centreline_distance_quad(gym_env: BaseEnv):
    """Test `lateral_centreline_distance_quad` reward function."""

    tracked_aircraft = gym_env.get_tracked_aircraft_data()
    callsign = next(iter(tracked_aircraft.keys()))

    action = 0
    assert lateral_centreline_distance_quad(gym_env, callsign, action) <= 2.5


def test_lateral_centreline_distance_exp(gym_env: BaseEnv):
    """Test `lateral_centreline_distance_exp` reward function."""

    tracked_aircraft = gym_env.get_tracked_aircraft_data()
    callsign = next(iter(tracked_aircraft.keys()))

    action = 0
    assert 0.0 <= lateral_centreline_distance_exp(gym_env, callsign, action) <= 1.0


def test_lateral_centreline_distance_shaped(gym_env: BaseEnv):
    """Test `lateral_centreline_distance_shaped` reward function."""

    tracked_aircraft = gym_env.get_tracked_aircraft_data()
    callsign = next(iter(tracked_aircraft.keys()))

    action = 0
    assert lateral_centreline_distance_shaped(gym_env, callsign, action) == 1.0

    action = 1
    assert -1.0 <= lateral_centreline_distance_shaped(gym_env, callsign, action) <= 1.0


LEFT_ACTION, RIGHT_ACTION = 1, 2


@pytest.mark.parametrize(
    ("centre_turn_dir", "action", "expected"),
    [
        # 15 nmi east of a north-running leg: the centreline is to the left.
        (TurnDirection.LEFT, LEFT_ACTION, 1.0),
        (TurnDirection.LEFT, RIGHT_ACTION, -1.0),
        # 15 nmi west of a north-running leg: the centreline is to the right.
        (TurnDirection.RIGHT, RIGHT_ACTION, 1.0),
        (TurnDirection.RIGHT, LEFT_ACTION, -1.0),
    ],
)
def test_lateral_centreline_distance_shaped_off_centreline(
    centre_turn_dir: TurnDirection, action: int, expected: float
):
    """Away from the centreline, a turn back towards it is
    rewarded on either side of the leg, and a turn away is penalised."""

    callsign = "TEST1"
    tracked_data = SimpleNamespace(centreline_info_fr=(15.0, centre_turn_dir, None))
    action_parser = SimpleNamespace(
        get_heading_left_actions=lambda: [LEFT_ACTION],
        get_heading_right_actions=lambda: [RIGHT_ACTION],
    )
    gym_env = SimpleNamespace(
        get_simulator_env=lambda: SimpleNamespace(aircraft={callsign: SimpleNamespace(heading=0.0)}),
        get_tracked_aircraft_data=lambda _callsign: tracked_data,
        get_action_parser=lambda: action_parser,
    )

    assert lateral_centreline_distance_shaped(gym_env, callsign, action) == expected
