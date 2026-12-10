from __future__ import annotations

import math
import typing
from types import SimpleNamespace

import pytest

from bluebird_gymnasium.rewards import route_parallel
from bluebird_gymnasium.rewards.route_parallel import (
    route_parallel_const,
    route_parallel_exp,
    route_parallel_linear,
    route_parallel_quad,
)

if typing.TYPE_CHECKING:
    from bluebird_gymnasium.envs.base import BaseEnv


def test_route_parallel_const(gym_env: BaseEnv):
    """Test `route_parallel_const` reward function."""

    tracked_aircraft = gym_env.get_tracked_aircraft_data()
    callsign = next(iter(tracked_aircraft.keys()))

    action = 0
    assert route_parallel_const(gym_env, callsign, action) <= 0.0

    action_parser = gym_env.get_action_parser()
    left_action = gym_env.get_action_parser().get_heading_left_actions()[0]
    # fly parallel to the current segment in the route.
    route_parallel_action = action_parser.get_heading_route_parallel_actions()[0]

    _ = gym_env.step(left_action)  # no longer parallel to the route
    assert route_parallel_const(gym_env, callsign, left_action) < 0.0

    # the aircraft is now parallel to the route even though
    # it is slightly off the route's centreline.
    _ = gym_env.step(route_parallel_action)
    assert route_parallel_const(gym_env, callsign, route_parallel_action) == 0.0


def test_route_parallel_linear(gym_env: BaseEnv):
    """Test `route_parallel_linear` reward function."""

    tracked_aircraft = gym_env.get_tracked_aircraft_data()
    callsign = next(iter(tracked_aircraft.keys()))

    action = 0
    assert route_parallel_linear(gym_env, callsign, action) <= 0.0

    action_parser = gym_env.get_action_parser()
    left_action = gym_env.get_action_parser().get_heading_left_actions()[0]
    # fly parallel to the current segment in the route.
    route_parallel_action = action_parser.get_heading_route_parallel_actions()[0]

    _ = gym_env.step(left_action)  # no longer parallel to the route
    assert route_parallel_linear(gym_env, callsign, left_action) < 0.0

    # the aircraft is now parallel to the route even though
    # it is slightly off the route's centreline.
    _ = gym_env.step(route_parallel_action)
    assert route_parallel_linear(gym_env, callsign, route_parallel_action) == 0.0


def test_route_parallel_quad(gym_env: BaseEnv):
    """Test `route_parallel_quad` reward function."""

    tracked_aircraft = gym_env.get_tracked_aircraft_data()
    callsign = next(iter(tracked_aircraft.keys()))

    action = 0
    assert route_parallel_quad(gym_env, callsign, action) <= 0.0

    action_parser = gym_env.get_action_parser()
    left_action = gym_env.get_action_parser().get_heading_left_actions()[0]
    # fly parallel to the current segment in the route.
    route_parallel_action = action_parser.get_heading_route_parallel_actions()[0]

    _ = gym_env.step(left_action)  # no longer parallel to the route
    assert route_parallel_quad(gym_env, callsign, left_action) < 0.0

    # the aircraft is now parallel to the route even though
    # it is slightly off the route's centreline.
    _ = gym_env.step(route_parallel_action)
    assert route_parallel_quad(gym_env, callsign, route_parallel_action) == 0.0


def test_route_parallel_exp(gym_env: BaseEnv):
    """Test `route_parallel_exp` reward function."""

    tracked_aircraft = gym_env.get_tracked_aircraft_data()
    callsign = next(iter(tracked_aircraft.keys()))

    action = 0
    assert route_parallel_exp(gym_env, callsign, action) >= 0.0

    action_parser = gym_env.get_action_parser()
    left_action = action_parser.get_heading_left_actions()[0]
    # fly parallel to the current segment in the route.
    route_parallel_action = action_parser.get_heading_route_parallel_actions()[0]

    _ = gym_env.step(left_action)  # no longer parallel to the route
    assert route_parallel_exp(gym_env, callsign, left_action) < 1.0

    # the aircraft is now parallel to the route even though
    # it is slightly off the route's centreline.
    _ = gym_env.step(route_parallel_action)
    assert route_parallel_exp(gym_env, callsign, route_parallel_action) == 1.0


@pytest.mark.parametrize("selected_heading", [350, 10])
@pytest.mark.parametrize(
    ("reward_fn", "expected"),
    [
        (route_parallel_const, -1.0),
        (route_parallel_linear, -9.5),
        (route_parallel_quad, -90.25),
        (route_parallel_exp, math.exp(-9.5)),
    ],
)
def test_route_parallel_across_north(
    monkeypatch: pytest.MonkeyPatch,
    reward_fn: typing.Callable[..., float],
    expected: float,
    selected_heading: float,
):
    """An off-route aircraft with a 0 degree leg is penalised the
    same for a selected heading of 350 and of 10 degrees."""

    callsign = "TEST1"
    aircraft = SimpleNamespace(
        on_route=False, heading=0, selected_instructions=SimpleNamespace(heading=selected_heading)
    )
    tracked_data = SimpleNamespace(previous_fix_fr=None, next_fix_fr=None, pos_at_last_route_direct=None)
    gym_env = SimpleNamespace(
        get_simulator_env=lambda: SimpleNamespace(aircraft={callsign: aircraft}, airspace=None),
        get_tracked_aircraft_data=lambda _callsign: tracked_data,
        get_forward_fixes_info=lambda: SimpleNamespace(use_filed_route=True),
    )
    previous_fix_pos = SimpleNamespace(bearing_to=lambda _other: 0.0)  # leg bearing
    monkeypatch.setattr(route_parallel, "prev_next_fixes_positions", lambda *_args: (previous_fix_pos, None))

    assert reward_fn(gym_env, callsign, 0) == pytest.approx(expected)
