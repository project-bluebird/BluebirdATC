from __future__ import annotations

import typing

import pytest
from bluebird_dt.core import Action

if typing.TYPE_CHECKING:
    from bluebird_gymnasium.envs.base import BaseEnv


@pytest.mark.parametrize(("previous", "current", "direction"), [(355, 5, "right"), (5, 355, "left")])
def test_change_heading_to_across_north(
    monkeypatch: pytest.MonkeyPatch, gym_env: BaseEnv, previous: float, current: float, direction: str
):
    """A selected heading change across north converts to the
    shorter relative turn, instead of raising `ValueError`."""

    action_parser = gym_env.get_action_parser()
    callsign = next(iter(gym_env.get_tracked_aircraft_data().keys()))

    tracked_data_p = gym_env.get_tracked_aircraft_data(callsign, copy_data=True)
    tracked_data_p.selected_heading = previous
    tracked_data = gym_env.get_tracked_aircraft_data(callsign, copy_data=True)
    tracked_data.selected_heading = current
    monkeypatch.setattr(gym_env, "get_tracked_aircraft_data_previous", lambda _callsign: tracked_data_p)
    monkeypatch.setattr(gym_env, "get_tracked_aircraft_data", lambda _callsign, **_kwargs: tracked_data)

    if direction == "right":
        expected_int = action_parser.get_heading_right_actions()[0]
    else:
        expected_int = action_parser.get_heading_left_actions()[0]
    expected = (expected_int, action_parser.action_formatter_map[expected_int])

    action_st = Action(callsign=callsign, kind="change_heading_to", value=current)
    assert action_parser.convert_simulator_action_to_gym_action(action_st, gym_env) == expected
