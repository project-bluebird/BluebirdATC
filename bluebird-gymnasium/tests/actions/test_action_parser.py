from __future__ import annotations

import typing

import pytest
from bluebird_dt.core import Action

from bluebird_gymnasium.actions.action_parser import ActionParser
from bluebird_gymnasium.envs import SectorXEnv
from bluebird_gymnasium.utils.types import ForwardFixesInfo, PositionStatus

if typing.TYPE_CHECKING:
    from bluebird_gymnasium.envs import EnvConfig
    from bluebird_gymnasium.envs.base import BaseEnv


def _env_with_tracked_aircraft(config: EnvConfig) -> SectorXEnv:
    """Build and reset the environment, then step until an aircraft is tracked."""

    env = SectorXEnv(config=config)
    env.reset()
    for _ in range(100):
        if env.get_tracked_aircraft_data():
            break
        env.step(0)
    assert env.get_tracked_aircraft_data(), "no aircraft tracked after 100 steps"
    return env


def _set_selected_headings(monkeypatch: pytest.MonkeyPatch, gym_env: BaseEnv, previous: float, current: float) -> str:
    """Make the parser see the selected heading change from `previous` to `current`."""

    callsign = next(iter(gym_env.get_tracked_aircraft_data().keys()))

    tracked_data_p = gym_env.get_tracked_aircraft_data(callsign, copy_data=True)
    tracked_data_p.selected_heading = previous
    tracked_data = gym_env.get_tracked_aircraft_data(callsign, copy_data=True)
    tracked_data.selected_heading = current
    monkeypatch.setattr(gym_env, "get_tracked_aircraft_data_previous", lambda _callsign: tracked_data_p)
    monkeypatch.setattr(gym_env, "get_tracked_aircraft_data", lambda _callsign, **_kwargs: tracked_data)
    return callsign


@pytest.mark.parametrize(("previous", "current", "direction"), [(355, 5, "right"), (5, 355, "left")])
def test_change_heading_to_across_north(
    monkeypatch: pytest.MonkeyPatch, gym_env: BaseEnv, previous: float, current: float, direction: str
):
    """A selected heading change across north converts to the
    shorter relative turn, instead of raising `ValueError`."""

    action_parser = gym_env.get_action_parser()
    callsign = _set_selected_headings(monkeypatch, gym_env, previous, current)

    if direction == "right":
        expected_int = action_parser.get_heading_right_actions()[0]
    else:
        expected_int = action_parser.get_heading_left_actions()[0]
    expected = (expected_int, action_parser.action_formatter_map[expected_int])

    action_st = Action(callsign=callsign, kind="change_heading_to", value=current)
    assert action_parser.convert_simulator_action_to_gym_action(action_st, gym_env) == expected


@pytest.mark.parametrize("missing", ["tracked_data", "selected_heading"])
def test_change_heading_to_without_previous_data(monkeypatch: pytest.MonkeyPatch, gym_env: BaseEnv, missing: str):
    """A heading action can't be parsed without the previous selected heading, and says so."""

    action_parser = gym_env.get_action_parser()
    callsign = _set_selected_headings(monkeypatch, gym_env, 90, 100)

    if missing == "tracked_data":
        tracked_data_p = None
    else:
        tracked_data_p = gym_env.get_tracked_aircraft_data_previous(callsign)
        tracked_data_p.selected_heading = None
    monkeypatch.setattr(gym_env, "get_tracked_aircraft_data_previous", lambda _callsign: tracked_data_p)

    action_st = Action(callsign=callsign, kind="change_heading_to", value=100)
    with pytest.raises(ValueError, match="previous step"):
        action_parser.convert_simulator_action_to_gym_action(action_st, gym_env)


@pytest.fixture
def gym_env_right_180() -> SectorXEnv:
    """Environment with a right 180 degree turn configured, but no left 180."""

    config = SectorXEnv.get_default_env_config()
    config.scenario_config["args"]["num_aircraft"] = 1
    config.action_config = {"simple_heading_left": [10], "simple_heading_right": [10, 180]}
    env = SectorXEnv(config=config)
    env.reset()
    # step until an aircraft is in the sector
    for _ in range(100):
        env.step(0)
        if any(d.pos_status == PositionStatus.IN_SECTOR for d in env.get_tracked_aircraft_data().values()):
            break
    return env


@pytest.mark.parametrize("previous", [90, 270])
def test_change_heading_to_180_turn_is_right(
    monkeypatch: pytest.MonkeyPatch, gym_env_right_180: BaseEnv, previous: float
):
    """A 180 degree heading change converts to a right turn, as the simulator flies it."""

    gym_env = gym_env_right_180
    action_parser = gym_env.get_action_parser()
    current = (previous + 180) % 360
    callsign = _set_selected_headings(monkeypatch, gym_env, previous, current)

    right_180 = next(
        a for a in action_parser.get_heading_right_actions() if action_parser.action_formatter_map[a].endswith("__180")
    )

    action_st = Action(callsign=callsign, kind="change_heading_to", value=current)
    assert action_parser.convert_simulator_action_to_gym_action(action_st, gym_env) == (
        right_180,
        action_parser.action_formatter_map[right_180],
    )


@pytest.mark.parametrize("value", [True, False, [10]])
def test_unknown_action_rejected(value: bool | list[int]):
    """An unknown action name in the config is rejected, even if disabled."""

    action_config = {"simple_heading_left": [10], "simple_speed_unknown": value}

    with pytest.raises(ValueError, match="simple_speed_unknown"):
        ActionParser(action_config, ForwardFixesInfo(num_fixes=2))


def test_speed_choose_own_round_trip():
    """`simple_speed_choose_own` converts to `using_speed_limit` False and back."""

    config = SectorXEnv.get_default_env_config()
    config.scenario_config["args"]["num_aircraft"] = 1
    config.action_config = {"simple_speed_increase": [10], "simple_speed_choose_own": True}
    gym_env = _env_with_tracked_aircraft(config)
    action_parser = gym_env.get_action_parser()
    callsign = next(iter(gym_env.get_tracked_aircraft_data().keys()))

    choose_own = action_parser.get_speed_choose_actions()[0]
    action_st = action_parser.convert_gym_action_to_simulator_action(callsign, choose_own, gym_env)
    assert (action_st.kind, action_st.value) == ("using_speed_limit", False)
    assert action_parser.convert_simulator_action_to_gym_action(action_st, gym_env) == (
        choose_own,
        action_parser.action_formatter_map[choose_own],
    )

    # reinstating the speed limit has no gym action
    action_st = Action(callsign=callsign, kind="using_speed_limit", value=True)
    assert action_parser.convert_simulator_action_to_gym_action(action_st, gym_env) is None


@pytest.mark.parametrize(
    "action_name", ["simple_speed_increase", "simple_speed_decrease", "simple_speed_maintain_current"]
)
def test_speed_round_trip_fractional_cas(monkeypatch: pytest.MonkeyPatch, action_name: str):
    """Speed actions convert back to the same action when the selected CAS is not a whole number."""

    config = SectorXEnv.get_default_env_config()
    config.scenario_config["args"]["num_aircraft"] = 1
    config.action_config = {
        "simple_speed_increase": [10],
        "simple_speed_decrease": [10],
        "simple_speed_maintain_current": True,
    }
    gym_env = _env_with_tracked_aircraft(config)
    action_parser = gym_env.get_action_parser()
    callsign = next(iter(gym_env.get_tracked_aircraft_data().keys()))

    for module in ("bluebird_gymnasium.actions.simple.speed", "bluebird_gymnasium.actions.action_parser"):
        monkeypatch.setattr(f"{module}.get_aircraft_selected_cas", lambda _aircraft: 250.4)

    action_int = next(a for a, name in action_parser.action_formatter_map.items() if name.startswith(action_name))
    action_st = action_parser.convert_gym_action_to_simulator_action(callsign, action_int, gym_env)
    assert action_parser.convert_simulator_action_to_gym_action(action_st, gym_env) == (
        action_int,
        action_parser.action_formatter_map[action_int],
    )
