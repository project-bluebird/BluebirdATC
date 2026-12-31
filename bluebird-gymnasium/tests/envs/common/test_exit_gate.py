"""Sector exit detection by crossing the exit window, and distances to the boundary exit point."""

import itertools

import numpy as np
import pytest
from bluebird_dt.core.pos2d import Pos2D

from bluebird_gymnasium.envs import ViewType
from bluebird_gymnasium.envs.base import BaseEnv
from bluebird_gymnasium.envs.sector_x import SectorXEnv
from bluebird_gymnasium.envs.sector_xplus import SectorXPlusEnv
from bluebird_gymnasium.rewards.climb_descent import _exit_window, _get_relevant_data
from bluebird_gymnasium.utils.geo_utils import crossed_exit_window
from bluebird_gymnasium.utils.simulator_utils import basic_distances
from bluebird_gymnasium.utils.types import PositionStatus

NOOP = 0  # centralised view: no action on any aircraft


def _get_env_instance(env_cls: type[BaseEnv], num_aircraft: int) -> BaseEnv:
    config = env_cls.get_default_env_config(ViewType.CENTRALIZED)
    config.scenario_config["args"]["num_aircraft"] = num_aircraft
    return env_cls(config=config)


def _final_statuses(env: BaseEnv) -> dict[str, PositionStatus]:
    data = {**env.ac_archived, **env.ac_tracker}
    return {callsign: PositionStatus(tracker.pos_status) for callsign, tracker in data.items()}


def _step_until_in_sector(env: BaseEnv, callsign: str, max_steps: int = 100) -> None:
    for _ in range(max_steps):
        tracker = env.get_tracked_aircraft_data(callsign)
        if tracker is not None and tracker.pos_status == PositionStatus.IN_SECTOR:
            return
        env.step(NOOP)
    pytest.fail(f"{callsign} did not enter the sector within {max_steps} steps.")


def _put_aircraft_on_heading(env: BaseEnv, callsign: str, position: Pos2D, heading: float) -> None:
    """Move an aircraft and set it flying a fixed heading (route following off)."""
    aircraft = env.simulator_env.aircraft[callsign]
    aircraft.lat, aircraft.lon = position.lat, position.lon
    aircraft.heading = heading
    aircraft.on_route = False


def _run_until_archived(env: BaseEnv, callsign: str, max_steps: int = 300) -> PositionStatus:
    for _ in range(max_steps):
        if callsign in env.ac_archived:
            return PositionStatus(env.ac_archived[callsign].pos_status)
        env.step(NOOP)
    pytest.fail(f"{callsign} was not archived within {max_steps} steps.")


GATE = (Pos2D(lat=0.0, lon=0.0), Pos2D(lat=0.2, lon=0.0))  # north-south along longitude 0


@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        (Pos2D(lat=0.1, lon=-0.01), Pos2D(lat=0.1, lon=0.01), True),  # through the gate
        (Pos2D(lat=0.3, lon=-0.01), Pos2D(lat=0.3, lon=0.01), False),  # beyond the gate's end
        (Pos2D(lat=0.1, lon=-0.02), Pos2D(lat=0.1, lon=-0.01), False),  # not reaching it
        (None, Pos2D(lat=0.1, lon=0.01), False),  # no previous position
    ],
)
def test_crossed_exit_window(previous: Pos2D | None, current: Pos2D, expected: bool) -> None:
    assert crossed_exit_window(previous, current, GATE) is expected


# a route A -> B -> C running north along longitude 0.0. the end position (E,
# e.g., a sector exit point) is on the leg B -> C, so its end fix is B.
PLACES = {"A": Pos2D(lat=0.0, lon=0.0), "B": Pos2D(lat=0.2, lon=0.0), "C": Pos2D(lat=0.4, lon=0.0)}
ROUTE = ["A", "B", "C"]


def test_track_distance_measured_to_boundary_fix() -> None:
    """At reset, the along-route distance to exit ends at the boundary fix, not the last fix."""
    env = _get_env_instance(SectorXPlusEnv, num_aircraft=5)
    env.reset(seed=0)
    places = env.simulator_env.airspace.fixes.places
    for callsign, tracker in env.ac_tracker.items():
        aircraft = env.simulator_env.aircraft[callsign]
        route = aircraft.flight_plan.route.filed
        next_idx = route.index(tracker.next_fix_fr)
        expected = aircraft.pos2d().distance(places[route[next_idx]])
        expected += sum(places[a].distance(places[b]) for a, b in itertools.pairwise(route[next_idx:-1]))
        assert tracker.track_dist_to_exit_fr == pytest.approx(expected, abs=0.1)


@pytest.mark.parametrize("env_cls", [SectorXEnv, SectorXPlusEnv])
def test_route_following_aircraft_exit_correctly(env_cls: type[BaseEnv]) -> None:
    """With route following on and no instructions, every aircraft exits through its gate."""
    env = _get_env_instance(env_cls, num_aircraft=5)
    env.reset(seed=0)
    done = truncated = False
    while not (done or truncated):
        _, _, done, truncated, _ = env.step(NOOP)
    statuses = _final_statuses(env)
    assert len(statuses) > 0
    assert all(status == PositionStatus.EXIT_REACHED for status in statuses.values()), statuses


def test_off_route_aircraft_through_gate_exits_correctly() -> None:
    """An aircraft on a heading, well off its route but inside the gate, exits correctly."""
    env = _get_env_instance(SectorXPlusEnv, num_aircraft=1)
    env.reset(seed=0)
    callsign = next(iter(env.simulator_env.aircraft))
    _step_until_in_sector(env, callsign)

    places = env.simulator_env.airspace.fixes.places
    route = env.simulator_env.aircraft[callsign].flight_plan.route.filed
    boundary_fix, before = places[route[-2]], places[route[-3]]
    outbound = before.bearing_to(boundary_fix)
    # 3 nm back from the boundary fix along the final leg, then sideways
    start = boundary_fix.forward(3.0, (outbound + 180.0) % 360).forward(8.0, (outbound + 90.0) % 360)
    _put_aircraft_on_heading(env, callsign, start, outbound)

    assert _run_until_archived(env, callsign) == PositionStatus.EXIT_REACHED


def test_aircraft_leaving_through_airway_side_is_out_sector() -> None:
    """An aircraft that leaves through the side of an airway (not its gate) is OUT_SECTOR."""
    env = _get_env_instance(SectorXPlusEnv, num_aircraft=1)
    env.reset(seed=0)
    callsign = next(iter(env.simulator_env.aircraft))
    _step_until_in_sector(env, callsign)

    places = env.simulator_env.airspace.fixes.places
    route = env.simulator_env.aircraft[callsign].flight_plan.route.filed
    boundary_fix, before = places[route[-2]], places[route[-3]]
    outbound = before.bearing_to(boundary_fix)
    # 20 nm back from the boundary fix on the route, heading straight at the airway side
    start = boundary_fix.forward(20.0, (outbound + 180.0) % 360)
    _put_aircraft_on_heading(env, callsign, start, (outbound + 90.0) % 360)

    assert _run_until_archived(env, callsign) == PositionStatus.OUT_SECTOR
    assert np.isfinite(env.ac_archived[callsign].dist_away_from_incorrect_sector_exit)


def _has_passed(boundary_fix: Pos2D, outbound: float, position: Pos2D) -> bool:
    """Whether a position is beyond the boundary fix, in the outbound direction."""
    diff = abs((boundary_fix.bearing_to(position) - outbound + 180.0) % 360.0 - 180.0)
    return diff < 90.0


def test_exit_reached_only_after_crossing_the_boundary() -> None:
    """A route-following aircraft is IN_SECTOR until it has crossed its exit gate."""
    env = _get_env_instance(SectorXPlusEnv, num_aircraft=1)
    env.reset(seed=0)
    callsign = next(iter(env.simulator_env.aircraft))
    _step_until_in_sector(env, callsign)

    places = env.simulator_env.airspace.fixes.places
    route = env.simulator_env.aircraft[callsign].flight_plan.route.filed
    boundary_fix, before = places[route[-2]], places[route[-3]]
    outbound = before.bearing_to(boundary_fix)

    for _ in range(300):
        tracker = env.get_tracked_aircraft_data(callsign)
        if tracker.pos_status == PositionStatus.EXIT_REACHED:
            assert _has_passed(boundary_fix, outbound, tracker.position)
            return
        env.step(NOOP)
    pytest.fail(f"{callsign} did not reach its exit within 300 steps.")


def test_aircraft_turning_away_just_before_gate_is_out_sector() -> None:
    """An aircraft that turns away just before its gate and leaves elsewhere is OUT_SECTOR."""
    env = _get_env_instance(SectorXPlusEnv, num_aircraft=1)
    env.reset(seed=0)
    callsign = next(iter(env.simulator_env.aircraft))
    _step_until_in_sector(env, callsign)

    places = env.simulator_env.airspace.fixes.places
    route = env.simulator_env.aircraft[callsign].flight_plan.route.filed
    boundary_fix, before = places[route[-2]], places[route[-3]]
    outbound = before.bearing_to(boundary_fix)
    # 1.5 nm back from the boundary fix on the route, heading for the gate
    _put_aircraft_on_heading(env, callsign, boundary_fix.forward(1.5, (outbound + 180.0) % 360), outbound)
    env.step(NOOP)
    assert not _has_passed(boundary_fix, outbound, env.simulator_env.aircraft[callsign].pos2d())

    # turn parallel to the sector boundary, towards the side of the airway
    env.simulator_env.aircraft[callsign].heading = (outbound + 90.0) % 360
    assert _run_until_archived(env, callsign) == PositionStatus.OUT_SECTOR


def test_vertical_reward_fallback_matches_tracker() -> None:
    """Without tracker data, the vertical rewards compute the same distance to exit as the tracker."""
    env = _get_env_instance(SectorXPlusEnv, num_aircraft=5)
    env.reset(seed=0)
    for _ in range(20):
        env.step(NOOP)
    sector = env.active_airspace_sector
    for callsign, tracker in env.ac_tracker.items():
        _, exit_fl, exit_pos = _get_relevant_data(None, callsign, env.simulator_env, sector)
        exit_window = _exit_window(env.simulator_env, callsign, sector, env.exit_window_width)
        aircraft = env.simulator_env.aircraft[callsign]
        ret = basic_distances(aircraft, env.simulator_env.airspace, exit_pos, exit_fl, exit_window=exit_window)
        assert ret[2] == pytest.approx(tracker.track_dist_to_exit_cr, abs=0.01)
