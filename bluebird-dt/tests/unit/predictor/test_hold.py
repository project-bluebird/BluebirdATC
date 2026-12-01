from copy import deepcopy
from itertools import pairwise
from math import degrees, radians, tan

import pytest

from bluebird_dt.core import Action, Aircraft, Environment, HoldParameters, HoldState
from bluebird_dt.predictor import SimplePredictor
from bluebird_dt.predictor.predictor import HOLD_MAX_BANK_ANGLE
from bluebird_dt.utility.constants import G_ACC
from bluebird_dt.utility.convert import KT_TO_MPS


def start_hold(environment: Environment, hold: HoldParameters, cas: int = 150) -> tuple[Aircraft, SimplePredictor]:
    """Put AIR0 in the hold, slow enough at FL50 to turn at the standard rate."""
    aircraft = environment.aircraft["AIR0"]
    aircraft.fl = aircraft.cleared_instructions.fl = aircraft.selected_instructions.fl = 50
    aircraft.selected_instructions.cas = cas
    aircraft.cleared_instructions.cas = cas
    aircraft.pilot.process_lateral_actions(Action(aircraft.callsign, "route_direct_to,hold_at_fix", hold), environment)
    return aircraft, SimplePredictor(1.0, 2.0, fixes=environment.airspace.fixes)


def test_coarse_hold_timestep_matches_one_second_integration(generate_simple_environment: Environment):
    environment = generate_simple_environment
    aircraft, fine_predictor = start_hold(environment, HoldParameters(fix="EARTH", outbound_time_s=30), cas=360)
    coarse_aircraft = deepcopy(aircraft)
    coarse_predictor = SimplePredictor(300.0, 2.0, fixes=environment.airspace.fixes)

    coarse_predictor.predict_aircraft(coarse_aircraft, 300.0, deepcopy_aircraft=False)
    for _ in range(300):
        fine_predictor.predict_aircraft(aircraft, 1.0, deepcopy_aircraft=False)

    assert coarse_aircraft.predictor_params["hold"] == aircraft.predictor_params["hold"]
    assert coarse_aircraft.heading == pytest.approx(aircraft.heading)
    assert coarse_aircraft.pos2d().distance(aircraft.pos2d()) == pytest.approx(0.0, abs=1e-6)


def test_repeating_standard_rate_hold(generate_simple_environment: Environment):
    environment = generate_simple_environment
    hold_fix = environment.airspace.fixes.places["EARTH"]
    aircraft, predictor = start_hold(
        environment, HoldParameters(fix="EARTH", outbound_time_s=30, turn_direction="right")
    )

    transitions = []
    turn_headings = []
    for elapsed in range(1, 501):
        predictor.predict_aircraft(aircraft, 1.0, deepcopy_aircraft=False)
        state: HoldState = aircraft.predictor_params["hold"]
        if not transitions or transitions[-1][0] != state.phase:
            transitions.append((state.phase, elapsed, aircraft.pos2d()))
        if state.phase in ["turn_outbound", "turn_inbound"]:
            turn_headings.append(aircraft.heading)

    phases = [phase for phase, _, _ in transitions]
    assert phases[:7] == ["direct_to_fix", "turn_outbound", "outbound", "turn_inbound", "inbound", "turn_outbound", "outbound"]

    times = [time for _, time, _ in transitions]
    assert times[2] - times[1] == 60
    assert times[3] - times[2] == 30
    assert times[4] - times[3] == 60

    turn_outbound_positions = [position for phase, _, position in transitions if phase == "turn_outbound"]
    assert all(position.distance(hold_fix) <= 2.2 for position in turn_outbound_positions)

    turn_deltas = [(second - first) % 360 for first, second in pairwise(turn_headings)]
    assert max(delta for delta in turn_deltas if delta < 10.0) == pytest.approx(3.0, abs=0.01)


def test_fast_hold_turns_are_bank_limited(generate_simple_environment: Environment):
    aircraft, predictor = start_hold(generate_simple_environment, HoldParameters(fix="EARTH"), cas=360)

    for _ in range(500):
        heading = aircraft.heading
        predictor.predict_aircraft(aircraft, 1.0, deepcopy_aircraft=False)
        if aircraft.predictor_params["hold"].phase == "turn_inbound":
            break

    bank_limited_rate = degrees(G_ACC * tan(radians(HOLD_MAX_BANK_ANGLE)) / (aircraft.speed_tas * KT_TO_MPS))
    assert bank_limited_rate < 3.0
    assert (aircraft.heading - heading) % 360 == pytest.approx(bank_limited_rate, rel=0.05)


def test_published_inbound_course(generate_simple_environment: Environment):
    aircraft, predictor = start_hold(
        generate_simple_environment,
        HoldParameters(fix="EARTH", inbound_course_deg=90, outbound_time_s=30, turn_direction="left"),
    )

    headings = {}
    for _ in range(500):
        predictor.predict_aircraft(aircraft, 1.0, deepcopy_aircraft=False)
        headings.setdefault(aircraft.predictor_params["hold"].phase, aircraft.heading)

    assert headings["outbound"] == pytest.approx(270, abs=0.1)
    assert headings["inbound"] == pytest.approx(90, abs=0.1)


def test_hold_state_survives_aircraft_json_roundtrip(generate_simple_environment: Environment):
    environment = generate_simple_environment
    aircraft = environment.aircraft["AIR0"]
    aircraft.predictor_params["hold"] = HoldState(
        parameters=HoldParameters(fix="EARTH", turn_direction="left"),
        location=environment.airspace.fixes.places["EARTH"],
        inbound_track_deg=0.0,
        phase="outbound",
        outbound_elapsed_s=12.0,
    )

    restored = aircraft.from_json(aircraft.to_json())

    assert restored.predictor_params["hold"] == aircraft.predictor_params["hold"]
