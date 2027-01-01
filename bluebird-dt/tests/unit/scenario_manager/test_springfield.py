import ast
import os

import pandas as pd
import pytest
from bluebird_dt.airspace_generator import SimpleSpringfieldAirspaceGenerator, SpringfieldAirspaceGenerator
from bluebird_dt.core import Action, Pos2D
from bluebird_dt.scenario_manager import SimpleSpringfieldScenarioManager, SpringfieldScenarioManager
from bluebird_dt.scenario_manager.springfield import (
    SimpleSpringfieldScenarioManagerConfig,
    SpringfieldScenarioManagerConfig,
)
from bluebird_dt.simulator.common import list_sim_scenarios
from bluebird_dt.manager import EnvironmentManager
from bluebird_dt.simulator import Simulator

def test_incomm():
    """
    Test that aircraft have their current_sector updated when they enter,
    and that the `on_route` flag gets set to False
    """
    sim = SimpleSpringfieldScenarioManager(scenario_name="testScenario").to_simulator(
        log_filename="test",
        autosave_interval=None,
    )
    # aircraft AIR01 starts off outside the sector
    assert "AIR01" in sim.manager.environment.aircraft
    assert sim.manager.environment.aircraft["AIR01"].current_sector == "background"
    assert sim.manager.environment.aircraft["AIR01"].on_route == True
    # roll the simulation forwards 3 mins
    for _ in range(30):
        sim.evolve(6)
    # AIR01 should now be in the sector, with on_route flag set to False
    assert sim.manager.environment.aircraft["AIR01"].current_sector == "SPRINGFIELD"
    assert sim.manager.environment.aircraft["AIR01"].on_route == False

def test_outcomm():
    """
    Test that aircraft are outcommed when leaving the sector via the correct boundary edge
    """
    sim = SimpleSpringfieldScenarioManager(scenario_name="testScenario").to_simulator(
        log_filename="test",
        autosave_interval=None,
    )
    # AIR01 is going from TERMI in the NE to LEGGO in the south.
    # If, when it gets close to SIMPS, it changes heading to 180,
    # it should exit through the correct edge of the sector.
    sim.evolve(500)
    fix_pos = sim.manager.environment.airspace.fixes.places["SIMPS"]
    while True:
        sim.evolve(10)
        aircraft = sim.manager.environment.aircraft["AIR01"]
        
        if Pos2D(aircraft.lat, aircraft.lon).distance(fix_pos) < 10.0:
            break
    action = Action(callsign="AIR01", kind="change_heading_to", value=180., agent="test", sector="SPRINGFIELD")
    sim.manager.receive_actions([action])
    for _ in range(100):
        sim.evolve(10)
    # by now, should have been outcommed
    assert sim.manager.environment.aircraft["AIR01"].current_sector == "background"
    # should still have "on_route" flag set to False
    assert sim.manager.environment.aircraft["AIR01"].on_route == False


def test_landing():
    """
    Test that aircraft with final fix at EGRR are removed from the simulation 
    when they get close to it.
    """
    sim = SpringfieldScenarioManager(scenario_name="test-airport-scenario").to_simulator(
        log_filename="test",
        autosave_interval=None,
    )
    sim.evolve(800)
    # AIR03 has a route starting at CAKES and ending at EGRR
    # when we get to STEPP, set heading towards EGGR
    fix_pos = sim.manager.environment.airspace.fixes.places["STEPP"]
    while True:
        sim.evolve(10)
        aircraft = sim.manager.environment.aircraft["AIR03"]
        if Pos2D(aircraft.lat, aircraft.lon).distance(fix_pos) < 10.0:
            break
    fix_pos = sim.manager.environment.airspace.fixes.places["EGRR"]
    heading_target = Pos2D(aircraft.lat, aircraft.lon).bearing_to(fix_pos)
    action = Action(callsign="AIR03", kind="change_heading_to", value=heading_target, agent="test", sector="SPRINGFIELD")
    sim.manager.receive_actions([action])
    for _ in range(20):
        sim.evolve(10)
    # set the heading again in case the turn model means we would miss EGRR 
    heading_target = Pos2D(aircraft.lat, aircraft.lon).bearing_to(fix_pos)
    action = Action(callsign="AIR03", kind="change_heading_to", value=heading_target, agent="test", sector="SPRINGFIELD")
    sim.manager.receive_actions([action])
    for _ in range(60):
        sim.evolve(12)
    # by this point, AIR03 should have been removed from the environment
    print(Pos2D(aircraft.lat, aircraft.lon).distance(fix_pos))
    assert "AIR03" not in sim.manager.environment.aircraft

def test_to_simulator():
    """
    Test the SpringfieldScenarioManager.to_simulator() method creates the required components and sets the appropriate variables correctly.
    """
    
    simulator = SpringfieldScenarioManager(scenario_name="example-scenario").to_simulator(
        scenario_name="example-scenario",
        log_filename="test",
        autosave_interval=None,
    )

    assert isinstance(simulator.manager, EnvironmentManager)
    assert isinstance(simulator.scenario_manager, SpringfieldScenarioManager)
    assert isinstance(simulator.projection_centre, tuple)
    assert isinstance(simulator, Simulator)

    assert simulator.scenario_name == "example-scenario"
    assert simulator.category is None

    assert simulator.manager.event_logger.log_name == "test"
    assert simulator.saver.save_config.autosave_interval is None

    # Check returned simulator works as expected
    simulator.evolve(6)
    assert len(simulator.manager.environment.aircraft) is not None

@pytest.mark.parametrize(
        "scenario_name", 
        ("llm-scenario", "example-scenario", "testScenario")
)
def test_sim_from_category(scenario_name):
    """
    Test that we can instantiate the simulator using "from_category"
    """
    s = Simulator.from_category("Springfield", scenario_name)
    assert isinstance(s, Simulator)


FULL_SPRINGFIELD_INDIVIDUAL_SECTORS = {"GILES", "JIMMI", "LORNA", "MILLA", "NATOR", "OTTER"}


def test_full_springfield_airspace():
    """
    The full Springfield airspace has several real sectors, with JIMMI and NATOR bandboxed into SPRINGFIELD.
    """
    sim = Simulator.from_category("Springfield", "testScenario", autosave_interval=None, save_log_to_file=False)
    airspace = sim.manager.environment.airspace
    assert set(airspace.sectors) == {"GILES", "LORNA", "MILLA", "OTTER", "SPRINGFIELD"}
    assert set(airspace.list_individual_sectors()) == FULL_SPRINGFIELD_INDIVIDUAL_SECTORS
    assert sorted(airspace.airspace_configuration["SPRINGFIELD"]) == ["JIMMI", "NATOR"]
    assert sim.category == "Springfield"
    assert isinstance(sim.scenario_manager, SpringfieldScenarioManager)
    assert not isinstance(sim.scenario_manager, SimpleSpringfieldScenarioManager)
    assert isinstance(sim.config().scenario, SpringfieldScenarioManagerConfig)


def test_simple_springfield_airspace():
    """
    The simple Springfield airspace is a single SPRINGFIELD sector, with no bandboxing.
    """
    sim = Simulator.from_category("SimpleSpringfield", "testScenario", autosave_interval=None, save_log_to_file=False)
    airspace = sim.manager.environment.airspace
    assert list(airspace.sectors) == ["SPRINGFIELD"]
    assert airspace.airspace_configuration == {"SPRINGFIELD": ["SPRINGFIELD"]}
    assert sim.category == "SimpleSpringfield"
    assert isinstance(sim.scenario_manager, SimpleSpringfieldScenarioManager)
    assert isinstance(sim.config().scenario, SimpleSpringfieldScenarioManagerConfig)


def test_scenario_lists_come_from_each_data_directory():
    """
    Each category lists the scenarios in its own data directory.
    """
    full = SpringfieldScenarioManager.list_scenarios()
    simple = SimpleSpringfieldScenarioManager.list_scenarios()
    assert full == list_sim_scenarios("Springfield")
    assert simple == list_sim_scenarios("SimpleSpringfield")
    assert "Test_Scenario_1_3Aircraft_Easy" in simple
    assert "Test_Scenario_1_3Aircraft_Easy" not in full


SPRINGFIELD_MANAGERS = {"Springfield": SpringfieldScenarioManager, "SimpleSpringfield": SimpleSpringfieldScenarioManager}


@pytest.mark.parametrize(
    ("category", "scenario_name"),
    [(category, name) for category, sm in SPRINGFIELD_MANAGERS.items() for name in sm.list_scenarios()],
)
def test_every_scenario_loads_and_evolves(category, scenario_name):
    """
    Every scenario in each category loads, and can be evolved, on its own airspace.
    """
    sim = Simulator.from_category(category, scenario_name, autosave_interval=None, save_log_to_file=False)
    sim.evolve(60)
    sim.close()


@pytest.mark.parametrize("category", SPRINGFIELD_MANAGERS)
def test_routes_only_use_known_fixes(category):
    """
    Every fix used by the airspace's routes, and by each scenario's flights, is in the airspace's fixes.
    """
    sm = SPRINGFIELD_MANAGERS[category]
    generator = sm.airspace_generator
    fixes = set(generator._fixes_init().places)

    missing = {}
    if os.path.isfile(generator.routes_path()):
        route_fixes = {fix for route in generator._routes_init() for fix in route.filed}
        if unknown := route_fixes - fixes:
            missing["routes_and_exits.json"] = sorted(unknown)
    for scenario_name in sm.list_scenarios():
        flights = pd.read_csv(os.path.join(sm.scenario_directory(), scenario_name, "flight.csv"))
        flight_fixes = {fix for route in flights["expanded_route"] for fix in ast.literal_eval(route)}
        if unknown := flight_fixes - fixes:
            missing[scenario_name] = sorted(unknown)

    assert missing == {}, f"Fixes missing from {generator.fixes_path()}: {missing}"


def test_full_springfield_has_no_routes():
    """
    The full Springfield airspace has no routes file, and says so clearly if routes are asked for.
    """
    with pytest.raises(FileNotFoundError, match="use SimpleSpringfield"):
        SpringfieldAirspaceGenerator().generate_airspace()
    _, routes = SimpleSpringfieldAirspaceGenerator().generate_airspace()
    assert len(routes) > 0
