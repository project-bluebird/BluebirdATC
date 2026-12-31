import numpy as np
import pytest
from shapely.geometry import MultiPolygon, Polygon, box

from bluebird_dt.airspace_generator.airspace_loader import AirspaceLoader
from bluebird_dt.core import Action
from bluebird_dt.core.aircraft import Aircraft
from bluebird_dt.core.airspace import Airspace
from bluebird_dt.core.environment import Environment
from bluebird_dt.core.fixes import Fixes
from bluebird_dt.core.pos2d import Pos2D
from bluebird_dt.core.route import Route
from bluebird_dt.core.sector import Sector
from bluebird_dt.core.volume import Volume
from bluebird_dt.events import EventHandler
from bluebird_dt.manager import EnvironmentManager
from bluebird_dt.scenario_manager.infinite import Infinite, check_safe_to_spawn
from bluebird_dt.simulator import Simulator
from bluebird_dt.utility import geometry


class ScriptedPoisson:
    """
    Wraps a random Generator so that `poisson` returns scripted counts, then 0, and records the rate it is called
    with. Everything else is passed to the wrapped Generator.
    """

    def __init__(self, rng, counts=()):
        self._rng = rng
        self.counts = list(counts)
        self.rates = []

    def poisson(self, lam):
        self.rates.append(lam)
        return self.counts.pop(0) if self.counts else 0

    def __getattr__(self, name):
        return getattr(self._rng, name)


def test_init_exceptions(generate_i):
    """
    Test various misuses of the constructor
    """

    airspace, routes = generate_i

    # needs at least airspace and routes as constructor args
    with pytest.raises(TypeError):
        Infinite()

    with pytest.raises(ValueError):
        Infinite(airspace=airspace, routes=routes, initial_spawn_rate=-0.4)

    with pytest.raises(ValueError):
        Infinite(airspace=airspace, routes=routes, initial_spawn_rate=0.1, max_spawn_rate=0.05)
    

@pytest.mark.parametrize(
    "airspace_routes, num_starter_aircraft",
    [
        ("generate_i", 2),
        ("generate_x", 4),
        ("generate_y", 3),
    ],
)
def test_all_airspaces(airspace_routes, num_starter_aircraft, request):
    """
    Test generator works for all available Airspaces.

    For each Airspace, check:
       - the correct number of Aircraft is generated
       - the two Aircraft are travelling in opposite direction on the same Route
       - the entry/exit Coordinations FLs are within the Airspace limits at entry/exit
    """

    airspace, routes = request.getfixturevalue(airspace_routes)
    sector_name = list(airspace.sectors.keys())[0]
    em = Infinite(airspace=airspace, routes=routes, num_starter_aircraft=num_starter_aircraft).create_env_manager()

    flight_plans = em.event_handler.flight_df

    assert len(em.event_handler.radar_df) == num_starter_aircraft
    # evolve the simulation a few steps to allow all starter aircraft to spawn
    for _ in range(num_starter_aircraft):
        em.evolve(6)
    volume = airspace.sectors[sector_name].volumes[0]
    for i in range(num_starter_aircraft):
        flight_plan = flight_plans.iloc[i]
        assert volume.min_fl <= em.environment.entry_coordination(sector_name, flight_plan.callsign).fl <= volume.max_fl

@pytest.mark.parametrize(
    "initial_spawn_rate, spawn_rate_increment, spawn_rate_increase_interval, max_spawn_rate",
    [
        (0.01, 0.01, 6, 0.1),
        (0.02, 0.03, 12, 0.3),
        (0.05, 0.1, 24, 0.08),
    ],
)
def test_spawn_frequency_ramp_up(generate_x, initial_spawn_rate, spawn_rate_increment, spawn_rate_increase_interval, max_spawn_rate):
    """
    The spawn frequency should increment by a specified amount after a specified
    interval, until it reaches a maximum.  Check that
    - it starts off at the correct value
    - it never exceeds the maximum
    - it increments as expected
    """
    airspace, routes = generate_x
    sim = Infinite(
        airspace=airspace, 
        routes=routes, 
        initial_spawn_rate=initial_spawn_rate, 
        spawn_rate_increment=spawn_rate_increment, 
        spawn_rate_increase_interval=spawn_rate_increase_interval, 
        max_spawn_rate=max_spawn_rate
    ).to_simulator()
    assert sim.scenario_manager.current_spawn_rate == initial_spawn_rate
    
    for i in range(10):
        sim.evolve(6)
        num_increments = i*6 // spawn_rate_increase_interval
        expected_spawn_rate = min(
            max_spawn_rate,
            initial_spawn_rate + num_increments*spawn_rate_increment
        )
        assert np.allclose(sim.scenario_manager.current_spawn_rate, expected_spawn_rate, atol=0.001)


def test_ramp_without_interval():
    """
    setup with a spawn_rate_increment but no spawn_rate_increase_interval
    should raise the spawn rate every 300 s, the default interval.
    """
    sim = Infinite.setup(
        "X-Sector", initial_spawn_rate=0.01, spawn_rate_increment=0.01, random_seed=0, autosave_interval=None
    )
    sm = sim.scenario_manager
    sm.rng = ScriptedPoisson(sm.rng)
    # setup leaves the environment at 6 s, so the 50th update is at 300 s
    for _ in range(49):
        sim.evolve(6)
    assert sm.current_spawn_rate == 0.01
    sim.evolve(6)
    assert sm.current_spawn_rate == pytest.approx(0.02)


def test_draws_use_current_spawn_rate(generate_x):
    """
    Each second's Poisson trial for spawning should use the current spawn rate,
    so a higher rate gives more aircraft on average.
    """
    airspace, routes = generate_x
    sm = Infinite(
        airspace=airspace,
        routes=routes,
        initial_spawn_rate=0.05,
        spawn_rate_increment=0.15,
        spawn_rate_increase_interval=12,
        max_spawn_rate=0.2,
        random_seed=0,
    )
    sim = sm.to_simulator()
    sm.rng = ScriptedPoisson(sm.rng)
    for _ in range(4):
        sim.evolve(6)
    # the trials at 6 s use the initial rate, and those at 12 s and 18 s the rate raised at 12 s
    assert sm.rng.rates == pytest.approx([0.05] * 6 + [0.2] * 12)


def test_spawn_trials_cover_each_second_once(generate_x):
    """
    Spawning does a Poisson trial for each second. Each second should get one trial, whether or not
    an aircraft spawns, and after a spawn there should be no trials until min_spawn_delta has passed.
    """
    airspace, routes = generate_x
    sm = Infinite(airspace=airspace, routes=routes, initial_spawn_rate=0.05, max_spawn_rate=0.05, random_seed=0)
    sim = sm.to_simulator()
    # one aircraft drawn in the first trial at 12 s
    sm.rng = ScriptedPoisson(sm.rng, [0] * 6 + [1])
    num_trials = []
    for _ in range(6):
        trials_before = len(sm.rng.rates)
        sim.evolve(6)
        num_trials.append(len(sm.rng.rates) - trials_before)
    # two starter aircraft, and the one drawn at 12 s
    assert sm.next_callsign_number == 3
    # no trials at 0 s, or at 18 s when the aircraft spawns, and the trials at 24 s cover 12 s to 24 s
    assert num_trials == [0, 6, 6, 0, 12, 6]


def test_start_time(generate_x):
    """
    A scenario with a start_time should start then,
    and time its spawn rate increases and total_time_seconds from it.
    """
    airspace, routes = generate_x
    sm = Infinite(
        airspace=airspace,
        routes=routes,
        start_time=3600,
        total_time_seconds=60,
        initial_spawn_rate=0.01,
        spawn_rate_increment=0.01,
        spawn_rate_increase_interval=30,
        random_seed=0,
    )
    sim = sm.to_simulator()
    assert sim.manager.environment.time == 3600
    sm.rng = ScriptedPoisson(sm.rng)
    for _ in range(20):
        sim.evolve(6)
    # a trial for each second from 3600 s to 3660 s, with the spawn rate raised at 3630 s and 3660 s
    assert sm.rng.rates == pytest.approx([0.01] * 24 + [0.02] * 30 + [0.03] * 6)


def test_dont_set_random_seed(generate_x):
    """
    If we don't set the random seed, we should get different results every run.
    """
    airspace, routes = generate_x
    sim1 = Infinite(
        airspace=airspace, 
        routes=routes, 
        initial_spawn_rate=0.1, 
    ).to_simulator() 
    # another instance, all settings the same, no random seed set
    sim2 = Infinite(
        airspace=airspace, 
        routes=routes, 
        initial_spawn_rate=0.1,
    ).to_simulator()
    for _ in range(5):
        sim1.evolve(6)
        sim2.evolve(6)
    for k, v in sim1.manager.environment.aircraft.items():
        if not k in sim2.manager.environment.aircraft:
            continue
        assert sim2.manager.environment.aircraft[k].data() != v.data()

def test_set_random_seed(generate_x):
    """
    If we do set the random seed, we should get identical results every run.
    """
    airspace, routes = generate_x
    sim1 = Infinite(
        airspace=airspace, 
        routes=routes, 
        initial_spawn_rate=0.1,
        random_seed=1234, 
    ).to_simulator() 
    # another identical instance, including same random seed
    sim2 = Infinite(
        airspace=airspace, 
        routes=routes, 
        initial_spawn_rate=0.1,
        random_seed=1234
    ).to_simulator()
    # evolve both simulators 100 steps of 6s.
    for _ in range(100):
        sim1.evolve(6)
        sim2.evolve(6)
    for k, v in sim1.manager.environment.aircraft.items():
        assert sim2.manager.environment.aircraft[k].data() == v.data()

@pytest.mark.parametrize(
    "speed_range",
    [
        None, [500,600], [300,800]
    ],
)
def test_set_speed_range(speed_range):
    """
    Test that we can set the speed range of generated aircraft via 'setup'
    """
    sim = Infinite.setup(
        "X-Sector",
        initial_spawn_rate=0.1,
        speed_range=speed_range
    )
 
    for _ in range(50):
        sim.evolve(6)
        for ac in sim.manager.environment.aircraft.values():
            if not speed_range:
                # default range is 350-450
                assert 350. < ac.speed_tas < 450.
            else:
                assert speed_range[0] < ac.speed_tas < speed_range[1]


def test_aircraft_drawn_together_spawn_in_the_same_tick(generate_x):
    """
    Several aircraft drawn in one update should all spawn in the next tick.
    """
    airspace, routes = generate_x
    sm = Infinite(airspace=airspace, routes=routes, random_seed=0)
    sim = sm.to_simulator()
    # three aircraft drawn in the first trial, at 6 s
    sm.rng = ScriptedPoisson(sm.rng, [3])
    sim.evolve(6)
    aircraft_before = set(sim.manager.environment.aircraft)
    sim.evolve(6)
    assert len(set(sim.manager.environment.aircraft) - aircraft_before) == 3


def test_aircraft_drawn_together_do_not_overlap(generate_x):
    """
    Aircraft drawn in the same update should be kept apart, though the first ones aren't in the environment yet.
    With one route and one flight level, a second aircraft would spawn on top of the first, so only one should spawn.
    """
    airspace, routes = generate_x
    sm = Infinite(airspace=airspace, routes=routes[:1], fl_limits=(300, 300), random_seed=0)
    sim = sm.to_simulator()
    # remove the starter aircraft, which is on the route's first fix at the same level
    sim.manager.environment.aircraft.clear()
    # two aircraft drawn in the first trial, at 6 s
    sm.rng = ScriptedPoisson(sm.rng, [2])
    sim.evolve(6)
    sim.evolve(6)
    assert list(sim.manager.environment.aircraft) == ["AIR-01"]


@pytest.mark.parametrize("aircraft_on_route", [False, True])
def test_aircraft_spawned_far_behind_their_fixes_are_kept(aircraft_on_route):
    """
    Aircraft spawned further behind their fixes than the default penumbra reaches should be in the environment once they
    spawn, as the penumbra should grow to fit them.
    """
    sim = Infinite.setup(
        "X-Sector",
        spawn_distance_behind_fix=50,
        aircraft_on_route=aircraft_on_route,
        random_seed=0,
        autosave_interval=None,
    )
    sm = sim.scenario_manager
    # three aircraft drawn in the update at 6 s, due at 12 s
    sm.rng = ScriptedPoisson(sm.rng, [3])
    sim.evolve(6)
    assert {"AIR-02", "AIR-03", "AIR-04"} <= set(sim.manager.environment.aircraft)


@pytest.mark.parametrize("scenario_name", AirspaceLoader.list_airspaces())
def test_penumbra_contains_every_start_point(scenario_name):
    """
    On every airspace, the penumbra should contain every start point spawn_aircraft gives aircraft offset sideways from
    their routes, both on their first fixes, as for the starter aircraft, and behind them.
    """
    airspace, routes, sector_name = AirspaceLoader.load(scenario_name)
    sm = Infinite(airspace=airspace, routes=routes, sector_name=sector_name, aircraft_on_route=False, random_seed=0)
    em = sm.create_env_manager()
    min_lat, max_lat, min_lon, max_lon = em.square_penumbra_limits()
    for spawn_distance_behind_fix in (0, sm.spawn_distance_behind_fix):
        for _ in range(200):
            aircraft, _, _ = sm.spawn_aircraft(routes, callsign="TEST", spawn_distance_behind_fix=spawn_distance_behind_fix)
            assert min_lat < aircraft.lat <= max_lat and min_lon < aircraft.lon <= max_lon


@pytest.mark.parametrize(
    ("airspace_name", "max_minutes"),
    [("I-Sector", 5), ("X-Sector", 5), ("Xplus-Sector", 5), ("Y-Sector", 5), ("Springfield", 30)],
)
def test_max_lateral_offset_enters_sector(airspace_name: str, max_minutes: int):
    """
    An aircraft that starts as far as possible to either side of its route should still enter the sector in good time.
    """
    airspace, routes, sector_name = AirspaceLoader.load(airspace_name)
    sm = Infinite(airspace=airspace, routes=routes, sector_name=sector_name, aircraft_on_route=False)
    for route in routes:
        first_fix, second_fix = (airspace.fixes.places[fix] for fix in route.filed[:2])
        heading = first_fix.bearing_to(second_fix)
        for offset_heading in geometry.get_perpendicular_headings(first_fix, second_fix, airspace.geo_helper):
            start = first_fix.forward(sm.max_lateral_offset(route), offset_heading).forward(10, (heading + 180) % 360)
            # where it is each minute at the slowest default speed
            positions = [start.forward(350 * minutes / 60, heading) for minutes in range(max_minutes + 1)]
            assert any(airspace.sectors[sector_name].contains_laterally(position) for position in positions)


@pytest.mark.parametrize(
    "min_spawn_distance",
    [
        5., 10., 20.
    ],
)
def test_check_safe_to_spawn(generate_simple_environment, min_spawn_distance):
    """
    Test the function that vetoes aircraft from spawning too close to others.
    Simple environment fixture has two aircraft:
    AIR0: lat,lon = (-1.0,0.0), FL=150
    AIR1: lat,lon = (1.0,0.0), FL=200
    """
    env = generate_simple_environment
    # barely moving, so that only the distance now matters
    for ac in env.aircraft.values():
        ac.speed_tas = 1e-6
    # generate 1000 random candidate aircraft between (-1,-1) and (1,1)
    for _ in range(100):
        lat = np.random.random()*2 - 1
        lon = np.random.random()*2 - 1
        possible_fls = list(range(140,220,10))
        fl = float(np.random.choice(possible_fls))
        sfl = int(np.random.choice(possible_fls))
        heading = np.random.randint(0,360)
        a = Aircraft(callsign="TEST",lat=lat,lon=lon,fl=fl,heading=heading, flight_plan=None)
        a.selected_instructions.fl=sfl
        a.speed_tas = 1e-6

        expected_safe = True
        for existing_ac in env.aircraft.values():
            distance = a.pos2d().distance(existing_ac.pos2d())
            overlapping_fl = (
                (min(a.fl, a.selected_fl) <= max(existing_ac.fl, existing_ac.selected_fl)) and \
                (max(a.fl, a.selected_fl) >= min(existing_ac.fl, existing_ac.selected_fl))
            )
            if (distance < min_spawn_distance) and overlapping_fl:
                expected_safe = False
                break
        assert expected_safe == check_safe_to_spawn(a, env, min_spawn_distance)


@pytest.mark.parametrize(
    "distance,heading,speed,fl,expected_safe",
    [
        (50, 180, 400.0, 200.0, False),  # head-on, 10 NM apart in 3 minutes
        (50, 180, 400.0, 220.0, True),  # head-on, at another level
        (80, 180, 400.0, 200.0, True),  # head-on, 10 NM apart in just over 5 minutes
        (12, 0, 400.0, 200.0, True),  # following at the same speed
        (12, 0, 450.0, 200.0, False),  # catching up, 10 NM apart in under 3 minutes
        (12, 0, 350.0, 200.0, True),  # falling behind
    ],
)
def test_check_safe_to_spawn_looks_ahead(
    generate_simple_environment: Environment, distance: int, heading: int, speed: float, fl: float, expected_safe: bool
):
    """
    Test that aircraft are vetoed when they would get too close to another in the next 5 minutes. They spawn
    `distance` NM away from AIR1, on the side they reach it from with the given heading. AIR1 flies north at 400 kt.
    """
    env = generate_simple_environment
    existing_ac = env.aircraft["AIR1"]
    existing_ac.heading = 0
    existing_ac.speed_tas = 400.0

    pos = existing_ac.pos2d().forward(distance, heading + 180)
    new_ac = Aircraft(callsign="TEST", lat=pos.lat, lon=pos.lon, fl=fl, heading=heading, flight_plan=None)
    new_ac.speed_tas = speed
    assert check_safe_to_spawn(new_ac, env) == expected_safe


@pytest.mark.parametrize("heading,turning_to,expected_safe", [(0, 90, True), (90, 0, False)])
def test_check_safe_to_spawn_uses_heading_after_turn(
    generate_simple_environment: Environment, heading: int, turning_to: int, expected_safe: bool
):
    """
    Test that an aircraft in a turn is judged on the heading it is turning to. The new aircraft is 50 NM north of AIR1
    and flying south, so they only get too close if AIR1 flies north.
    """
    env = generate_simple_environment
    existing_ac = env.aircraft["AIR1"]
    existing_ac.heading = heading
    existing_ac.heading_changing_to = turning_to
    existing_ac.speed_tas = 400.0

    pos = existing_ac.pos2d().forward(50, 0)
    new_ac = Aircraft(callsign="TEST", lat=pos.lat, lon=pos.lon, fl=200.0, heading=180, flight_plan=None)
    new_ac.speed_tas = 400.0
    assert check_safe_to_spawn(new_ac, env) == expected_safe


@pytest.mark.parametrize("error", [-1e-12, 1e-12])
@pytest.mark.parametrize("fl,expected_safe", [(190.0, True), (200.0, False), (210.0, True)])
def test_check_safe_to_spawn_level_rounding(
    generate_simple_environment: Environment, error: float, fl: float, expected_safe: bool
):
    """
    An aircraft whose level is off by rounding error should count as at that level, and not at the ones next to it.
    """
    env = generate_simple_environment
    existing_ac = env.aircraft["AIR1"]
    existing_ac.fl = 200.0 + error
    existing_ac.selected_instructions.fl = 200

    new_ac = Aircraft(callsign="TEST", lat=1.0, lon=0.0, fl=fl, heading=0, flight_plan=None)
    new_ac.speed_tas = 400.0
    assert check_safe_to_spawn(new_ac, env) == expected_safe


@pytest.mark.parametrize("speed", [None, 0.0])
def test_check_safe_to_spawn_without_speed(generate_simple_environment: Environment, speed: float | None):
    """
    Test that an aircraft without a speed raises an error.
    """
    new_ac = Aircraft(callsign="TEST", lat=1.0, lon=0.0, fl=200.0, heading=0, flight_plan=None)
    new_ac.speed_tas = speed
    with pytest.raises(ValueError, match="must both have a speed"):
        check_safe_to_spawn(new_ac, generate_simple_environment)


def test_different_aircraft_type():
    """
    Test that we can use a custom Aircraft type.
    """
    class MyAircraft(Aircraft):
        pass
    sim = Infinite.setup(
            "X-Sector",
            initial_spawn_rate=0.05,
            max_spawn_rate=0.1,
            typeof_aircraft=MyAircraft,
        )
    
    # wait for some aircraft to spawn
    sim.evolve(60)
    # should be some aircraft by now
    assert len(sim.manager.environment.aircraft) > 0
    # should all be of type `MyAircraft`
    for aircraft in sim.manager.environment.aircraft.values():
        assert isinstance(aircraft, MyAircraft)

@pytest.mark.parametrize(
        "fl_limits",
        ((50,400), (300,350))
)
def test_springfield_fl_limits(fl_limits):
    """
    Test that on the Springfield sector, we only spawn aircraft within the
    specified FL range.
    """
    for _ in range(10):
        airspace, routes, _ = AirspaceLoader.load("Springfield")
        sm = Infinite(
            airspace=airspace, 
            routes=routes, 
            initial_spawn_rate=0.1,
            max_spawn_rate=0.1,
            fl_limits=fl_limits
        )
        em = sm.create_env_manager()
        em.evolve(60)
        for ac in em.environment.aircraft.values():
            assert ac.fl >= fl_limits[0]
            assert ac.fl <= fl_limits[1]


@pytest.mark.parametrize(
        "scenario_name", 
        ("I-Sector","Y-Sector", "X-Sector", "Xplus-Sector", "Springfield")
)        
def test_sim_from_category(scenario_name):
    """
    Test that we can instantiate the simulator using "from_category"
    """
    s = Simulator.from_category("Infinite", scenario_name)
    assert isinstance(s, Simulator)


@pytest.mark.parametrize(
    "scenario_name,runtime_seconds,step_seconds,wont_make",
    [
        ("I-Sector", 60 * 50, 6, []),
        ("Y-Sector", 60 * 50, 6, []),
        ("X-Sector", 60 * 50, 6, []),
        ("Xplus-Sector", 60 * 50, 6, []),
    ],
)
def test_outcomm_handler(
    scenario_name: str, runtime_seconds: int, step_seconds: int, wont_make: list[str]
):
    airspace, routes, _ = AirspaceLoader.load(scenario_name)
    sector_name = list(airspace.sectors.keys())[0]
    simulator = Infinite(airspace, routes, random_seed=1, initial_spawn_rate=0.5, aircraft_on_route=True , max_spawn_rate=1, total_time_seconds=60).to_simulator(autosave_interval=None)
    aircraft_issued: list[str] = []

    num_sim_steps = runtime_seconds // step_seconds
    callsigns: set[str] = set()
    
    for _ in range(num_sim_steps):
        _ = simulator.evolve(step_seconds)

        for callsign, _ in simulator.manager.environment.aircraft.items():
            if callsign not in aircraft_issued:
                exit_coordination = simulator.manager.environment.exit_coordination(
                                                sector_name, callsign
                                            )

                if exit_coordination is not None:
                    simulator.manager.receive_actions(
                        [
                            Action(
                                callsign,
                                "change_flight_level_to",
                                exit_coordination.fl,
                            ),
                        ]
                    )
                    callsigns.add(callsign)

                aircraft_issued.append(callsign)

    outcomm_clearance_callsigns = {clearance["callsign"] for clearance in simulator.manager.event_logger.clearances_log if clearance["kind"] == "outcomm"}
    
    callsigns_without_outcomm_clearance = callsigns - outcomm_clearance_callsigns

    assert callsigns_without_outcomm_clearance == set()


NORTH_FLOOR = 250


def _stepped_y(layout: str) -> tuple[Airspace, list[Route], str]:
    """
    Y-Sector split at its centre into a south Volume (FL200-300) and a north part, with a Route through the north part.

    - "volumes": the north part is a second Volume (FL250-300); every Route is returned.
    - "conditional": the north part is instead a conditional Volume (FL250-300) of a Route that leaves the Sector
      through it; only that Route is returned.
    - "touching": as "volumes", with a Route that only touches the Sector, at a fix just outside the north Volume's
      northernmost corner; only that Route is returned.

    Returns (airspace, routes, sector name).
    """
    airspace, routes, name = AirspaceLoader.load("Y-Sector")
    volume = airspace.sectors[name].volumes[0]
    polygon = volume.area.boundary  # x = lon, y = lat
    min_x, min_y, max_x, max_y = polygon.bounds
    mid = polygon.centroid.y

    def volumes(geometry: Polygon | MultiPolygon, min_fl: int) -> list[Volume]:
        parts = geometry.geoms if isinstance(geometry, MultiPolygon) else [geometry]
        return [Volume.from_polygon(part, min_fl, volume.max_fl) for part in parts]

    south = volumes(polygon.intersection(box(min_x, min_y, max_x, mid)), volume.min_fl)
    north = volumes(polygon.intersection(box(min_x, mid, max_x, max_y)), NORTH_FLOOR)
    fixes = airspace.fixes

    if layout == "conditional":
        route = next(route for route in routes if fixes.places[route.filed[-1]].lat > mid)
        keys = {"_".join(sorted(segment)) for segment in route.segments()}
        sector = Sector(south, conditional_volume_dict=dict.fromkeys(keys, north[0]))
        return Airspace({name: sector}, fixes), [route], name

    if layout == "touching":
        lon, lat = max(north[0].area.boundary.exterior.coords, key=lambda xy: xy[1])
        fixes = Fixes({
            **fixes.places,
            "WEST": Pos2D(lat=lat + 1.0, lon=lon - 1.0),
            "TOUCH": Pos2D(lat=lat + 1e-6, lon=lon),
            "EAST": Pos2D(lat=lat + 1.0, lon=lon + 1.0),
        })
        routes = [Route(filed=["WEST", "TOUCH", "EAST"])]

    return Airspace({name: Sector(south + north)}, fixes), routes, name


@pytest.mark.parametrize("layout", ["volumes", "conditional", "touching"])
def test_entry_exit_levels_within_volume(layout: str) -> None:
    """
    In a Sector of Volumes with different flight level ranges, an aircraft's entry and exit levels are within the range
    of the Volume where its Route enters and leaves the Sector (#389).
    """
    airspace, routes, name = _stepped_y(layout)
    sector = airspace.sectors[name]
    all_volumes = [*sector.volumes, *(sector.conditional_volume_dict or {}).values()]

    def floor_at(point: Pos2D) -> int:
        # the highest floor of the Volumes at a point on (or near) the Sector boundary
        return max(v.min_fl for v in all_volumes if v.contains_laterally(point) or v.distance(point) <= 0.5)

    sm = Infinite(airspace=airspace, routes=routes, sector_name=name, random_seed=0)
    north = 0
    for i in range(200):
        aircraft, entry, exit_ = sm.spawn_aircraft(routes, callsign=f"T{i}", spawn_distance_behind_fix=0)
        entry_floor = floor_at(airspace.get_entry_point(aircraft, name))
        exit_floor = floor_at(airspace.get_exit_point(aircraft, name))
        north += NORTH_FLOOR in (entry_floor, exit_floor)
        assert entry.fl >= entry_floor
        assert exit_.fl >= exit_floor
    assert north > 0
