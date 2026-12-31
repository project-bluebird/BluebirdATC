import itertools
import math
import typing
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import typing_extensions
from pydantic import BaseModel, Field
from shapely import unary_union
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points
from typing_extensions import override

from bluebird_dt.airspace_generator.airspace_loader import AirspaceLoader
from bluebird_dt.core import Aircraft, Airspace, Coordination, Environment, Pos2D, Pos3D, Route, WindField
from bluebird_dt.core.coordination import CoordinationsManager
from bluebird_dt.events import EventHandler, EventLogger
from bluebird_dt.logger import logger
from bluebird_dt.manager import EnvironmentManager
from bluebird_dt.predictor import Predictor, SimplePredictor
from bluebird_dt.scenario_manager.outcomm_handler import OutcommHandler
from bluebird_dt.scenario_manager.scenario_manager import ScenarioManager
from bluebird_dt.simulator import Simulator
from bluebird_dt.utility import geometry
from bluebird_dt.utility.scenario_manager_utils import laterally_offset_start_point


class InfiniteScenarioManagerConfig(BaseModel):
    """
    Configuration of the infinite scenario manager
    """

    scenario_manager: typing.Literal["infinite"] = Field(default="infinite")


TAircraft = typing_extensions.TypeVar("TAircraft", bound=Aircraft, default=Aircraft)
TAirspaceLoader = typing_extensions.TypeVar("TAirspaceLoader", bound=AirspaceLoader, default=AirspaceLoader)
TWindField = typing_extensions.TypeVar("TWindField", bound=WindField, default=WindField)
TForecastWindField = typing_extensions.TypeVar("TForecastWindField", bound=WindField, default=WindField)
TEnvironmentManager = typing_extensions.TypeVar(
    "TEnvironmentManager",
    bound=EnvironmentManager[Aircraft, WindField, WindField],
    default=EnvironmentManager[Aircraft, WindField, WindField],
)
TEventHandler = typing_extensions.TypeVar("TEventHandler", bound=EventHandler[Aircraft], default=EventHandler[Aircraft])
TEventLogger = typing_extensions.TypeVar("TEventLogger", bound=EventLogger, default=EventLogger)
TSimulator = typing_extensions.TypeVar("TSimulator", bound=Simulator, default=Simulator)

# how far inside the Sector, from where a Route enters and leaves it, to look up the Volumes that set the allowed entry
# and exit flight levels (away from the boundary, where Volumes meet)
ROUTE_LEVEL_PROBE_NM = 0.5
# a Route within this distance (degrees) of the Sector, without entering it, touches it: the grid `Sector.boundary`
# snaps the Sector boundary to, so such Routes still get entry/exit points there
ROUTE_TOUCH_TOLERANCE_DEG = 0.00062


class Infinite(
    ScenarioManager[InfiniteScenarioManagerConfig],
    typing.Generic[TAircraft, TWindField, TForecastWindField, TEnvironmentManager, TEventLogger, TEventHandler],
):
    """
    Generate aircraft at random points at set intervals, over an indefinite period of time.
    Optionally the rate at which aircraft spawn can increase over time.
        - start from randomly chosen seed point
        - choose random route to take it to one of the other exit points.
        - entry flight level chosen from restricted range.
        - current level matches entry level
        - exit level chosen from restricted range - limited by airspace.

    """

    initial_spawn_rate: float
    max_spawn_rate: float
    spawn_rate_increment: float
    spawn_rate_increase_interval: float
    total_time_seconds: float
    random_seed: int
    projection_centre: tuple[float, float] | None = None
    event_handler_ignore_flags: EventHandler.IgnoreFlags
    airspace: Airspace
    routes: list[Route]
    sector_name: str | None
    speed_range: tuple[float, float] | None
    aircraft_on_route: bool
    start_time: int
    vertical_buffer_distance: float | int
    lateral_buffer_distance: float | int
    current_spawn_rate: float
    fix_spawn_target_interval: int
    spawn_distance_threshold: float
    spawn_distance_behind_fix: float
    num_starter_aircraft: int
    max_spawn_attempts: int
    outcomm_handler: OutcommHandler | None
    last_spawn_time: float
    last_draw_time: float
    lats_spawn_rate_increase: float
    min_spawn_delta: float
    next_callsign_number: int
    fl_limits: tuple[int, int]
    volume_aware_flight_levels: bool
    typeof_environment_manager: type[TEnvironmentManager]
    typeof_event_handler: type[TEventHandler]
    typeof_aircraft: type[TAircraft]
    typeof_event_logger: type[TEventLogger]

    def __init__(
        self,
        airspace: Airspace,
        routes: list[Route],
        sector_name: str | None = None,
        initial_spawn_rate: float = 0.03,
        max_spawn_rate: float = 0.1,
        spawn_rate_increment: float = 0.0,
        spawn_rate_increase_interval: float = 300.0,
        spawn_distance_threshold: float = 10,
        spawn_distance_behind_fix: float = 10.0,
        total_time_seconds: float | None = None,
        random_seed: int | None = None,
        automatic_outcomm: bool = True,
        num_starter_aircraft: int = 2,
        speed_range: tuple[float, float] | None = None,
        aircraft_on_route: bool = True,
        start_time: int = 0,
        max_spawn_attempts: int = 10,
        min_spawn_delta: float = 6.0,
        vertical_buffer_distance: float | int = 500,
        lateral_buffer_distance: float | int = 20,
        fl_limits: tuple[int, int] = (50, 400),
        volume_aware_flight_levels: bool = True,
        typeof_environment_manager: type[TEnvironmentManager] = EnvironmentManager,
        typeof_event_handler: type[TEventHandler] = EventHandler,
        typeof_aircraft: type[TAircraft] = Aircraft,
        typeof_event_logger: type[TEventLogger] = EventLogger,
    ):
        """
        Construct a new instance.

        Parameters
        ----------
        airspace: Airspace
            The airspace to be used in the environment
        routes: list[Route]
            The available Routes in the Airspace
        sector_name: str | None
            The Sector to be used in Coordinations. If not specified, use the first sector in the airspace
        initial_spawn_rate: float
            frequency (in 1/s) at which aircraft spawn at the start of the scenario
        max_spawn_rate: float
            maximum allowed frequency at which aircraft can spawn
        spawn_rate_increment: float
            if we choose to "ramp up" the spawn rate, this determines the step size
        spawn_rate_increase_interval: float
            if we "ramp up", this determines time in seconds between increasing the spawn rate by spawn_rate_increment.
            Default is 300.0.
        spawn_distance_threshold: float
            Minimum lateral distance in nautical miles between a new aircraft and any aircraft with overlapping level
            range, when it spawns and for the next 5 minutes if neither starts a turn or changes speed
        spawn_distance_behind_fix: float
            Distance behind starting fix that an aircraft will spawn
        total_time_seconds: float | None
            Optionally set the maximum time (in seconds) for the scenario, after which no aircraft will spawn.
        random_seed: int | None
            Optionally specify the seed for the random number generator
        automatic_outcomm: bool
            Specify if the scenario manager should automatically outcomm aircraft which leave the sector meeting exit
            coordination. Defaults to True
        num_starter_aircraft: int
            How many aircraft to spawn (at different fixes) at very start of the scenario.
        speed_range: tuple[float, float] | None
            Optional range of [min,max] speeds from which to randomly choose Aircraft speed. If not provided,
            speeds of all Aircraft are set to a range 350-450 knots
        aircraft_on_route: bool
            If True, spawned aircraft will not be laterally displaced from their starting fix,
            and will have "on_route" set to True.  Default is False.
        start_time: int
            Start time of scenario, in unix time (seconds)
        max_spawn_attempts: int
            How many times to try and randomly spawn an aircraft that doesn't clash with existing aircraft
        min_spawn_delta: float
            Minimum allowed time (in seconds) between spawns.  Default is 6.0.
        vertical_buffer_distance: int or float, default is 500
            Distance to expand airspace vertical boundary by - UoM: FL
        lateral_buffer_distance: int or float, default is 20
            Minimum distance to expand airspace lateral boundary by - UoM: NMI. Widened to fit the aircraft's start
            points if they are further out.
        fl_limits: tuple[int, int]
            min, max FL at which aircraft can be spawned.
            Note that these values may be superseded if the airspace has more restrictive limits.
        volume_aware_flight_levels: bool
            If True (the default), an aircraft's entry and exit flight levels are drawn from the levels allowed by the
            Volumes where its Route enters and leaves the Sector (see `route_flight_levels`). If False, both are drawn
            from all the Sector's IFR levels, which in a Sector of Volumes with different flight level ranges can
            give levels outside the range of the entry or exit Volume. The two are the same in a single-Volume Sector.
        typeof_environment_manager: type[EnvironmentManager], optional
            If we want to use a derived class of env manager, specify here.
        typeof_aircraft: type[Aircraft], optional
            If we want to use a derived class for the aircraft class, specify here.
        typeof_event_logger: type[EventLogger], optional
            If we want to use a derived class for the event logger, specify here.
        typeof_event_handler: type[EventHandler], optional
            If we want to use a derived class for the Event Handler, specify here.
        """
        self.airspace = airspace
        self.routes = routes
        self.sector_name = sector_name if sector_name else next(iter(airspace.sectors.keys()))
        if initial_spawn_rate < 0:
            raise ValueError("spawn rate must be greater than zero")
        self.initial_spawn_rate = initial_spawn_rate
        self.current_spawn_rate = initial_spawn_rate
        if max_spawn_rate < initial_spawn_rate:
            raise ValueError("max spawn rate must be > initial spawn rate")
        self.max_spawn_rate = max_spawn_rate
        self.spawn_rate_increment = spawn_rate_increment
        self.spawn_rate_increase_interval = spawn_rate_increase_interval
        if spawn_distance_threshold < 0 or spawn_distance_behind_fix < 0:
            raise ValueError("spawn_distance_threshold, spawn_distance_behind fix must all be >=0")
        self.spawn_distance_threshold = spawn_distance_threshold
        self.spawn_distance_behind_fix = spawn_distance_behind_fix
        self.total_time_seconds = total_time_seconds
        self.num_starter_aircraft = num_starter_aircraft
        self.speed_range = speed_range if speed_range else (350, 450)
        self.aircraft_on_route = aircraft_on_route
        self.start_time = start_time
        self.vertical_buffer_distance = vertical_buffer_distance
        self.lateral_buffer_distance = lateral_buffer_distance
        self.fl_limits = fl_limits
        self.volume_aware_flight_levels = volume_aware_flight_levels
        # allowed (entry, exit) flight levels per Route, keyed by its filed fixes (see `route_flight_levels`)
        self._route_flight_levels: dict[tuple[str, ...], tuple[np.ndarray, np.ndarray]] = {}
        self.max_spawn_attempts = max_spawn_attempts
        self.typeof_environment_manager = typeof_environment_manager
        self.typeof_event_handler = typeof_event_handler
        self.typeof_aircraft = typeof_aircraft
        self.typeof_event_logger = typeof_event_logger
        self.event_handler_ignore_flags = typeof_event_handler.IgnoreFlags()
        self.rng = np.random.default_rng(random_seed)
        self.outcomm_handler = OutcommHandler() if automatic_outcomm else None

        self.last_spawn_time = float(start_time)
        self.last_draw_time = float(start_time)
        self.last_spawn_rate_increase = float(start_time)
        self.min_spawn_delta = min_spawn_delta
        self.next_callsign_number = 0
        # (spawn time, aircraft) of spawned aircraft that aren't in the environment yet
        self.waiting_aircraft: list[tuple[float, TAircraft]] = []
        # list of possible fixes to spawn aircraft at
        # (first fixes in all allowed Routes)
        self.start_fixes: list[str] = sorted({route.filed[0] for route in self.routes})
        # shuffle the starting fixes.
        self.rng.shuffle(self.start_fixes)

    def max_lateral_offset(self, route: Route) -> float:
        """
        The largest sideways offset from a route of an aircraft starting on it, in NMI: half the length of the segment
        of the sector boundary closest to its first fix, less 2.5 NMI to keep it away from the sector's edge.

        Parameters
            route: Route
                the route the aircraft starts on
        """
        volume = self.airspace.sectors[self.sector_name].volumes[0]
        segment = volume.area.nearest_segment_to_point(self.airspace.fixes.places[route.filed[0]])
        segment_start = Pos2D(lat=segment[0][1], lon=segment[0][0])
        segment_end = Pos2D(lat=segment[1][1], lon=segment[1][0])
        return max(segment_start.distance(segment_end) / 2 - 2.5, 0.0)

    def route_flight_levels(self, route: Route) -> tuple[np.ndarray, np.ndarray]:
        """
        The flight levels an aircraft on `route` can be given as its entry and exit levels.

        These are the Sector's IFR levels (see `Sector.all_ifr_flight_levels`) that lie within the range of a Volume
        where the Route enters, or leaves, the Sector. The Volumes considered include any conditional Volume of the
        Route's segments, and are looked up `ROUTE_LEVEL_PROBE_NM` inside the Sector from where the Route crosses its
        boundary (or where it touches the boundary, for a Route that only touches the Sector). In a single-Volume
        Sector, these are all the Sector's IFR levels. If the Route doesn't cross the Sector, or no IFR level is
        allowed, all the Sector's IFR levels are used. Cached per Route.

        Parameters
        ----------
        route: Route
            The Route.

        Returns
        ----------
        tuple[np.ndarray, np.ndarray]
            The allowed entry and exit flight levels, in ascending order.
        """
        key = tuple(route.filed)
        if key in self._route_flight_levels:
            return self._route_flight_levels[key]

        sector = self.airspace.sectors[self.sector_name]
        all_levels = sector.all_ifr_flight_levels(self.fl_limits)
        levels = (all_levels, all_levels)

        route_segments = {"_".join(sorted(segment)) for segment in route.segments()}
        conditional = [
            volume for segment, volume in (sector.conditional_volume_dict or {}).items() if segment in route_segments
        ]
        volumes = [*sector.volumes, *conditional]

        places = self.airspace.fixes.places
        route_points = [(places[fix].lon, places[fix].lat) for fix in route.filed if fix in places]
        if len(route_points) >= 2:
            # the parts of the Route inside the Sector (or one of its conditional Volumes), in Route order
            line = LineString(route_points)
            area = unary_union([volume.area.boundary for volume in volumes])
            inside = line.intersection(area)
            parts = [
                part for part in getattr(inside, "geoms", [inside]) if isinstance(part, LineString) and part.length > 0
            ]
            entry_point = exit_point = None
            if parts:
                parts.sort(key=lambda part: line.project(Point(part.coords[0])))
                probe = ROUTE_LEVEL_PROBE_NM / 60  # in degrees (1 NM is about 1/60 of a degree)
                entry_point = parts[0].interpolate(min(probe, parts[0].length / 2))
                exit_point = parts[-1].interpolate(max(parts[-1].length - probe, parts[-1].length / 2))
            elif line.distance(area) <= ROUTE_TOUCH_TOLERANCE_DEG:
                # the Route only touches the Sector (e.g. at a fix on its boundary): its entry and exit are both there
                entry_point = exit_point = nearest_points(area, line)[0]
            if entry_point is not None:
                levels = (
                    self._flight_levels_at(entry_point, volumes, all_levels),
                    self._flight_levels_at(exit_point, volumes, all_levels),
                )

        self._route_flight_levels[key] = levels
        return levels

    @staticmethod
    def _flight_levels_at(point: Point, volumes: list, levels: np.ndarray) -> np.ndarray:
        """
        The `levels` within the flight level range of a Volume laterally covering `point` (lon, lat; within
        `ROUTE_TOUCH_TOLERANCE_DEG`), or all `levels` if there are none.
        """
        covering = [volume for volume in volumes if volume.area.boundary.dwithin(point, ROUTE_TOUCH_TOLERANCE_DEG)]
        allowed = levels[[any(v.min_fl <= fl <= v.max_fl for v in covering) for fl in levels]]
        return allowed if len(allowed) > 0 else levels

    def spawn_aircraft(
        self,
        possible_routes: list[Route],
        callsign: str,
        spawn_distance_behind_fix: float,
    ) -> tuple[TAircraft, Coordination, Coordination]:
        """
        Generate an Aircraft instance with parameters in the allowed range

        Parameters
            airspace: Airspace
            possible_routes: list[Route]
                choice of routes for this aircraft, with given starting fix
            callsign: str
                the callsign of the created aircraft
            spawn_distance_behind_fix: float
                how far behind the first fix to spawn
        """
        if len(self.airspace.sectors[self.sector_name].volumes) == 0:
            raise ValueError("Selected airspace has no Volumes.  Please choose another airspace.")

        route = self.rng.choice(np.asarray(possible_routes))
        first_fix = self.airspace.fixes.places[route.filed[0]]

        if self.volume_aware_flight_levels:
            entry_flight_levels, exit_flight_levels = self.route_flight_levels(route)
        else:
            entry_flight_levels = exit_flight_levels = self.airspace.sectors[self.sector_name].all_ifr_flight_levels(
                self.fl_limits
            )
        entry_flight_level = self.rng.choice(entry_flight_levels)
        exit_flight_level = self.rng.choice(exit_flight_levels)
        speed = self.rng.uniform(self.speed_range[0], self.speed_range[1])

        # Laterally offset the aircraft from their spawning point to minimise clashes
        # Use GeoHelper tool to get offset spawn positions
        gh = self.airspace.geo_helper
        # If aircraft is on route, no lateral offset from route centre line.
        if self.aircraft_on_route:
            updated_start_pos = Pos2D(lat=first_fix.lat, lon=first_fix.lon)
            on_route = True
        else:
            # Offset by a random amount, up to half the length of the nearest sector boundary line.
            # since GeoHelper.forward takes (x,y), give it longitude then latitude
            updated_start_pos = laterally_offset_start_point(
                airspace=self.airspace, route=route, offset_range=(0, self.max_lateral_offset(route)), rng=self.rng
            )
            on_route = False

        heading = first_fix.bearing_to(self.airspace.fixes.places[route.filed[1]])
        # Now offset the spawning point "backwards" from the starting fix
        # (where "backwards" is defined as 180 degrees from aircraft heading)
        # (Note that GeoHelper.forward expects and returns (lon,lat)).
        updated_start_pos = gh.forward(
            updated_start_pos.lon,
            updated_start_pos.lat,
            heading=(heading + 180.0) % 360,
            distance=spawn_distance_behind_fix,
        )
        # pos3d will have latitude then longitude.
        pos = Pos3D(lat=updated_start_pos[1], lon=updated_start_pos[0], fl=entry_flight_level)
        aircraft, coordination_entry, coordination_exit = CoordinationsManager.aircraft_with_coordinations(
            callsign=callsign,
            pos=pos,
            heading=heading,
            speed=speed,
            route=route,
            sector_name=self.sector_name,
            entry_fl=entry_flight_level,
            exit_fl=exit_flight_level,
            airspace=self.airspace,
            on_route=on_route,
            prev_sector="background",
            next_sector="background",
            typeof_aircraft=self.typeof_aircraft,
        )

        return aircraft, coordination_entry, coordination_exit

    def furthest_start_points(self) -> list[Pos2D]:
        """
        The start points spawn_aircraft can give that are furthest out on each route: max_lateral_offset to either
        side of its first fix, or on the fix if aircraft_on_route, for the starter aircraft, and those points moved
        spawn_distance_behind_fix back along the route, for the aircraft drawn in update. Every other start point is
        between these.

        Returns
        -------
        list[Pos2D]
        """
        gh = self.airspace.geo_helper
        start_points: list[Pos2D] = []
        for route in self.routes:
            first_fix = self.airspace.fixes.places[route.filed[0]]
            second_fix = self.airspace.fixes.places[route.filed[1]]
            # aircraft start up to max_lateral_offset to either side of the route, or on it if aircraft_on_route
            offset = 0.0 if self.aircraft_on_route else self.max_lateral_offset(route)
            # backwards along the route, as in spawn_aircraft: opposite to the heading from the first fix to the second
            backwards = (first_fix.bearing_to(second_fix) + 180.0) % 360
            # the points at the largest offset to either side, or the first fix twice if on route. Smaller offsets
            # are between these two, on the line joining them.
            for offset_heading in geometry.get_perpendicular_headings(first_fix, second_fix, gh):
                lon, lat = gh.forward(first_fix.lon, first_fix.lat, heading=offset_heading, distance=offset)
                # 0 for the starter aircraft, spawn_distance_behind_fix for the aircraft drawn in update
                for distance in (0.0, self.spawn_distance_behind_fix):
                    point_lon, point_lat = gh.forward(lon, lat, heading=backwards, distance=distance)
                    start_points.append(Pos2D(lat=point_lat, lon=point_lon))
        return start_points

    def add_starting_aircraft(self, event_handler: TEventHandler) -> TEventHandler:
        """
        Generate the aircraft that will be there at the start of the scenario and add them to Eventhandler

        Parameters
        ----------
        event_handler: TEventHandler
            newly created EventHandler instance

        Returns
        -------
        TEventHandler
            containing num_starter_aircraft aircraft and coordinations
        """

        # start off with a couple of aircraft from different fixes,
        # spawning in the first couple of seconds.
        current_aircraft = []

        for i in range(self.num_starter_aircraft):
            # only allow one starter aircraft per start_fix
            if i >= len(self.start_fixes):
                logger.info(f"Will only generate {len(self.start_fixes)} starter aircraft.")
                break
            start_point = self.start_fixes[i]
            possible_routes = [route for route in self.routes if route.filed[0] == start_point]
            callsign = f"AIR-0{self.next_callsign_number}"

            # spawn these aircraft on their starting fixes, rather than behind
            aircraft, entry_coord, exit_coord = self.spawn_aircraft(
                possible_routes, callsign=callsign, spawn_distance_behind_fix=0
            )
            start_time = pd.to_datetime(float(self.start_time + i), unit="s")
            aircraft.simulated = True
            # ensure coordinations are in the environment before the aircraft
            event_handler.add_coordination(start_time - timedelta(seconds=1), entry_coord)
            event_handler.add_coordination(start_time - timedelta(seconds=1), exit_coord)
            # add this aircraft to the EventHandler
            event_handler.add_aircraft(start_time, aircraft)
            # and to the list of current aircraft, to check for FL clashes
            current_aircraft.append((start_time, aircraft))
            self.next_callsign_number += 1
        return event_handler

    @override
    def create_event_handler(self) -> TEventHandler:
        """
        Generate Aircraft at random locations at regular intervals for the given Airspace.

        Returns
        ----------
        TEventHandler
            EventHandler instance for the chosen scenario
        """

        # create empty event handler
        event_handler = self.typeof_event_handler(
            ignore=self.event_handler_ignore_flags,
            typeof_aircraft=self.typeof_aircraft,
        )

        # add starter aircraft
        event_handler = self.add_starting_aircraft(event_handler)
        logger.debug(f"Added {len(event_handler.coordination_df)} aircraft and coordinations.")
        return event_handler

    def create_env_manager(
        self, log_filename: str | None = None, predictor: Predictor | None = None
    ) -> TEnvironmentManager:
        """
        Create event_manager for the given Airspace.

        Parameters
        ----------
        predictor: Predictor, optional
            Aircraft Trajectory prediction used to evolve Aircraft. If None, then SimplePredictor will be created.
        log_filename: str or None
            Name of file logs will be saved to. If None, defaults to datetime logger created.

        Returns
        ----------
        EnvironmentManager
            EnvironmentManager for Two Aircraft scenario
        """
        logger.info(
            """
===================================================================
Creating Infinite Scenario
===================================================================
        """
        )

        # create SimplePredictor if no Predictor passed
        if predictor is None:
            predictor = SimplePredictor(1.0, 2.0)

        # create event handler from the events list
        event_handler = self.create_event_handler()

        em = self.typeof_environment_manager(
            airspace=self.airspace,
            event_handler=event_handler,
            predictor=predictor,
            time=self.start_time,
            penumbra_fl=int(self.vertical_buffer_distance),
            penumbra_lat=self.lateral_buffer_distance,
            log_filename=log_filename,
        )
        # the environment manager removes aircraft outside its penumbra, so widen it to fit every start point. Those
        # between the furthest ones can bulge out by a fraction of a metre, which the margin covers.
        em.expand_penumbra_to_include(self.furthest_start_points(), margin_nmi=0.1)

        em.initialise_env_with_event_handler()

        return em

    @override
    def config(self) -> InfiniteScenarioManagerConfig:
        return InfiniteScenarioManagerConfig()

    @override
    def update(self, env_manager: TEnvironmentManager) -> TEnvironmentManager:
        """
        If enough time has passed, spawn another aircraft

        Parameters
        ----------
        env_manager: TEnvironmentManager
            environment manager instance to update
        """

        if self.outcomm_handler is not None:
            self.outcomm_handler.update(env_manager)

        # If total_time_seconds was specified, and we have gone beyond that,
        # return without spawning any aircraft.
        if self.total_time_seconds and env_manager.environment.time - self.start_time > self.total_time_seconds:
            return env_manager

        # Has enough time passed to increment the spawn rate?
        if self.spawn_rate_increment > 0 and self.current_spawn_rate < self.max_spawn_rate:
            time_since_last_rate_increase = env_manager.environment.time - self.last_spawn_rate_increase
            if time_since_last_rate_increase >= self.spawn_rate_increase_interval:
                self.current_spawn_rate = min(self.current_spawn_rate + self.spawn_rate_increment, self.max_spawn_rate)
                self.last_spawn_rate_increase = env_manager.environment.time

        # Has enough time passed to spawn a new aircraft?
        time_since_last_spawn = env_manager.environment.time - self.last_spawn_time
        if time_since_last_spawn < self.min_spawn_delta:
            return env_manager
        # Do a Poisson trial for each second since the last trials, to see how many aircraft to spawn.
        # Seconds within min_spawn_delta of the last spawn are drawn at the next update that can spawn.
        num_seconds = int(env_manager.environment.time - self.last_draw_time)
        self.last_draw_time += num_seconds
        num_to_spawn = 0
        for _ in range(num_seconds):
            num_to_spawn += self.rng.poisson(self.current_spawn_rate)

        for _ in range(num_to_spawn):
            spawn_time = env_manager.environment.time + 6
            next_callsign = f"AIR-{self.next_callsign_number:02d}"
            # aircraft spawned earlier, including in this update, that aren't in the environment yet
            waiting_aircraft = [ac for time, ac in self.waiting_aircraft if time > env_manager.environment.time]

            # spawn these aircraft behind their starting fixes
            safe_to_spawn = False
            attempt_count = 0
            while True:
                aircraft, entry_coord, exit_coord = self.spawn_aircraft(
                    self.routes, callsign=next_callsign, spawn_distance_behind_fix=self.spawn_distance_behind_fix
                )
                safe_to_spawn = check_safe_to_spawn(
                    aircraft, env_manager.environment, self.spawn_distance_threshold, waiting_aircraft
                )
                attempt_count += 1
                if safe_to_spawn or attempt_count > self.max_spawn_attempts:
                    break
            # if we couldn't find a safe way in max_spawn_attempts tries, just continue.
            if not safe_to_spawn:
                continue
            self.waiting_aircraft.append((spawn_time, aircraft))
            self.next_callsign_number += 1
            self.last_spawn_time = spawn_time

            aircraft.simulated = True

            spawn_time = pd.to_datetime(float(spawn_time), unit="s")

            # ensure coordinations are in the environment before the aircraft
            env_manager.event_handler.add_coordination(spawn_time - timedelta(seconds=1), entry_coord)
            env_manager.event_handler.add_coordination(spawn_time - timedelta(seconds=1), exit_coord)
            env_manager.event_handler.add_aircraft(spawn_time, aircraft)

        self.waiting_aircraft = [ac for ac in self.waiting_aircraft if env_manager.environment.time < ac[0]]

        return env_manager

    @classmethod
    def setup(
        cls,
        scenario_name: str,
        use_wind: bool = True,
        use_forecast: bool = True,
        predictor: Predictor | None = None,
        attach_context_to_logger: bool = True,
        save_log_to_file: bool = True,
        log_filename: str | None = None,
        save_csv: bool = True,
        autosave_interval: timedelta | None = timedelta(minutes=5),
        save_chunk_interval: timedelta | None = None,
        random_seed: int | None = None,
        num_starter_aircraft: int = 2,
        initial_spawn_rate: float = 0.03,
        spawn_rate_increment: float = 0,
        spawn_rate_increase_interval: float = 300.0,
        max_spawn_rate: float = 0.1,
        total_time_seconds: float | None = None,
        speed_range: tuple[float, float] | None = None,
        spawn_distance_threshold: float = 10.0,
        spawn_distance_behind_fix: float = 10.0,
        max_spawn_attempts: int = 10,
        min_spawn_delta: float = 6.0,
        automatic_outcomm: bool = True,
        aircraft_on_route: bool = False,
        vertical_buffer_distance: float | int = 500,
        lateral_buffer_distance: float | int = 20,
        fl_limits: tuple[int, int] = (50, 400),
        volume_aware_flight_levels: bool = True,
        typeof_airspace_loader: type[TAirspaceLoader] = AirspaceLoader,
        typeof_environment_manager: type[TEnvironmentManager] = EnvironmentManager,
        typeof_event_handler: type[TEventHandler] = EventHandler,
        typeof_aircraft: type[TAircraft] = Aircraft,
        typeof_event_logger: type[TEventLogger] = EventLogger,
        typeof_simulator: type[TSimulator] = Simulator,
    ) -> TSimulator:
        """Setup artificial scenarios based on scenario name.

        Parameters
        ----------
        scenario_name: str
            The scenario name
        use_wind: bool
            Whether the wind, if available, is present in the scenario. Defaults to True.
        use_forecast: bool
            Whether the forecasted wind, if available, is present in the scenario. Defaults to True.
        predictor: Predictor, optional
            The Predictor to use for the simulation. If None the default predictor for the
            scenario type will be used.
        attach_context_to_logger: bool
            Adds the scenario name and scenario category as context to the active logger. This should be set to False if
            you are initialising multiple simulator classes in the same logger as then the context will be meaningless.
            Defaults to True.
        log_filename: str, optional
            The name of the log directory. If None, then {category}_{scenario_name}_{the_datetime} is used.
        save_log_to_file: bool
            The runtime debug log will be saved to file on exit if True. Defaults to True.
        save_csv: bool
            The log will be saved with csv files. Defaults to True.
        autosave_interval: timedelta | None
            The simtime interval for autosave. If None, autosave is disabled. Defaults to 5 minutes.
        save_chunk_interval: timedelta | None
            The simtime interval for chunking the log save. If None, chunking is disabled. Defaults to None.
        random_seed: int
            If specified, set the random seed for the generator
        num_starter_aircraft: int
            Number of aircraft to spawn at the start of the scenario
        initial_spawn_rate: float
            Average frequency (in Hz) of spawning new aircraft
        spawn_rate_increment: float
            Spawn rate will change by this number at set intervals
        spawn_rate_increase_interval: float
            Time in seconds between spawn rate increases. Defaults to 300.0.
        max_spawn_rate: float
            Spawn rate cannot exceed this value
        total_time_seconds: float | None
            Optionally specify the total time in seconds, after which no new aircraft.
        speed_range: tuple[float, float]
            Optional, if not set, aircraft speeds are set between 350 and 450 knots.
        spawn_distance_threshold: float
            Minimum lateral distance in nautical miles between a new aircraft and any aircraft with overlapping level
            range, when it spawns and for the next 5 minutes if neither starts a turn or changes speed.
        spawn_distance_behind_fix: float
            Distance behind starting fix that an aircraft will spawn
        max_spawn_attempts: int
            How many times to try and randomly spawn an aircraft that doesn't clash with existing aircraft
        min_spawn_delta: float
            Minimum allowed time (in seconds) between spawns.  Default is 6.0.
        automatic_outcomm: bool
            Specify if the scenario manager should automatically outcomm aircraft which leave the sector meeting exit
            coordination. Defaults to True
        aircraft_on_route: bool
            If True, spawned aircraft will not be laterally displaced from their starting fix,
            and will have "on_route" set to True.  Default is False.
        vertical_buffer_distance: int or float, default is 500
            Distance to expand airspace vertical boundary by, in units of FL
        lateral_buffer_distance: int or float, default is 20
            Minimum distance to expand airspace lateral boundary by, in units of NMI. Widened to fit the aircraft's
            start points if they are further out.
        use_wind: bool
            Whether the wind, if available, is present in the scenario. Defaults to True.
        use_forecast: bool
            Whether the forecasted wind, if available, is present in the scenario. Defaults to True.
        autosave: bool
            The scenario will autosave every 5 minutes if True. Defaults to True.
        attach_context_to_logger: bool
            Adds the scenario name and scenario category as context to the active logger. This should be set to False if
            you are initialising multiple simulator classes in the same logger as then the context will be meaningless.
            Defaults to True.
        save_log_to_file: bool
            The log will be saved to file on exit if True. Defaults to True.
        log_filename: str, optional
            The name of the log directory. If None, then {category}_{scenario_name}_{the_datetime} is used.
        predictor: Predictor, optional
            The Predictor to use for the simulation. If None the default predictor for the
            scenario type will be used.
        fl_limits: tuple[int, int], optional
            The min, max FL at which aircraft can spawn. Default is (50, 400).
            Note that the airspace itself may have more restrictive limits.
        volume_aware_flight_levels: bool, optional
            Whether entry and exit flight levels are drawn from the levels allowed by the Volumes where each Route
            enters and leaves the Sector. Default is True. See the constructor.
        typeof_airspace_loader: type[AirspaceLoader], optional
            If we want to use a derived class of airspace loader, specify here.
        typeof_environment_manager: type[EnvironmentManager], optional
            If we want to use a derived class of env manager, specify here.
        typeof_aircraft: type[Aircraft], optional
            If we want to use a derived class for the aircraft class, specify here.
        typeof_event_logger: type[EventLogger], optional
            If we want to use a derived class for the event logger, specify here.
        typeof_event_handler: type[EventHandler], optional
            If we want to use a derived class for the Event Handler, specify here.
        typeof_simulator: type[Simulator], optional
            If we want to use a derived class for the Simulator, specify here.

        Returns
        -------
        Simulator
            A fully configured simulator instance
        """

        airspace, routes, sector_name = typeof_airspace_loader.load(scenario_name)
        sim = cls(
            airspace=airspace,
            routes=routes,
            sector_name=sector_name,
            random_seed=random_seed,
            num_starter_aircraft=num_starter_aircraft,
            initial_spawn_rate=initial_spawn_rate,
            spawn_rate_increment=spawn_rate_increment,
            max_spawn_rate=max_spawn_rate,
            spawn_rate_increase_interval=spawn_rate_increase_interval,
            spawn_distance_behind_fix=spawn_distance_behind_fix,
            max_spawn_attempts=max_spawn_attempts,
            min_spawn_delta=min_spawn_delta,
            automatic_outcomm=automatic_outcomm,
            aircraft_on_route=aircraft_on_route,
            total_time_seconds=total_time_seconds,
            speed_range=speed_range,
            spawn_distance_threshold=spawn_distance_threshold,
            vertical_buffer_distance=vertical_buffer_distance,
            lateral_buffer_distance=lateral_buffer_distance,
            fl_limits=fl_limits,
            volume_aware_flight_levels=volume_aware_flight_levels,
            typeof_aircraft=typeof_aircraft,
            typeof_event_logger=typeof_event_logger,
            typeof_event_handler=typeof_event_handler,
            typeof_environment_manager=typeof_environment_manager,
        ).to_simulator(
            typeof_simulator=typeof_simulator,
            scenario_name=scenario_name,
            category="Infinite",
            use_wind=use_wind,
            use_forecast=use_forecast,
            predictor=predictor,
            attach_context_to_logger=attach_context_to_logger,
            save_log_to_file=save_log_to_file,
            log_filename=log_filename,
            save_csv=save_csv,
            autosave_interval=autosave_interval,
            save_chunk_interval=save_chunk_interval,
        )

        # if needed, fast-forward to the first aircraft entry time, ensuring that it is
        # a multiple of the evolve time-step
        first_entry_time = sim.manager.event_handler.radar_df.index.min().replace(tzinfo=UTC).timestamp()

        time_step = 6.0

        # if the first time is a multiple of the time step, evolve one extra step.
        # note that 0 % anything == 0 (except 0!), so this accounts for the case where the first entry time is 0
        if first_entry_time % time_step == 0:
            evolve_time = first_entry_time + time_step

        # otherwise, evolve to the smallest multiple of time_step that is higher than the entry time
        else:
            evolve_time = ((first_entry_time // time_step) + 1) * time_step

        sim.manager.evolve(evolve_time)

        return sim

    def to_simulator(
        self,
        category: str | None = None,
        scenario_name: str | None = None,
        use_wind: bool = True,
        use_forecast: bool = True,
        predictor: Predictor | None = None,
        attach_context_to_logger: bool = True,
        save_log_to_file: bool = True,
        log_filename: str | None = None,
        save_csv: bool = True,
        autosave_interval: timedelta | None = timedelta(minutes=5),
        save_chunk_interval: timedelta | None = None,
        typeof_simulator: type[TSimulator] = Simulator,
    ) -> TSimulator:
        """
        Create a Simulator instance for scenarios with infinitely spawning aircraft.

        Parameters
        ----------
        category : str | None, optional
            Category of the simulation. Default is None.
        scenario_name : str | None, optional
                    Name of the scenario. Default is None.
        use_wind: bool
            Whether the wind, if available, is present in the scenario. Defaults to True.
        use_forecast: bool
            Whether the forecasted wind, if available, is present in the scenario. Defaults to True.
        predictor: Predictor, optional
            The Predictor to use for the simulation. If None the default predictor for the
            scenario type will be used.
        attach_context_to_logger: bool
            Adds the scenario name and scenario category as context to the active logger. This should be set to False if
            you are initialising multiple simulator classes in the same logger as then the context will be meaningless.
            Defaults to True.
        log_filename: str, optional
            The name of the log directory. If None, then {category}_{scenario_name}_{the_datetime} is used.
        save_log_to_file: bool
            The runtime debug log will be saved to file on exit if True. Defaults to True.
        save_csv: bool
            The log will be saved with csv files. Defaults to True.
        autosave_interval: timedelta | None
            The simtime interval for autosave. If None, autosave is disabled. Defaults to 5 minutes.
        save_chunk_interval: timedelta | None
            The simtime interval for chunking the log save. If None, chunking is disabled. Defaults to None.
        typeof_simulator: type[TSimulator], optional
            If we want to use a derived class of simulator, specify here.

        Returns
        -------
        Simulator
            A fully configured simulator instance
        """

        if log_filename is None:
            the_datetime_formatted = datetime.now().strftime("%Y_%m_%d__%H_%M_%S")
            # Windows can't handle ':' character in file-paths
            sanitised_name = scenario_name.replace(":", "_") if scenario_name is not None else None
            log_filename = f"{category}_{sanitised_name}_{the_datetime_formatted}"

        env_manager = self.create_env_manager(log_filename=log_filename, predictor=predictor)

        return typeof_simulator(
            scenario_manager=self,
            env_manager=env_manager,
            projection_centre=self.projection_centre,
            category=category if category is not None else "Infinite",
            scenario_name=scenario_name,
            use_wind=use_wind,
            use_forecast=use_forecast,
            predictor=predictor,
            attach_context_to_logger=attach_context_to_logger,
            save_log_to_file=save_log_to_file,
            log_filename=log_filename,
            save_csv=save_csv,
            autosave_interval=autosave_interval,
            save_chunk_interval=save_chunk_interval,
        )


def check_safe_to_spawn(
    new_ac: TAircraft,
    env: Environment,
    spawn_distance_threshold: float = 10.0,
    waiting_aircraft: Iterable[Aircraft] = (),
) -> bool:
    """
    Check if it is safe to spawn a new aircraft given existing aircraft in the environment, and aircraft waiting to be
    added to it.

    Safe = no existing or waiting aircraft with level range overlap are within `spawn_distance_threshold` laterally, now
    or in the next 5 minutes if neither aircraft starts a turn or changes speed

    Parameters
    ----------
    new_ac: Aircraft
        The new aircraft to be spawned.
    env: Environment
        The existing environment.
    spawn_distance_threshold: float
        Minimum lateral distance in nautical miles. Defaults to 10.
    waiting_aircraft: Iterable[Aircraft]
        Aircraft that have been spawned but are not in the environment yet. Defaults to none.

    Returns
    -------
    bool
        True if it is safe to spawn the new aircraft, False otherwise.
    """
    new_ac_afl = new_ac.fl
    new_ac_sfl = new_ac.selected_fl

    new_ac_fl_range = __get_level_range_rounded_to_nearest_10(new_ac_afl, new_ac_sfl)
    for existing_ac in itertools.chain(env.aircraft.values(), waiting_aircraft):
        existing_ac_afl = existing_ac.fl
        existing_ac_sfl = existing_ac.selected_fl

        existing_ac_fl_range = __get_level_range_rounded_to_nearest_10(existing_ac_afl, existing_ac_sfl)

        level_overlap = min(new_ac_fl_range) <= max(existing_ac_fl_range) and min(existing_ac_fl_range) <= max(
            new_ac_fl_range
        )
        if not level_overlap:
            continue

        # compare the two every 10 seconds for the next 5 minutes, with any turn the existing aircraft is in completed
        old_pos2d, old_speed, old_heading = existing_ac.pos2d(), existing_ac.speed_tas, existing_ac.heading
        if existing_ac.heading_changing_to is not None:
            old_heading = existing_ac.heading_changing_to
        new_pos2d, new_speed, new_heading = new_ac.pos2d(), new_ac.speed_tas, new_ac.heading
        if not old_speed or not new_speed:
            raise ValueError(f"{existing_ac.callsign} and {new_ac.callsign} must both have a speed")

        for hrs in np.linspace(0, 5 / 60, 31):
            old_future = old_pos2d.forward(old_speed * hrs, old_heading)
            new_future = new_pos2d.forward(new_speed * hrs, new_heading)
            if old_future.distance(new_future) < spawn_distance_threshold:
                return False

    return True


def __get_level_range_rounded_to_nearest_10(afl: float, sfl: float, xfl: float | None = None) -> tuple[int, int]:
    """
    Get the flight level range encompassing actual, selected and exit FLs for an aircraft.

    Parameters
    ----------
    afl: float
        The actual flight level.
    sfl: float
        The selected flight level.
    xfl: float | None
        Optional, exit flight level, defaults to None.

    Returns
    -------
    tuple[int, int]
        The flight level range rounded to the nearest 10.
    """
    if xfl:
        fl_min = min(afl, sfl, xfl)
        fl_max = max(afl, sfl, xfl)
    else:
        fl_min = min(afl, sfl)
        fl_max = max(afl, sfl)
    # levels carry rounding error after a climb or descent
    return math.floor(round(fl_min, 3) / 10) * 10, math.ceil(round(fl_max, 3) / 10) * 10
