from __future__ import annotations

import functools
from math import ceil, floor

from typing_extensions import override

from bluebird_dt.core import Aircraft, Fixes, FlightState, Pos4D
from bluebird_dt.core.wind import WindField
from bluebird_dt.logger import logger
from bluebird_dt.predictor import level_by
from bluebird_dt.predictor.predictor import Predictor
from bluebird_dt.utility.convert import (
    FL_TO_FT,
    FL_TO_M,
    FT_TO_FL,
    KT_TO_MPS,
    MPS_TO_KT,
    cas_to_tas,
    mach_cas_trans_altitude,
    mach_to_tas,
)
from bluebird_dt.utility.paths import (
    AIRCRAFT_WEIGHT_MAPPING_FILE,
    SIMPLE_PERFORMANCE_PROFILE_FILE,
    SIMPLE_PERFORMANCE_UNCERTAINTY_FILE,
)
from bluebird_dt.utility.performance import (
    apply_lateral_speed_uncertainty,
    cas_and_mach_from_table,
    get_performance_table,
    get_performance_uncertainty_table,
    lateral_speed_keys,
    lateral_speed_offset,
    rocd_from_table,
)

DESCEND_LEVEL_BY_KINDS = ("descend_when_ready,level_by_fix", "descend_now,level_by_fix")
EXPECT_LEVEL_BY_KINDS = ("expect_level_by_fix,climb", "expect_level_by_fix,descend")

# Expect level by fix parameters
LEVEL_BY_FIX_AIM_NMI = 1.0  # Distance [nmi] before the level by point to aim to reach the expected flight level
EXPECT_MIN_ROD = 500.0  # Minimum fixed rate of descent [ft/min]
# Factor applied to the nominal table rate for an expedited climb or descent. The Linear performance tables have no
# max_roc / max_rod columns (unlike the ACE tables), so this stands in for them.
EXPEDITE_FACTOR = 1.5


class LinearPredictor(Predictor):
    """
    Evolves Aircraft with constant speed and vertical speed along their heading. A turn model can be turned on or off,
    and two speed modelling modes can be used.
    """

    def __init__(
        self,
        dt: float,
        fix_proximity_threshold: float,
        fixes: Fixes | None = None,
        aircraft_mapping_path: str = AIRCRAFT_WEIGHT_MAPPING_FILE,
        performance_profile_data_path: str | None = SIMPLE_PERFORMANCE_PROFILE_FILE,
        performance_uncertainty_data_path: str | None = SIMPLE_PERFORMANCE_UNCERTAINTY_FILE,
        use_turn_model: bool = True,
        use_cas_as_tas: bool = False,
    ):
        """
        Construct a new instance.

        Parameters
        ----------
        dt: float
            The internal step time of the predictor. The time taken between each control point within the returned
            Trajectory is dt.
        fix_proximity_threshold: float
            When an Aircraft is <= fix_proximity_threshold distance from the next Fix on its Route, the Fix is
            considered to have been passed.
            The next target Fix on Route for the Aircraft is then updated.
        fixes: Fixes | None
            Fixes from the airspace that aircraft are flying in
        aircraft_mapping_path: str, optional
            The path to aircraft type synonym data file if supplied or a fallback aircraft weight mapping file
        performance_profile_data_path: str
            The path to speed profile data file
        performance_uncertainty_data_path: str
            The path to speed uncertainty data file
        use_turn_model: boolean, default True
            Flag indicating whether turn model is in use or not. If True, a default rate of turn is used.
        use_cas_as_tas: boolean, default False
            Flag indicating whether calibrated airspeed (CAS) values are used directly as the true airspeed (TAS)
            values, with no conversion. Mach actions are ignored, and speed tables are not used, apart from finding
            an initial cas value if not specified. If False, correct speed modelling is used.
        """

        super().__init__(dt, fix_proximity_threshold, fixes, aircraft_mapping_path=aircraft_mapping_path)

        # Maximum allowed internal Euler integration step in seconds
        self.internal_step_max = 1.0

        # Set turn model and speed modelling flag values
        self.use_turn_model = use_turn_model
        self.use_cas_as_tas = use_cas_as_tas

        # Load performance data
        self.performance_data = get_performance_table(path=performance_profile_data_path)
        self.uncertainty_data = get_performance_uncertainty_table(path=performance_uncertainty_data_path)

        # Slow descent rate for use with descend_now,level_by_fix actions
        self.slow_descent_rate = -1000.0

    @override
    def _predict(
        self,
        aircraft: Aircraft,
        time_evolve: float,
        environment_time: float = 0.0,
        wind_field: WindField | None = None,
    ) -> tuple[list[Pos4D], Aircraft]:
        """
        Calculate the trajectory of an aircraft over time_evolve time and evolve the aircraft to the last point in
        the trajectory.

        This is used in two different ways:
        (1) to evolve the aircraft by moving it to the last point in the predicted trajectory.
            In this case time_evolve is normally the radar period.
        (2) to predict a longer trajectory for use by agents, conflict detection etc.
            In this case time_evolve is normally several minutes.

        Parameters
        ----------
        aircraft: Aircraft
            The aircraft to calculate a trajectory for
        time_evolve: float
            The duration [sec] for which to calculate the trajectory and evolve the aircraft
        environment_time: float, optional
            Current time in the environment in seconds (Posix/UNIX)
        wind_field: WindField | None, optional
            The current wind field

        Returns
        -------
        Trajectory
            The predicted trajectory
        Aircraft
            The aircraft evolved to the last point in the predicted trajectory
        """

        # Evolve Aircraft
        control_points: list[Pos4D] = []
        time = 0.0

        # Create an array of step sizes to use for this trajectory.
        # Normally time_evolve is a multiple of dt, so the step sizes are dt, but this may not be the case if
        # the aircraft has just been added. In this case, take a smaller step first, so the remaining steps are dt.
        steps = [time_evolve % self.dt] + [self.dt] * floor(time_evolve / self.dt)

        for step in [s for s in steps if s > 0.0]:
            # Divide the internal trajectory time step into a series of Euler integration steps if turn model is used.
            if self.use_turn_model is True:
                num_int_steps = ceil(step / self.internal_step_max)
                time_evolve_int = step / num_int_steps

                for _ in range(int(num_int_steps)):
                    self.update_aircraft_state(aircraft, time_evolve_int, wind_field=wind_field)
            else:
                self.update_aircraft_state(aircraft, step, wind_field=wind_field)

            time += step

            cp = Pos4D(lat=aircraft.lat, lon=aircraft.lon, fl=aircraft.fl, time=environment_time + time)
            control_points.append(cp)

        return control_points, aircraft

    def update_aircraft_state(self, aircraft: Aircraft, time_evolve: float, wind_field: WindField | None):
        """
        Update aircraft state over the period time_evolve. Currently this includes updating the aircraft speeds,
        heading, and flight level.

        Parameters
        ----------
        aircraft: Aircraft
            the aircraft to update
        time_evolve: float
            Amount of time [sec] to evolve the Aircraft for
        wind_field: WindField
            The wind field to use to find ground speed and ground track angle from the true airspeed and heading
        """

        self.update_speeds(aircraft, wind_field)
        self.update_position(aircraft, time_evolve, wind_field, use_turn_model=self.use_turn_model)
        self.update_flight_level(aircraft, time_evolve)

    def update_speeds(self, aircraft: Aircraft, wind_field: WindField | None):
        """
        Update Aircraft (total and vertical) speeds, with consideration of the flag "use_cas_as_tas". When this
        flag is False, the default horizontal speed behaviour is used, with cleared_cas, cleared_mach, and speed tables
        considered. When True, the horizontal TAS is set to the cleared_cas value.

        Parameters
        ----------
        aircraft: Aircraft
            An Aircraft
        wind_field: Wind_Field
            Wind field aircraft is flying through
        """

        if self.use_cas_as_tas:
            self.update_total_speeds_cas_is_tas(aircraft)
        else:
            self.update_total_speeds(aircraft)

        # Update vertical speeds
        self.update_vertical_speeds(aircraft)

        # Update ground speed related attributes
        self.update_ground_speed(aircraft, wind_field)

    def update_total_speeds(self, aircraft: Aircraft):
        """
        Updates total speeds of a selected aircraft with full use of cleared CAS and cleared Mach values. This
        method is called when the flag "use_cas_as_tas" is False, and is the default behaviour.

        Parameters
        ----------
        aircraft: Aircraft
            A selected aircraft for which to change the horizontal speeds.
        """

        # Get aircraft CAS and Mach speeds
        cas_KT, mach = self.get_aircraft_cas_mach_speeds(aircraft)

        # Determine aircraft location relative to Mach/CAS transition altitude
        is_below_transition = self.is_aircraft_below_transition(aircraft)

        if is_below_transition or mach is None:
            # If below transition, aircraft is flying on cleared_cas
            tas_KT = cas_to_tas(aircraft.fl, cas_KT * KT_TO_MPS, self.delta_T) * MPS_TO_KT
        else:
            # If above transition, aircraft is flying on cleared_mach
            tas_KT = mach_to_tas(aircraft.fl, mach, self.delta_T) * MPS_TO_KT

        # Set the aircraft TAS
        aircraft.speed_tas = tas_KT

    def update_total_speeds_cas_is_tas(self, aircraft: Aircraft):
        """
        Updates total speeds of a selected aircraft by writing the selected_instructions.cas value directly to the true
        airspeed (speed_tas) value. Mach values are ignored. This method is called when the flag "use_cas_as_tas" is set
        to True. If selected_instructions.cas is None, CAS is read from speed profile tables.

        Parameters
        ----------
        aircraft: Aircraft
            A selected aircraft for which to change the horizontal speeds.
        """

        cas = aircraft.selected_instructions.cas
        if cas is None:
            raise ValueError("Aircraft.selected_instructions.cas must be set to use cas_is_tas speed modelling.")

        aircraft.speed_tas = cas

    @functools.lru_cache
    def _get_performance_profile(self, key: str | None) -> dict[str, list[float | None] | float]:
        if not self.performance_data:
            raise ValueError("Missing performance data in Linear Predictor")
        # key will be a weight category in the simple case or an aircraft type if full
        # performance data has been supplied
        if key not in self.performance_data:
            if "DEFAULT" not in self.synonym_data:
                raise ValueError(f"Missing key of {key} in Linear Predictor performance data")
            return self.performance_data[self.synonym_data["DEFAULT"]]
        return self.performance_data[key]

    @functools.lru_cache
    def _get_performance_uncertainty(self, key: str | None) -> dict[str, dict[str, float]] | None:
        if not self.uncertainty_data:
            raise ValueError("Missing uncertainty data in Linear Predictor")
        # key will be a weight category in the simple case or an aircraft type if full
        # performance data has been supplied
        if key not in self.uncertainty_data:
            if "DEFAULT" not in self.synonym_data:
                raise ValueError(f"Missing key of {key} in Linear Predictor uncertainty data")
            return self.uncertainty_data[self.synonym_data["DEFAULT"]]
        return self.uncertainty_data[key]

    @functools.lru_cache
    def _get_aircraft_lookup_key(self, aircraft_type: str) -> str | None:
        if aircraft_type not in self.synonym_data:
            if "DEFAULT" not in self.synonym_data:
                raise ValueError(f"Aircraft type {aircraft_type} not found in aircraft_mapping data")
            return self.synonym_data["DEFAULT"]

        return self.synonym_data.get(aircraft_type)

    def get_aircraft_cas_mach_speeds(self, aircraft: Aircraft) -> tuple[float, float | None]:
        """
        Gets the Aircraft CAS and Mach speeds, considering their selected speeds. The possible CAS and Mach speeds are
        equivalent to the selected_instructions.cas and selected_instructions.mach speeds if not None, or read from
        BADA speed profile tables if they are None.

        Parameters
        ----------
        aircraft: Aircraft
            A selected aircraft

        Returns
        ----------
        cas: float
            The aircraft CAS value, in knots
        mach: float | None
            The aircraft Mach value, dimensionless. If unavailable from performance tables, None is returned.
        """

        cas = aircraft.selected_instructions.cas
        mach = aircraft.selected_instructions.mach

        # Only consult the speed tables (a single lookup covers both speeds) if either is unset.
        if cas is None or mach is None:
            table_cas, table_mach = self.speed_from_tables(aircraft)
            if cas is None:
                cas = table_cas
            if mach is None:
                mach = table_mach

        return cas, mach

    def update_vertical_speeds(self, aircraft: Aircraft):
        """
        This method updates the aircraft vertical speed, whilst considering the cleared vertical speed of the aircraft
        and the speed tables values.

        Parameters
        ----------
        aircraft: Aircraft
            A selected aircraft
        """

        if aircraft.selected_instructions.vertical_speed is None:
            vertical_speed = self.vertical_speed_from_tables(aircraft)

        else:
            selected_vertical_speed = aircraft.selected_instructions.vertical_speed
            flight_state = aircraft.flight_state
            if flight_state is FlightState.DESCEND:
                vertical_speed = -1.0 * abs(selected_vertical_speed)
            elif flight_state is FlightState.CLIMB:
                vertical_speed = abs(selected_vertical_speed)
            else:
                vertical_speed = 0.0

        aircraft.vertical_speed = vertical_speed

    def is_aircraft_below_transition(self, aircraft: Aircraft) -> bool:
        """
        Given an Aircraft flying at a CAS or a Mach, determine whether the aircraft is flying above or below the
        Mach/CAS transition altitude. This determines the speed regime for the aircraft.

        To calculate the transition altitude, we need to find cas_trans and mach_trans. These are equal to the cleared
        values if set (i.e. not None). Otherwise (i.e. when None), cas_trans and mach_trans are found from the speed
        tables for the aircraft's current flight phase as the max cas value, and the max mach value respectively, with
        the aircraft's speed uncertainty offset applied so the transition altitude is consistent with the
        (uncertainty-perturbed) speeds the aircraft actually flies. Cleared values are exact commanded speeds, so no
        uncertainty is applied to them.

        A vertical distance is used to calculate the is_below_transition boolean. If this transition_delta is negative,
        the aircraft is flying below the Mach/CAS transition altitude, and True is returned. If positive, the aircraft
        is above the Mach/CAS transition altitude and False is returned.

        Parameters
        ----------
        aircraft: Aircraft
            A selected aircraft

        Returns
        ----------
        is_below_transition: bool
            Boolean indicating whether Aircraft is flying below transition (True) or above transition (False)
        """
        ac_lookup_key = self._get_aircraft_lookup_key(aircraft.aircraft_type)
        performance_table = self._get_performance_profile(ac_lookup_key)
        speed_uncertainty = self._get_performance_uncertainty(ac_lookup_key)

        # Use the speed schedule for the aircraft's current flight phase, so the transition altitude is consistent
        # with the speeds it is actually flying.
        cas_key, mach_key = lateral_speed_keys(aircraft.flight_state)
        ranks = aircraft.percentile_rank_dict

        if aircraft.selected_instructions.cas is None:
            cas_values = [value for value in performance_table[cas_key] if value is not None]
            if not cas_values:
                return False  # no CAS schedule — aircraft always uses Mach
            cas_trans = max(cas_values)
            cas_trans += lateral_speed_offset(speed_uncertainty, cas_key, ranks.get(cas_key))
        else:
            cas_trans = aircraft.selected_instructions.cas

        if aircraft.selected_instructions.mach is None:
            mach_values = [value for value in (performance_table.get(mach_key) or []) if value is not None]
            if not mach_values:
                return True  # no Mach schedule — aircraft always uses CAS
            mach_trans = max(mach_values)
            mach_trans += lateral_speed_offset(speed_uncertainty, mach_key, ranks.get(mach_key))
        else:
            mach_trans = aircraft.selected_instructions.mach

        mach_cas_transition_altitude = mach_cas_trans_altitude(mach_trans, cas_trans * KT_TO_MPS, delta_T=self.delta_T)
        current_altitude_Hp = aircraft.fl * FL_TO_M
        transition_delta = current_altitude_Hp - mach_cas_transition_altitude
        return transition_delta < 0

    def speed_from_tables(self, aircraft: Aircraft) -> tuple[float, float | None]:
        """
        Returns the predicted aircraft CAS and mach number using linear interpolation of the CAS table data, with
        the aircraft's speed uncertainty offset applied.

        Parameters
        ----------
        aircraft: Aircraft
            A selected aircraft

        Returns
        -------
        Tuple:
            Tuple of CAS (in knots) and Mach number. Mach may be None if unavailable in the speed profile.
        """

        ac_lookup_key = self._get_aircraft_lookup_key(aircraft.aircraft_type)
        performance_profile = self._get_performance_profile(ac_lookup_key)
        speed_uncertainty = self._get_performance_uncertainty(ac_lookup_key)

        cas, mach = cas_and_mach_from_table(performance_profile, aircraft.fl, aircraft.flight_state)

        return apply_lateral_speed_uncertainty(
            cas, mach, speed_uncertainty, aircraft.percentile_rank_dict, aircraft.flight_state
        )

    def vertical_speed_from_tables(self, aircraft: Aircraft) -> float:
        """
        Return the predicted aircraft vertical speed using linear interpolation on the ROCD table data

        Parameters
        ----------
        aircraft: Aircraft
            A selected aircraft

        Returns
        -------
        Float:
            The predicted vertical speed (in feet per minute)
        """

        ac_lookup_key = self._get_aircraft_lookup_key(aircraft.aircraft_type)
        performance_profile = self._get_performance_profile(ac_lookup_key)
        performance_uncertainty = self._get_performance_uncertainty(ac_lookup_key)

        return rocd_from_table(
            performance_profile,
            performance_uncertainty,
            aircraft.percentile_rank_dict,
            aircraft.fl,
            aircraft.flight_state,
        )

    def update_flight_level(self, aircraft: Aircraft, time_evolve: float):
        """
        Move Aircraft vertically and update its flight level.

        Parameters
        ----------
        aircraft: Aircraft
            An aircraft
        time_evolve: float
            Amount of time [sec] to evolve the Aircraft for
        """

        # if we do not need to change the aircraft's FL, finish.
        if aircraft.fl == aircraft.selected_fl:
            return

        action = aircraft.selected_instructions.vertical_action

        # Deal with expect level by fix actions
        if action is not None and action.kind in EXPECT_LEVEL_BY_KINDS:
            if self.fixes is None:
                logger.warning(
                    "As fixes=None, the predictor cannot perform the 'expect_level_by_fix' action.",
                    stacklevel=2,
                )
                return
            self.update_expect_level_by(aircraft)

        # Any other vertical clearance supersedes an earlier expect level by, so its cached profile must not be reused
        elif aircraft.predictor_params.get("level_by_clearance") is not None:
            aircraft.predictor_params["level_by_clearance"] = None

        # Deal with descend level_by_fix actions
        if (
            action is not None
            and action.kind in DESCEND_LEVEL_BY_KINDS
            and not aircraft.predictor_params.get("descending_to_level_by_point")
        ):
            if self.fixes is None:
                logger.warning(
                    "As fixes=None, the predictor cannot perform the 'level_by_fix' action.",
                    stacklevel=2,
                )
                return

            assert isinstance(action.value, tuple)
            # Use abeam fix in all cases - this reduces to distance to the fix if the aircraft is travelling towards it.
            distance_to_abeam_fix = aircraft.distance_to_abeam(self.fixes.places[action.value[1]], radius=20.0)
            # If the aircraft isn't passing within 20nm of the fix on its current ground track, distance_to_abeam
            # returns None. In this case, use the distance to the fix instead, as a rough estimate. When the
            # aircraft turns more towards the fix, distance_to_abeam will start returning a valid value.
            if distance_to_abeam_fix is None:
                distance_to_abeam_fix = aircraft.distance(self.fixes.places[action.value[1]])

            distance_for_fl_change = self.distance_for_fl_change(aircraft)

            if distance_for_fl_change is not None:
                # Add a buffer as distance_for_fl_change takes no account of varying descent rate and ground speed.
                BUFFER = 2.5  # Enough to achieve the level_by_fix condition in the unit tests.

                # Start descending at normal rate if needed.
                if distance_to_abeam_fix <= distance_for_fl_change + BUFFER:
                    aircraft.predictor_params["descending_to_level_by_point"] = True

                else:
                    if action.kind == "descend_when_ready,level_by_fix":
                        return
                    if action.kind == "descend_now,level_by_fix":
                        aircraft.vertical_speed = self.slow_descent_rate
                    else:
                        raise ValueError(f"Unknown level_by action kind: {action.kind}")

        # Descend or climb aircraft.
        # note that the vertical speed should already have the correct sign for
        # climbing/descending from update_speeds(...)
        fl_change = time_evolve * (aircraft.vertical_speed * FT_TO_FL) / 60

        # if the amount of fl change required is less than the amount to be carried
        # out this time_evolve, then snap to the cleared flight level (to avoid overshooting it)
        if abs(aircraft.fl - aircraft.selected_fl) <= abs(fl_change):
            aircraft.fl = aircraft.selected_fl

            aircraft.vertical_speed = 0.0
            self.reset_level_by_state(aircraft)

        # otherwise, either climb/descend as required
        else:
            aircraft.fl += fl_change

    @staticmethod
    def reset_level_by_state(aircraft: Aircraft):
        """
        Reset the predictor parameters for level by fix actions.

        The rate, the point to be level by and the climb mode are only valid for the clearance they were worked out
        for, so they are cleared both when a new clearance is issued and once the aircraft has levelled out. The keys
        match those used by AcePredictor, so the state stays consistent if a scenario switches predictor.

        Parameters
        ----------
        aircraft: Aircraft
            An aircraft
        """
        aircraft.predictor_params["level_by_clearance"] = None
        aircraft.predictor_params["calculated_rocd"] = None
        aircraft.predictor_params["climb_levelby_mode"] = None
        aircraft.predictor_params["levelby_location"] = None
        aircraft.predictor_params["levelby_invalid"] = False
        aircraft.predictor_params["descending_to_level_by_point"] = False
        aircraft.predictor_params["was_on_route"] = None

    def update_expect_level_by(self, aircraft: Aircraft):
        """
        Set the vertical speed of an aircraft flying an expect_level_by_fix clearance.

        The clearance value is (cleared_fl, fix, expected_fl). The aircraft climbs or descends to its selected (cleared)
        flight level; the expected flight level at the fix only shapes the rate it does so at, as in AcePredictor:

        - descend: descend now at one fixed rate that would reach the expected flight level (or the selected flight
          level, if the aircraft is already below the expected one) LEVEL_BY_FIX_AIM_NMI before the level by point.
          AcePredictor fixes this rate once by simulating the descent ahead of time; here it has a closed form, which
          assumes the current ground speed, so it is worked out again every step. That keeps it on target as the
          ground speed changes with flight level, and after the aircraft joins or leaves its route or turns. It is
          clamped to [EXPECT_MIN_ROD, EXPEDITE_FACTOR x nominal rate].
        - climb: climb at the nominal rate if that reaches the expected flight level before the level by point,
          otherwise at EXPEDITE_FACTOR x the nominal rate. The mode is chosen once per clearance.

        An invalid clearance (the level by point is behind the aircraft, or cannot be projected onto its route) is
        flown as a standard climb or descent at the nominal rate, with a warning.

        Must be called after update_vertical_speeds, which sets the nominal (table) vertical speed with the correct
        sign.

        Parameters
        ----------
        aircraft: Aircraft
            An aircraft whose selected vertical action is an expect_level_by_fix kind
        """
        assert self.fixes is not None
        action = aircraft.selected_instructions.vertical_action
        assert action is not None
        assert isinstance(action.value, tuple)
        params = aircraft.predictor_params

        # A newly issued or amended clearance invalidates the profile cached for the previous one.
        # Held as a string so it still compares equal after a predictor_params round trip.
        clearance = f"{action.kind}:{action.value}"
        if params.get("level_by_clearance") != clearance:
            self.reset_level_by_state(aircraft)
            params["level_by_clearance"] = clearance
            params["was_on_route"] = aircraft.on_route

        if params.get("levelby_invalid"):
            return  # standard climb or descent at the nominal rate

        target_fix, expected_fl = action.value[1], action.value[2]

        if params.get("levelby_location") is None:
            location = level_by.levelby_location(aircraft, target_fix, self.fixes)
            if location is None:
                self._invalid_expect_level_by(aircraft, f"{target_fix} cannot be projected onto the route")
                return
            params["levelby_location"] = location

        nominal_rocd = abs(aircraft.vertical_speed)  # [ft/min], from update_vertical_speeds

        if aircraft.flight_state is FlightState.DESCEND:
            first_calculation = params.get("calculated_rocd") is None
            # expected_fl only has to be made at the fix; below it that constraint is already met
            target_fl = expected_fl if expected_fl < aircraft.fl else aircraft.selected_fl
            rod = self.rod_to_reach_fl_by_location(
                aircraft, target_fl, params["levelby_location"], nominal_rocd, warn=first_calculation
            )
            if rod is None:
                if first_calculation:
                    self._invalid_expect_level_by(aircraft, f"the aircraft is already past {target_fix}")
                    return
                # Passed the point mid-descent: carry on at the last rate down to the selected flight level
                rod = params["calculated_rocd"]

            params["calculated_rocd"] = rod
            params["descending_to_level_by_point"] = True
            params["was_on_route"] = aircraft.on_route
            aircraft.vertical_speed = -rod

        elif aircraft.flight_state is FlightState.CLIMB:
            if params.get("climb_levelby_mode") is None:
                params["climb_levelby_mode"] = "nominal"
                if expected_fl > aircraft.fl:
                    displacement = level_by.displacement_from_location(aircraft, params["levelby_location"])
                    if displacement <= 0:
                        self._invalid_expect_level_by(aircraft, f"the aircraft is already past {target_fix}")
                        return
                    needed = self.distance_for_vertical_change(aircraft, expected_fl, nominal_rocd)
                    if needed is not None and needed > displacement:
                        params["climb_levelby_mode"] = "expedited"

            if params["climb_levelby_mode"] == "expedited":
                aircraft.vertical_speed = nominal_rocd * EXPEDITE_FACTOR

    @staticmethod
    def _invalid_expect_level_by(aircraft: Aircraft, reason: str):
        """Flag an expect level by clearance that cannot be flown, so it is flown as a standard climb or descent."""
        logger.warning(
            f"Invalid expect_level_by_fix for {aircraft.callsign}: {reason}. Treating as standard climb or descent.",
            stacklevel=3,
        )
        aircraft.predictor_params["levelby_invalid"] = True

    @staticmethod
    def distance_for_vertical_change(aircraft: Aircraft, target_fl: float, rocd: float) -> float | None:
        """
        Horizontal distance [nmi] needed to climb or descend from the current flight level to target_fl at a constant
        rate and the current ground speed.

        Parameters
        ----------
        aircraft: Aircraft
            An aircraft
        target_fl: float
            Flight level to reach
        rocd: float
            Rate of climb or descent [ft/min], positive

        Returns
        -------
        float | None
            The distance [nmi], or None if the rate or the ground speed is not positive.
        """
        if rocd <= 0 or not aircraft.ground_speed:
            return None
        minutes = abs(target_fl - aircraft.fl) * FL_TO_FT / rocd
        return aircraft.ground_speed * minutes / 60

    @staticmethod
    def rod_to_reach_fl_by_location(
        aircraft: Aircraft, target_fl: float, location: tuple[float, float], nominal_rod: float, warn: bool = True
    ) -> float | None:
        """
        Fixed rate of descent [ft/min, positive] that reaches target_fl LEVEL_BY_FIX_AIM_NMI before location.

        The LinearPredictor flies at a constant ground speed, so this has a closed form; AcePredictor instead searches
        for the rate by simulating the descent. The rate is clamped to [EXPECT_MIN_ROD, EXPEDITE_FACTOR x nominal_rod],
        with a warning if the point cannot be made even at the upper limit.

        Parameters
        ----------
        aircraft: Aircraft
            An aircraft
        target_fl: float
            Flight level to be at by the level by point
        location: tuple[float, float]
            (lat, lon) of the level by point [deg]
        nominal_rod: float
            Nominal rate of descent [ft/min, positive] for the aircraft at its current flight level
        warn: bool, default True
            Whether to log a warning if the point cannot be made even at the upper limit

        Returns
        -------
        float | None
            The rate of descent, or None if the aircraft has already passed the level by point.
        """
        displacement = level_by.displacement_from_location(aircraft, location)
        if displacement <= 0:
            return None

        max_rod = max(nominal_rod * EXPEDITE_FACTOR, EXPECT_MIN_ROD)
        available_nmi = displacement - LEVEL_BY_FIX_AIM_NMI
        vertical_ft = max(aircraft.fl - target_fl, 0.0) * FL_TO_FT

        if available_nmi <= 0 or not aircraft.ground_speed:
            rod = max_rod
        else:
            rod = vertical_ft / (available_nmi / aircraft.ground_speed * 60)

        if rod > max_rod:
            if warn:
                logger.warning(
                    f"{aircraft.callsign} cannot make the expect_level_by_fix point even at {max_rod:.0f} ft/min; "
                    f"using that rate.",
                    stacklevel=3,
                )
            rod = max_rod

        return max(rod, EXPECT_MIN_ROD)

    def distance_for_fl_change(self, aircraft: Aircraft) -> float | None:
        """
        Calculate the horizontal distance needed to change from the current altitude to the target altitude, using the
        current vertical speed and ground speed.

        Parameters
        ----------
        aircraft: Aircraft

        Returns
        -------
        float | None
            The horizontal distance needed for the flight level change, in nautical miles
        """
        if aircraft.vertical_speed == 0:
            logger.debug(
                f"Aircraft {aircraft.callsign} vertical_speed == 0. Cannot calculate distance for FL change.",
                stacklevel=2,
            )
            return None

        # Both vertical_distance and vertical_speed will be negative for descent
        vertical_distance = (aircraft.selected_fl - aircraft.fl) * FL_TO_FT
        return aircraft.ground_speed * vertical_distance / aircraft.vertical_speed / 60
