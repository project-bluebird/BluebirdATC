import datetime
import logging
import os

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from bluebird_api import routers
from bluebird_api import routes
from bluebird_api.models import ActionInput
from bluebird_api.runner import Runner, RunnerStore
from bluebird_dt.core.wind import WindField
from bluebird_dt.utility.paths import LOG_DIR as REPLAY_DIR
from bluebird_dt.simulator import Simulator

class TestAPI:
    """
    Test that API calls return a successful response
    """
    class TestControl:
        """
        Test API calls corresponding to 'Control' metadata tag
        """

        def test_index(self, client):
            response = client.get("/")

            assert response.status_code == 200

        def test_save(self, client):
            response = client.post(f"/api/save")

            assert response.status_code == 200

        def test_load(self, client):
            response = client.post(f"/load/Springfield/testScenario")

            assert response.status_code == 200

        def test_load_without_wind(self, client):
            response = client.post("/load/Springfield/testScenario?use_wind=false")

            assert response.status_code == 200

            # the one query parameter turns the wind and its forecast off together
            sim = client.app.state.runner_store.current_runner.sim
            assert sim.use_wind is False
            assert sim.use_forecast is False

        def test_tenant(self, client):
            response = client.get(f"/status")

            assert response.status_code == 200
       
        def test_close(self, client):
            response = client.post(f"/close/")

            assert response.status_code == 200

    class TestScenarios:
        """
        Test API calls corresponding to 'Scenarios' metadata tag
        """

        def test_list_scenarios(self, client):
            response = client.get("list_scenarios/Springfield")

            assert response.status_code == 200

        def test_list_scenario_categories(self, client):
            response = client.get("list_scenario_categories")

            assert response.status_code == 200

    class TestEvolve:
        """
        Test API calls corresponding to 'Evolve' metadata tag
        """
        # Ensure any previous scenario state is cleared down for this test by passing in tear_down, otherwise tenant will exist
        def test_evolve_non_existant_tenant(self, tear_down, client):
            response = client.post(f"/evolve/8.0")
            assert response.status_code == 404

        def test_evolve(self, client):
            response = client.post(f"/evolve/8.0")

            assert response.status_code == 200

        def test_set_evolve_period(self, client):
            response = client.post(f"/evolve_period/4.0")

            assert response.status_code == 200

        def test_start(self, client):
            response = client.post(f"/start/9.0")

            assert response.status_code == 200

        def test_pause(self, client):
            response = client.post(f"/pause")

            assert response.status_code == 200

    class TestState:
        """
        Test API calls corresponding to 'State' metadata tag
        """

        def test_environment(self, client):
            response = client.get(f"/environment")

            assert response.status_code == 200

        def test_wind_field(self, client):
            response = client.get(f"/wind_field")
            assert response.status_code == 200

        def test_forecast_wind_field(self, client):
            response = client.get(f"/forecast_wind_field")
            assert response.status_code == 200

        def test_static_data(self, client):
            response = client.get(f"/static_data")

            assert response.status_code == 200

        def test_dynamic_data(self, client):
            response = client.get(f"/dynamic_data/SPRINGFIELD")

            assert response.status_code == 200

        def test_get_selected_aircraft(self, client, sector_id):
            response = client.get(f"/selected_aircraft/{sector_id}")
            assert response.status_code == 200

    class TestSubmit:
        """
        Test API calls corresponding to 'Submit' metadata tag
        """

        def test_set_tick_frequency(self, client):
            response = client.post(f"/tick_frequency/243")

            assert response.status_code == 200

        def test_actions(self, client, callsign):
            action = {
                "callsign": callsign,
                "agent": "human",
                "kind": "change_flight_level_to",
                "value": "300",
                "sector": "SPRINGFIELD"
            }
            response = client.post(f"/actions", json=[action])

            assert response.status_code == 200

        def test_actions_invalid_value(self, client, callsign):
            """
            Test that a batch with an invalid action gets a 422 with the Action's
            message, and that none of the batch is queued.
            """
            valid_action = {
                "callsign": callsign,
                "agent": "human",
                "kind": "change_flight_level_to",
                "value": "300",
                "sector": "SPRINGFIELD"
            }
            invalid_action = valid_action | {"kind": "message", "value": ["a", "b"]}
            manager = client.app.state.runner_store.current_runner.sim.manager
            n_queued = len(manager._actions_to_issue)

            response = client.post(f"/actions", json=[valid_action, invalid_action])

            assert response.status_code == 422
            assert "Action value must be a string for message" in response.text
            assert len(manager._actions_to_issue) == n_queued

        @pytest.mark.parametrize(
            ("action_kind", "action_value", "expected_value"),
            [
                ("descend_now,level_by_fix", [200, "FIX1"], (200, "FIX1")),
                ("expect_level_by_fix,climb", [200, "FIX1", 300], (200, "FIX1", 300)),
                ("change_heading_to_by_direction", [90, "left"], (90, "left")),
                ("using_speed_limit", True, True),
            ],
        )
        def test_actions_json_values(self, client, callsign, action_kind, action_value, expected_value):
            """
            Test that a JSON list reaches the simulator as a tuple for the action
            kinds that take one, and that a JSON boolean stays a boolean.
            """
            action = {
                "callsign": callsign,
                "agent": "human",
                "kind": action_kind,
                "value": action_value,
                "sector": "SPRINGFIELD"
            }

            response = client.post(f"/actions", json=[action])

            assert response.status_code == 200
            manager = client.app.state.runner_store.current_runner.sim.manager
            assert manager._actions_to_issue[-1].value == expected_value

class TestFunctions:
    """
    Test returns and side effects of functions in routes.py
    """

    class TestControl:
        """
        Test functions corresponding to 'Control' metadata tag
        """

        @pytest.mark.asyncio
        async def test_index(self):
            """
            Test the app is runnable
            """
            received = await routers.core.index()

            assert received == "Hello, BluebirdATC!"

        @pytest.mark.asyncio
        async def test_save(self, mock_save_sim):
            """
            Test that save() returns True
            """

            received = await routers.core.save()

            assert received is True

        @pytest.mark.asyncio
        async def test_load_tenant(self, runner_store):
            """
            Test that load() ends existing tenancy and creates new tenancy
            """
            received = await routes.load("Springfield", "testScenario", runner_store)

            assert received is True

        @pytest.mark.asyncio
        async def test_close(self, runner_store: RunnerStore):
            """
            Test that close() returns True
            """

            received = await routers.core.close(runner_store)

            assert received is True

        @pytest.mark.asyncio
        async def test_tenant(self, runner: Runner):
            """
            Test that tenant() returns expected state
            """
            received = await routers.core.runner_status(runner)

            expected = {
                "exists": True,
                "iterations": 0,
                "category": runner.sim.category,
                "scenario": runner.sim.scenario_name,
                "running": runner.running,
                "evolve_period": runner.evolve_period,
                "tick_frequency_period": runner.tick_frequency_period,
                "kill": runner.kill,
                "reload": runner.sim.manager.reload_environment if runner.sim is not None else False,
                "time_of_next_tick": runner.time_of_next_tick.isoformat(),
            }

            assert received == expected

            # check time of next tick separately because times will differ slightly
            received_time = datetime.datetime.fromisoformat(received["time_of_next_tick"])
            expected_time = datetime.datetime.fromisoformat('0001-01-01T00:00:00')
            assert received_time - expected_time < datetime.timedelta(seconds=1)

    class TestScenarios:
        """
        Test functions corresponding to 'Scenarios' metadata tag
        """

        @pytest.mark.asyncio
        async def test_list_scenarios(self):
            """
            Test that list_scenarios() returns list for valid scenario
            """
            received = await routers.core.list_scenarios("Springfield")

            assert isinstance(received, list)

        @pytest.mark.asyncio
        async def test_list_scenario_categories(self):
            """
            Test that list_scenario_categories() returns list
            """
            received = await routers.core.list_scenario_categories()

            assert isinstance(received, list)

    class TestEvolve:

        @pytest.mark.asyncio
        async def test_evolve_negative_time_delta(self, runner: Runner):
            """
            Test that evolve() raises an Exception if time delta is negative
            """
            with pytest.raises(Exception) as excinfo:
                await routers.core.evolve(runner, -1.0)

            assert str(excinfo.value) == "Time delta must be positive."

        @pytest.mark.asyncio
        async def test_evolve(self, runner: Runner):
            """
            Test that evolve() returns True
            """
            received = await routers.core.evolve(runner, 8.0)

            assert received is True

        @pytest.mark.asyncio
        async def test_start_negative_period(self, runner: Runner):
            """
            Test that start() raises an Exception if tick frequency period is not positive
            """
            with pytest.raises(Exception) as excinfo:
                await routers.core.start(runner, -1.0)

            assert str(excinfo.value) == "tick_frequency_period must be positive."

        @pytest.mark.asyncio
        async def test_start(self, runner: Runner):
            """
            Test that start() returns True, sets tick frequency period,
            and starts the tenant running
            """
            received = await routers.core.start(runner, 9.0)

            assert received is True
            assert runner.tick_frequency_period == 9.0
            assert runner.running is True
            assert runner.sim.manager.event_logger._sim_events[-2].event == 'clocks on'
            assert runner.sim.manager.event_logger._sim_events[-1].tick_frequency == 9.0

        @pytest.mark.asyncio
        async def test_pause(self, runner: Runner):
            """
            Test that pause() returns true and pauses the tenant
            """
            # Ensure simulation is running before pause
            await routers.core.start(runner, 10.0)

            assert runner.running is True

            received = await routers.core.pause(runner)

            assert received == True
            assert runner.running is False

        @pytest.mark.skip
        @pytest.mark.parametrize("sector_id", ["SPRINGFIELD"])
        @pytest.mark.asyncio
        async def test_rewind(self, sector_id):
            """
            xxxx
            """
            assert False

    class TestState:
        """
        Test functions corresponding to 'State' metadata tag
        """

        @pytest.mark.asyncio
        async def test_environment_default(self, runner: Runner):
            """
            Test that environment() with default arguments
            returns a dict with the expected keys
            """
            expected_keys = ["time", "start_time", "aircraft", "airspace", "coordinations"]
            received = await routers.core.environment(runner)

            assert sorted(received.keys()) == sorted(expected_keys)

        @pytest.mark.asyncio
        async def test_environment_params(self, runner: Runner):
            """
            Test that environment() with additional arguments
            returns a dict with the expected keys
            """
            expected_keys = [
                "time",
                "start_time",
                "aircraft",
                "coordinations",
                "observations",
            ]
            received = await routers.core.environment(runner, no_airspace=True, last_n_observations=5)

            assert sorted(received.keys()) == sorted(expected_keys)

        @pytest.mark.asyncio
        async def test_wind_field(self, runner: Runner):
            """
            Test that wind_field() returns a ``WindField`` instance (or ``None``)
            when a runner is loaded.
            """

            received = await routers.core.wind_field(runner)

            assert received is None or isinstance(received, WindField)

        @pytest.mark.asyncio
        async def test_wind_field_with_seeded_wind(self, runner: Runner):
            """
            Seed the environment with a known WindField and verify that wind_field()
            returns the same instance.
            """
            seeded = WindField.uniform(wind_speed=10.0, wind_direction=90.0)
            original = runner.sim.manager.environment.wind_field
            runner.sim.manager.environment.wind_field = seeded
            try:
                received = await routers.core.wind_field(runner)
            finally:
                runner.sim.manager.environment.wind_field = original

            assert isinstance(received, WindField)
            assert received == seeded

        @pytest.mark.asyncio
        async def test_forecast_wind_field(self, runner: Runner):
            """
            Test that forecast_wind_field() returns a ``WindField`` instance (or
            ``None``) when a runner is loaded.
            """

            received = await routers.core.forecast_wind_field(runner)

            assert received is None or isinstance(received, WindField)

        @pytest.mark.asyncio
        async def test_forecast_wind_field_with_seeded_wind(self, runner: Runner):
            """
            Seed the environment with a known forecast WindField and verify that
            forecast_wind_field() returns the same instance.
            """
            seeded = WindField.uniform(wind_speed=10.0, wind_direction=90.0)
            original = runner.sim.manager.environment.forecast_wind_field
            runner.sim.manager.environment.forecast_wind_field = seeded
            try:
                received = await routers.core.forecast_wind_field(runner)
            finally:
                runner.sim.manager.environment.forecast_wind_field = original

            assert isinstance(received, WindField)
            assert received == seeded

        @pytest.mark.asyncio
        async def test_static_data(self, runner: Runner):
            """
            Test that static_data() returns a dict with the expected keys,
            the data exists and the sectors are as expected
            """
            expected_keys = ["exists", "scenario_name", "bay_names", "sectors", "fixes", "projection_centre"]
            expected_sectors = {"GILES", "JIMMI", "LORNA", "MILLA", "NATOR", "OTTER"}
            
            received = await routers.core.static_data(runner)

            assert sorted(received.keys()) == sorted(expected_keys)
            assert received["exists"] is True
            assert set(received["sectors"].keys()) == expected_sectors

        @pytest.mark.parametrize(
            "sector_id",
            ["SPRINGFIELD"],
        )
        @pytest.mark.asyncio
        async def test_dynamic_data_keys(self, runner: Runner, sector_id: str):
            """
            Test that dynamic_data() returns a dict with the expected keys and the data exists
            """
            expected_keys = {
                "exists",
                "time",
                "actions",
                "aircraft",
            }

            received = await routers.core.dynamic_data(runner, sector_id)
            received_keys = set(received.keys())
            assert received_keys == expected_keys, (received_keys, expected_keys)
            assert received["exists"] is True

    class TestSubmit:
        """
        Test functions corresponding to 'Submit' metadata tag
        """

        @pytest.mark.parametrize(
            ("action_kind", "value_required"),
            [
                ("route_direct_to", True),
                ("maintain_current_heading", False),
                ("outcomm", False),
                ("change_flight_level_to", True),
                ("change_flight_level_by", True),
                ("change_vertical_speed_to", True),
                ("change_heading_to", True),
                ("change_heading_by", True),
                ("change_cas_to", False),
                ("change_mach_to", False),
            ],
        )
        @pytest.mark.asyncio
        async def test_action_missing_value(self, runner: Runner, callsign: str, action_kind: str, value_required: bool, caplog: pytest.LogCaptureFixture):
            """
            Test that actions() answers 422 for a missing value when the action
            kind needs one, and sends the action without a warning otherwise.
            """
            params = [ActionInput(agent="human", callsign=callsign,
                                  kind=action_kind, value=None,
                                  sector="Springfield")]

            if value_required:
                with pytest.raises(HTTPException) as excinfo:
                    await routers.core.actions(runner, params)

                assert excinfo.value.status_code == 422
                assert "Value cannot be None" in excinfo.value.detail
                return

            with caplog.at_level(logging.WARN):
                assert await routers.core.actions(runner, params) is True
                assert len(caplog.record_tuples) == 0

        @pytest.mark.parametrize("action_kind", ["barrel_roll", ""])
        @pytest.mark.asyncio
        async def test_unknown_action_error(self, runner: Runner, callsign: str, action_kind: str):
            """
            Test that constructing an ActionInput with an unknown action kind
            raises an Exception.
            """
            with pytest.raises(ValidationError) as excinfo:
                params = ActionInput(agent="human", callsign=callsign,
                                     kind=action_kind, value=None,
                                     sector="Springfield")

        @pytest.mark.parametrize(
            ("action_kind", "action_value"),
            [
                ("route_direct_to", "OCK"),
                ("maintain_current_heading", 0),
                ("outcomm", None),
                ("change_flight_level_to", 300),
                ("change_flight_level_by", -20),
                ("change_vertical_speed_to", 1500),
                ("change_heading_to", 300),
                ("change_heading_by", 10),
                ("change_cas_to", 250),
                ("change_mach_to", 0.82),
                ("message", "Agent unable to achieve coordinated level"),
            ],
        )
        @pytest.mark.asyncio
        async def test_actions(self, runner: Runner, callsign, action_kind: str, action_value):
            """
            Test that actions() returns True and adds the expected action to the manager actions_to_issue list
            """
            params = [ActionInput(agent="human", callsign=callsign,
                                  kind=action_kind, value=action_value,
                                  sector="Springfield")]

            received = await routers.core.actions(runner, params)
            actions = runner.sim.manager._actions_to_issue

            assert received is True

            last_action = actions[-1].data()

            assert last_action["callsign"] == callsign
            assert last_action["agent"] == "human"
            assert last_action["kind"] == action_kind
            assert last_action["value"] == action_value

        @pytest.mark.asyncio
        async def test_actions_bandboxed_sector(self, runner: Runner, callsign):
            """
            Test that actions() expands a bandboxed sector into its individual sectors
            """
            runner.sim.manager.environment.airspace._airspace_configuration["box"] = ["a", "b"]
            params = [ActionInput(agent="human", callsign=callsign,
                                  kind="change_flight_level_to", value=300,
                                  sector="box")]

            await routers.core.actions(runner, params)

            assert runner.sim.manager._actions_to_issue[-1].sector == ["a", "b"]

        
        @pytest.mark.asyncio
        async def test_actions_individual_sectors(self, runner: Runner, callsign):
            """
            Test that actions() preserves a list of individual sectors.
            """
            params = [
                ActionInput(
                    agent="human",
                    callsign=callsign,
                    kind="change_flight_level_to",
                    value=300,
                    sector=["a", "b"],
                )
            ]

            await routers.core.actions(runner, params)

            assert runner.sim.manager._actions_to_issue[-1].sector == ["a", "b"]

        @pytest.mark.asyncio
        async def test_set_tick_frequency_negative_period(self, runner: Runner):
            """
            Test that set_tick_frequency_period() raises an Exception if tick frequency period is not positive
            """
            with pytest.raises(Exception) as excinfo:
                await routers.core.set_tick_frequency(runner, 0.0)

            assert str(excinfo.value) == "Tick frequency must be positive."

        @pytest.mark.asyncio
        async def test_set_tick_frequency(self, runner: Runner):
            """
            Test that set_tick_frequency_period() returns True and sets tick_frequency_period
            """
            received = await routers.core.set_tick_frequency(runner, 243.0)

            assert received is True
            assert runner.tick_frequency_period == 243

