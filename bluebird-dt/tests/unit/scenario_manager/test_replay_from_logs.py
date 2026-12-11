import io
import json
import os
import tarfile
from pathlib import Path
import numpy as np
import pytest

from bluebird_dt.core.wind import WindField
from bluebird_dt.scenario_manager.custom import CustomScenarioManagerConfig
from bluebird_dt.scenario_manager.infinite import InfiniteScenarioManagerConfig
from bluebird_dt.scenario_manager.replayer_from_logs import ReplayerFromLogs
from bluebird_dt.simulator import Simulator

@pytest.mark.parametrize(
    ("category", "scenario_name"), 
    [
        ("Two Aircraft", "I-Sector"),
        ("Regular", "X-Sector"),
        ("Springfield", "Test_Scenario_1_3Aircraft_Easy")
    ],
)
def test_replay_scenario(tmp_path, monkeypatch, category, scenario_name):
    log_path = os.path.join(tmp_path, scenario_name)

    monkeypatch.setenv("BLUEBIRD_LOG_DIR", str(log_path))
    s = Simulator.from_category(category, scenario_name)
    # roll the simulation forward a bit
    for _ in range(50):
        s.evolve(6)
    s.save()
    orig_time = s.manager.environment.time

    # filename of logfile can be obtained from event_logger
    log_name = s.manager.event_logger.log_name

    s_replay = Simulator.from_category("Replay", log_name)
    assert isinstance(s_replay, Simulator)
    # anecdotally, may need to do different number of evolve()
    # in order to match up.
    while s_replay.manager.environment.time < orig_time:
        s_replay.evolve(6)
    for callsign in s.manager.environment.aircraft:
        assert callsign in s_replay.manager.environment.aircraft
        aircraft_orig = s.manager.environment.aircraft[callsign]
        aircraft_replay = s_replay.manager.environment.aircraft[callsign]
        assert aircraft_orig.lat == aircraft_replay.lat
        assert aircraft_orig.lon == aircraft_replay.lon
        assert aircraft_orig.fl == aircraft_replay.fl
        assert aircraft_orig.heading == aircraft_replay.heading
        assert aircraft_orig.flight_plan == aircraft_replay.flight_plan
        assert aircraft_orig.ufid == aircraft_replay.ufid
        assert aircraft_orig.squawk == aircraft_replay.squawk
        assert aircraft_orig.last_passed_filed_idx == aircraft_replay.last_passed_filed_idx
        assert aircraft_orig.last_passed_current_idx == aircraft_replay.last_passed_current_idx
        assert aircraft_orig.simulated == True
        assert aircraft_replay.simulated == False
    # test the event handler dataframes
    eh_orig = s.manager.event_handler
    eh_replay = s_replay.manager.event_handler
    df_list = ["radar_df", "flight_plan_df", "clearances_df",
               "coordination_df", "sectors_df", "incomm_df", 
               "ac_internals_df", "ac_attribute_update_df"]
    for df_name in df_list:
        df_orig = eh_orig.__getattribute__(df_name)
        df_replay = eh_replay.__getattribute__(df_name)
        # not guaranteed to be same length, but replay
        # dataframe should be non-zero if original was.
        if len(df_orig) > 0:
            assert len(df_replay) > 0

def test_replay_wind(tmp_path, monkeypatch):
    monkeypatch.setenv("BLUEBIRD_LOG_DIR", str(tmp_path))
    s = Simulator.from_category("Two Aircraft", "I-Sector")
    wf = WindField.uniform(wind_speed=20, wind_direction=90)
    fwf = WindField.uniform(wind_speed=25, wind_direction=85)
    s.manager.environment.wind_field = wf
    s.manager.environment.forecast_wind_field = fwf
    for _ in range(5):
        s.evolve(6)
    s.save()
    
    # filename of logfile can be obtained from event_logger
    log_name = s.manager.event_logger.log_name

    s_replay = Simulator.from_category("Replay", log_name)
    assert s_replay.manager.environment.wind_field == wf
    assert s_replay.manager.environment.forecast_wind_field == fwf

def _remove_save_config_from_log(log_path: str) -> None:
    """Rewrite a log archive with save_config removed from config.json, as in logs written before it was added."""
    with tarfile.open(log_path, "r:gz") as tar:
        members = [(m, tar.extractfile(m).read()) for m in tar.getmembers() if m.isfile()]
    with tarfile.open(log_path, "w:gz") as tar:
        for member, data in members:
            if member.name == "config.json":
                config = json.loads(data)
                del config["save_config"]
                data = json.dumps(config).encode()
                member.size = len(data)
            tar.addfile(member, io.BytesIO(data))


def test_replay_log_without_save_config(tmp_path, monkeypatch):
    monkeypatch.setenv("BLUEBIRD_LOG_DIR", str(tmp_path))
    s = Simulator.from_category("Two Aircraft", "I-Sector")
    for _ in range(10):
        s.evolve(6)
    s.save()
    orig_time = s.manager.environment.time

    log_name = s.manager.event_logger.log_name
    _remove_save_config_from_log(os.path.join(ReplayerFromLogs._get_default_log_dir(), log_name + ".tar.gz"))

    s_replay = Simulator.from_category("Replay", log_name)
    # the original scenario manager should still be recognised from the scenario section of the config
    original_scenario_manager = s_replay.scenario_manager.config().original_scenario_manager
    assert original_scenario_manager is not None
    assert original_scenario_manager.scenario_manager == "two_aircraft"
    assert s_replay.projection_centre == s.projection_centre

    while s_replay.manager.environment.time < orig_time:
        s_replay.evolve(6)
    for callsign, aircraft_orig in s.manager.environment.aircraft.items():
        aircraft_replay = s_replay.manager.environment.aircraft[callsign]
        assert aircraft_orig.lat == aircraft_replay.lat
        assert aircraft_orig.lon == aircraft_replay.lon
        assert aircraft_orig.fl == aircraft_replay.fl


REPLAY_LOGS_DIR = Path(__file__).parents[2] / "test_data" / "replay_logs"


def _replay_and_check_against_radar(scenario_manager: ReplayerFromLogs) -> None:
    """Replay a log up to its last radar time, and check the aircraft are where the radar log says."""
    radar = scenario_manager.replay_data["radar"]
    last_datetime = radar.datetime.max()
    sim = scenario_manager.to_simulator(scenario_name="test", category="Replay")
    while sim.manager.environment.time < last_datetime.timestamp():
        sim.evolve(6)

    last_radar = radar[radar.datetime == last_datetime]
    assert len(last_radar) > 0
    for row in last_radar.itertuples():
        aircraft = sim.manager.environment.aircraft[row.callsign]
        assert aircraft.simulated is False
        assert aircraft.lat == pytest.approx(row.lat)
        assert aircraft.lon == pytest.approx(row.lon)
        assert aircraft.fl == pytest.approx(row.fl)


def test_replay_old_log_with_tactical_scenario_manager(tmp_path, monkeypatch):
    # the replay simulator writes its own log, so keep that out of the test data
    monkeypatch.setenv("BLUEBIRD_LOG_DIR", str(tmp_path))
    scenario_manager = ReplayerFromLogs.from_replay_dir_path("tactical_i-sector_log", replay_dir_path=str(REPLAY_LOGS_DIR))

    # the Tactical scenario manager has since been renamed to Custom
    original_scenario_manager = scenario_manager.config().original_scenario_manager
    assert isinstance(original_scenario_manager, CustomScenarioManagerConfig)

    _replay_and_check_against_radar(scenario_manager)


def test_replay_old_log_with_old_ac_internals_format(tmp_path, monkeypatch):
    monkeypatch.setenv("BLUEBIRD_LOG_DIR", str(tmp_path))
    scenario_manager = ReplayerFromLogs.from_replay_dir_path(
        "infinite_i-sector_old-ac_internal_log", replay_dir_path=str(REPLAY_LOGS_DIR)
    )
    assert isinstance(scenario_manager.config().original_scenario_manager, InfiniteScenarioManagerConfig)

    # older logs saved these columns as Python reprs rather than JSON, e.g. "{'cas_des': None, ...}"
    raw_ac_internals = scenario_manager.replay_data["ac_internals"]
    with pytest.raises(json.JSONDecodeError):
        json.loads(raw_ac_internals.percentile_rank_dict.iloc[0])

    scenario_manager.clean_dataframes()
    ac_internals = scenario_manager.replay_data["ac_internals"]
    assert all(isinstance(v, dict) for v in ac_internals.percentile_rank_dict)
    assert all(isinstance(v, list) for v in ac_internals.pilot_action_queue)
    assert all(isinstance(v, dict) for v in ac_internals.operation_params)
    assert all(isinstance(v, dict) for v in ac_internals.predictor_params)

    _replay_and_check_against_radar(scenario_manager)
