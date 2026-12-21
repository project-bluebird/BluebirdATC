"""Run a whole episode of no-op actions on every Springfield scenario, for both Springfield envs.

Only the centralized view is run, to keep the suite fast: the crashes this guards against
come from scenario state, not from how the observations are combined.

This catches scenarios (or env logic) that leave the env in a state it cannot handle, e.g. an
aircraft in a sector the env does not expect, or a tracked aircraft without an entry coordination.
"""

import pytest

from bluebird_gymnasium.envs import ViewType
from bluebird_gymnasium.envs.springfield import SimpleSpringfieldEnv, SpringfieldEnv

# Scenarios whose data the envs cannot yet run: each has aircraft that start in SPRINGFIELD
# without an entry coordination into it. strict=True, so fixing the data makes these fail
# until the entry is removed from here.
KNOWN_BAD_SCENARIOS = {
    (SpringfieldEnv, "test-airport-scenario"): "AIR01 starts in SPRINGFIELD (at FL60) with no entry coordination",
    (SimpleSpringfieldEnv, "test-airport-scenario"): "AIR01 starts in SPRINGFIELD (at FL60) with no entry coordination",
    (SimpleSpringfieldEnv, "Test_Scenario_8_15Aircraft_Hard"): (
        "AFR4067, GXAWH and GXPHJ start in SPRINGFIELD with no entry coordination"
    ),
}


def _cases():
    for env_cls in (SpringfieldEnv, SimpleSpringfieldEnv):
        for scenario in env_cls.scenario_manager_cls.list_scenarios():
            marks = []
            if (reason := KNOWN_BAD_SCENARIOS.get((env_cls, scenario))) is not None:
                marks.append(pytest.mark.xfail(reason=f"scenario data: {reason}", strict=True))
            yield pytest.param(env_cls, scenario, id=f"{env_cls.__name__}-{scenario}", marks=marks)


@pytest.mark.parametrize(("env_cls", "scenario"), list(_cases()))
def test_noop_episode(env_cls: type[SpringfieldEnv], scenario: str):
    config = env_cls.get_default_env_config(ViewType.CENTRALIZED)
    config.scenario_config["scenario"] = scenario
    env = env_cls(config=config)
    env.reset(seed=0)

    max_steps = config.scenario_duration // config.scenario_sec_per_step
    for _ in range(max_steps):
        _, _, terminated, truncated, _ = env.step(0)
        if terminated or truncated:
            break
    else:
        pytest.fail(f"episode did not end within {max_steps} steps")
