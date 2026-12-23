"""
Test that the environments' airspaces are created correctly
"""

import pytest

from bluebird_gymnasium.envs import (
    BaseEnv,
    CustomInfiniteEnv,
    InfiniteEnv,
    SectorIEnv,
    SectorXEnv,
    SectorXPlusEnv,
    SectorYEnv,
    SpringfieldEnv,
)


@pytest.mark.parametrize("sector_env", [SectorIEnv, SectorXEnv, SectorXPlusEnv, SectorYEnv, SpringfieldEnv])
def test_env_vs_predictor_fixes(sector_env: BaseEnv):
    config = sector_env.get_default_env_config()
    env = sector_env(config=config)
    env.reset()
    env_fixes = env.get_simulator_env().airspace.fixes
    predictor_fixes = env.rollout_predictor.fixes
    assert env_fixes == predictor_fixes


@pytest.mark.parametrize(
    "gym_env", [InfiniteEnv, CustomInfiniteEnv, SectorIEnv, SectorXEnv, SectorXPlusEnv, SectorYEnv, SpringfieldEnv]
)
def test_rollout_predictor_matches_simulator(gym_env: type[BaseEnv]):
    env = gym_env(config=gym_env.get_default_env_config())
    env.reset()
    assert type(env.rollout_predictor) is type(env.get_simulator().manager.predictor)
