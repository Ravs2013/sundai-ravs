"""ChancayPort-RoboGym: Physical AI RL Environment for Megapuerto de Chancay."""

from gymnasium.envs.registration import register

from chancay_robogym.env import CARGO_PROFILES, WIND_REGIMES, ChancaySTSEnv

register(
    id="ChancaySTS-v1",
    entry_point="chancay_robogym.env:ChancaySTSEnv",
    max_episode_steps=600,
)

__all__ = ["ChancaySTSEnv", "CARGO_PROFILES", "WIND_REGIMES"]
