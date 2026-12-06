"""ChancayPort-RoboGym: Physical AI RL Environment for Megapuerto de Chancay."""

from gymnasium.envs.registration import register

from chancay_robogym.env import ChancaySTSEnv

register(
    id="ChancaySTS-v1",
    entry_point="chancay_robogym.env:ChancaySTSEnv",
    max_episode_steps=450,
)

__all__ = ["ChancaySTSEnv"]
