from typing import Any, TypedDict

from slither_gym import Action, Observation


class TrajectoryBase(TypedDict):
    observations: list[Observation]
    actions: list[Action]
    rewards: list[float]
    terminated: list[bool]
    truncated: list[bool]


Trajectory = TrajectoryBase | dict[str, list[Any]]
"""A dictionary representing a trajectory of experience collected.
Each key maps to a list of values corresponding to each timestep in the
trajectory. At minimum, the dictionary contains:
- ``"observations"`` : list of Observation
  Observations before each action is taken.
- ``"actions"`` : list of Action
    Actions selected by the agent.
- ``"rewards"`` : list of float
    Rewards returned by the environment.
- ``"terminated"`` : list of bool
    Episode termination flags.
- ``"truncated"`` : list of bool
    Episode truncation flags.

Additional keys may be included to store auxiliary policy variables
(e.g., log probabilities, value estimates) as needed.
"""
