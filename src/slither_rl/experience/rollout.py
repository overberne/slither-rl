from typing import Any, cast

from slither_gym import Action, Observation, SlitherEnv
from tqdm import tqdm

from slither_rl.core import GlobalStep
from slither_rl.core.interfaces import SummaryWriter
from slither_rl.experience.agent import Agent
from slither_rl.experience.trajectory import Trajectory


def collect_rollout(
    env: SlitherEnv,
    agent: Agent[Observation, Action],
    global_step: GlobalStep,
    writer: SummaryWriter,
    rollout_length: int,
) -> Trajectory:
    """
    Collect a fixed-length rollout from the environment using the given agent.

    This function steps through the environment for a specified number of
    timesteps, resetting the environment whenever an episode terminates or is
    truncated. At each step, the agent is queried for an action and any
    auxiliary policy variables, all of which are recorded into a transition
    buffer. Environment ``info`` dictionaries returned by ``reset`` are logged
    to the provided summary writer. The environment is closed after the rollout
    is complete.

    Parameters
    ----------
    env : SlitherEnv
        The environment from which to collect experience.
    agent : Agent[Observation, Action]
        The agent used to select actions, and returning an action and
         a dictionary of policy-related variables.
    global_step : GlobalStep
        Global step counter used to track the current timestep.
    writer : SummaryWriter
        Summary writer used to log environment ``info`` dictionaries on episode
        resets.
    rollout_length : int
        The total number of environment steps to collect. Must be a positive
        integer.

    Returns
    -------
    transitions : Trajectory
        A dictionary of rollout data, where each key maps to a list of length
        ``rollout_length``. At minimum, the dictionary contains:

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

        Additionally, for each key returned in the agent's ``policy_vars``
        dictionary, a corresponding entry is added to ``transitions`` containing
        the per-step values of that variable.

    Raises
    ------
    ValueError
        If ``rollout_length`` is less than or equal to zero.

    Notes
    -----
    - The environment is automatically reset whenever ``terminated`` or
      ``truncated`` is ``True``.
    - The environment is closed exactly once, after all rollout steps are
      collected.
    - No guarantees are made about episode boundaries within the rollout; a
      single rollout may span multiple episodes.
    """
    if rollout_length <= 0:
        raise ValueError('Rollout length must be positive.')

    obs = cast(Observation, None)  # Shuts up pyright, will be set in loop
    terminated = truncated = True
    transitions: dict[str, list[Any]] = {
        'observations': [],
        'actions': [],
        'rewards': [],
        'terminated': [],
        'truncated': [],
    }
    progress_bar = tqdm(
        global_step(rollout_length),
        unit='step',
        desc='Rollout',
        leave=False,
        dynamic_ncols=True,
    )

    for step in progress_bar:
        if terminated or truncated:
            obs, info = env.reset()
            writer.log(info, step=step)

        action, policy_vars = agent.act(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)

        transitions['observations'].append(obs)
        transitions['actions'].append(action)
        transitions['rewards'].append(reward)
        transitions['terminated'].append(terminated)
        transitions['truncated'].append(truncated)
        for key in policy_vars.keys():
            transitions.setdefault(key, []).append(policy_vars[key])

        obs = next_obs

        # Update progress bar postfix
        postfix = {'reward': f'{reward:.2f}'}
        if 'value' in policy_vars:
            postfix['value'] = f'{policy_vars["value"]:.2f}'
        progress_bar.set_postfix(postfix)  # pyright: ignore[reportUnknownMemberType]

    env.close()
    return transitions
