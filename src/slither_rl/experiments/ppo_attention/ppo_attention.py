###
### WIP: PPO with Attention experiment recipe
###

from pathlib import Path
from typing import cast

import gymnasium as gym
import slither_gym
from lepel import Context, DependencyManager, checkpoint, run_pipeline, run_step
from lepel.cli import cli_args_to_config, default_argparser

from slither_rl.core.interfaces import ArtifactStore, SummaryWriter
from slither_rl.modules import FileSystemArtifactStore, TensorboardSummaryWriter
from slither_rl.steps import Eval, Train

# from slither_gym.wrappers.vector import UseTrigonometricVectorAction


def recipe(
    # From config
    num_train_steps: int,
    # From dependency manager
    output_dir: Path,
    dependencies: DependencyManager,
    context: Context,
):
    # create envs, agents, controllers, runners, buffers

    summary = TensorboardSummaryWriter(output_dir)
    artifacts = FileSystemArtifactStore(output_dir)

    dependencies.register_singleton(summary, SummaryWriter)
    dependencies.register_singleton(artifacts, ArtifactStore)

    context.global_step = 0
    context.episode_number = 0

    # Steps
    while context.global_step < num_train_steps:
        run_step(Train())

        checkpoint(f'train-iter-{context.episode_number}')
        # TODO: Purging is dangerous if we have not loaded the last global step
        # So: Add this as a post-checkpoint-loaded step
        summary.purge_steps_after(context.global_step)

        run_step(Eval())
        context.episode_number += 1


def _make_env() -> slither_gym.SlitherEnv:  # pyright: ignore[reportUnusedFunction]
    return cast(
        slither_gym.SlitherEnv,
        gym.make('slither_gym/Slither-v0'),  # pyright: ignore[reportUnknownMemberType]
    )


if __name__ == '__main__':
    argparser = default_argparser()
    namespace, rest_args = argparser.parse_known_args()

    # TODO: If output dir != . , auto increment the output dir

    run_pipeline(  # TODO: Rename to run_recipe
        recipe,
        output_dir=namespace.output_dir,
        config_file=namespace.config,
        checkpoint=namespace.checkpoint,
        save_git=namespace.save_git,
        **cli_args_to_config(rest_args),
    )
