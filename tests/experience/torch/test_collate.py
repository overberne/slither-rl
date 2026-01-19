# pyright: reportUnknownMemberType=false
import torch

from slither_rl.experience import Trajectory
from slither_rl.experience.features import D_FOOD, D_MINIMAP, D_SEGMENT
from slither_rl.experience.torch.collate import collate_trajectory
from tests.experience.torch.helpers import (
    make_action,
    make_food,
    make_minimap,
    make_observation,
    make_segment,
    make_slither,
)


def test_collate_trajectory_minimal():
    """Single-step trajectory with only player entities."""
    trajectory: Trajectory = {
        "observations": [make_observation()],
        "actions": [make_action()],
        "rewards": [1.0],
        "terminated": [False],
        "truncated": [False],
    }

    batch = collate_trajectory(trajectory)

    # Time dimension
    assert batch["entities"].shape[0] == 1

    # Entities
    assert batch["entities"].shape[1] == 1
    assert batch["entity_mask"].tolist() == [[True]]
    assert batch["entity_is_player"].tolist() == [[True]]

    # Segments
    assert batch["entity_segments"].shape == (1, 1, 0, D_SEGMENT)
    assert batch["entity_segment_mask"].shape == (1, 1, 0)

    # Food / minimap
    assert batch["food"].shape == (1, 0, D_FOOD)
    assert batch["minimap"].shape == (1, 0, D_MINIMAP)

    # Scalars
    assert batch["globals"].shape[0] == 1

    # Episode signals
    assert batch["rewards"].tolist() == [1.0]
    assert batch["terminated"].tolist() == [False]
    assert batch["truncated"].tolist() == [False]


def test_collate_trajectory_variable_entities_over_time():
    """Entity padding must respect max entities across timesteps."""
    obs_t0 = make_observation(
        enemies=[make_slither()],
    )
    obs_t1 = make_observation(
        enemies=[make_slither(), make_slither()],
    )

    traj = {
        "observations": [obs_t0, obs_t1],
        "actions": [make_action(), make_action()],
        "rewards": [0.0, 1.0],
        "terminated": [False, True],
        "truncated": [False, False],
    }

    batch = collate_trajectory(traj)

    # T = 2, E = 3 (player + 2 enemies)
    assert batch["entities"].shape[:2] == (2, 3)

    # Entity mask varies by timestep
    assert batch["entity_mask"].tolist() == [
        [True, True, False],
        [True, True, True],
    ]

    # Player always index 0
    assert batch["entity_is_player"].tolist() == [
        [True, False, False],
        [True, False, False],
    ]


def test_collate_trajectory_segments_padding():
    """Segments padded to max across all entities and timesteps."""
    obs_t0 = make_observation(
        enemies=[
            make_slither(segments=[make_segment(0.0, 0.0)]),
        ],
    )
    obs_t1 = make_observation(
        enemies=[
            make_slither(
                segments=[
                    make_segment(0.0, 0.0),
                    make_segment(0.1, 0.1),
                ]
            ),
        ],
    )

    traj = {
        "observations": [obs_t0, obs_t1],
        "actions": [make_action(), make_action()],
        "rewards": [0.0, 0.0],
        "terminated": [False, False],
        "truncated": [False, False],
    }

    batch = collate_trajectory(traj)

    # Max segments = 2
    assert batch["entity_segments"].shape == (2, 2, 2, D_SEGMENT)

    mask = batch["entity_segment_mask"].tolist()  # pyright: ignore[reportUnknownVariableType]

    # t0: player has 0 segs, enemy has 1
    assert mask[0][0] == [False, False]
    assert mask[0][1] == [True, False]

    # t1: enemy has 2
    assert mask[1][1] == [True, True]


def test_collate_trajectory_food_and_minimap_padding():
    """Food and minimap padded independently per timestep."""
    obs_t0 = make_observation(
        food=[make_food(0.1)],
        minimap=[],
    )
    obs_t1 = make_observation(
        food=[make_food(0.1), make_food(0.2)],
        minimap=[make_minimap(0.0)],
    )

    traj = {
        "observations": [obs_t0, obs_t1],
        "actions": [make_action(), make_action()],
        "rewards": [0.0, 0.0],
        "terminated": [False, False],
        "truncated": [False, False],
    }

    batch = collate_trajectory(traj)

    assert batch["food"].shape == (2, 2, D_FOOD)
    assert batch["food_mask"].tolist() == [
        [True, False],
        [True, True],
    ]

    assert batch["minimap"].shape == (2, 1, D_MINIMAP)
    assert batch["minimap_mask"].tolist() == [
        [False],
        [True],
    ]


def test_collate_trajectory_actions_and_aux_vars():
    """Actions and auxiliary policy variables must be stacked correctly."""
    traj = {
        "observations": [make_observation(), make_observation()],
        "actions": [make_action(), make_action()],
        "rewards": [1.0, 2.0],
        "terminated": [False, True],
        "truncated": [False, False],
        "log_prob": [-0.1, -0.2],
        "value": [0.5, 0.6],
    }

    batch = collate_trajectory(traj)

    # Actions
    assert batch["heading_cos"].shape == (2, 1)
    assert batch["heading_sin"].shape == (2, 1)
    assert batch["boost"].shape == (2, 1)

    # Auxiliary variables
    assert torch.allclose(batch["log_prob"], torch.tensor([-0.1, -0.2]))
    assert torch.allclose(batch["value"], torch.tensor([0.5, 0.6]))


def test_collate_trajectory_tensor_types():
    """All outputs must be torch tensors with correct boolean masks."""
    traj = {
        "observations": [make_observation()],
        "actions": [make_action()],
        "rewards": [0.0],
        "terminated": [False],
        "truncated": [False],
    }

    batch = collate_trajectory(traj)

    for k, v in batch.items():
        assert isinstance(v, torch.Tensor), f"{k} is not a tensor"

    assert batch["entity_mask"].dtype == torch.bool
    assert batch["entity_is_player"].dtype == torch.bool
    assert batch["entity_segment_mask"].dtype == torch.bool
    assert batch["food_mask"].dtype == torch.bool
    assert batch["minimap_mask"].dtype == torch.bool
