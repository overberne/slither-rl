# pyright: reportUnknownMemberType=false
import torch

from slither_rl.experience.features import D_FOOD, D_MINIMAP, D_SEGMENT
from slither_rl.experience.torch.prepare_observation import prepare_observation
from tests.experience.torch.helpers import (
    make_food,
    make_minimap,
    make_observation,
    make_segment,
    make_slither,
)


def test_prepare_observation_minimal():
    """Minimal observation: player only, no entities of any other kind."""
    obs = make_observation(
        player=make_slither(),
    )

    out = prepare_observation(obs)

    # Entities
    assert out["entities"].shape[0] == 1  # batch
    assert out["entities"].shape[1] == 1  # player only

    assert out["entity_mask"].tolist() == [[True]]
    assert out["entity_is_player"].tolist() == [[True]]

    # Segments
    assert out["entity_segments"].shape[:3] == (1, 1, 0)
    assert out["entity_segment_mask"].shape == (1, 1, 0)

    # Food
    assert out["food"].shape == (1, 0, D_FOOD)
    assert out["food_mask"].shape == (1, 0)

    # Minimap
    assert out["minimap"].shape == (1, 0, D_MINIMAP)
    assert out["minimap_mask"].shape == (1, 0)

    # Globals
    assert out["globals"].shape[0] == 1
    assert out["globals"].ndim == 2


def test_prepare_observation_entities_and_player_flag():
    """Player must be first entity; enemies follow; flags must match."""
    player = make_slither()
    enemy1 = make_slither(x=0.1)
    enemy2 = make_slither(x=-0.2)

    obs = make_observation(
        player=player,
        enemies=[enemy1, enemy2],
    )

    out = prepare_observation(obs)

    assert out["entities"].shape[1] == 3
    assert out["entity_mask"].tolist() == [[True, True, True]]
    assert out["entity_is_player"].tolist() == [[True, False, False]]


def test_prepare_observation_variable_segments_padding():
    """Segment padding and masks must match the longest entity."""
    player = make_slither(
        segments=[
            make_segment(0.0, 0.0),
            make_segment(0.1, 0.1),
        ]
    )

    enemy = make_slither(
        segments=[
            make_segment(-0.1, 0.0),
        ]
    )

    obs = make_observation(
        player=player,
        enemies=[enemy],
    )

    out = prepare_observation(obs)

    # Two entities, max 2 segments
    assert out["entity_segments"].shape == (1, 2, 2, D_SEGMENT)

    mask = out["entity_segment_mask"].tolist()  # pyright: ignore[reportUnknownVariableType]
    assert mask == [
        [
            [True, True],  # player
            [True, False],  # enemy padded
        ]
    ]


def test_prepare_observation_food_and_minimap():
    """Food and minimap lists should stack correctly with masks."""
    obs = make_observation(
        player=make_slither(),
        food=[
            make_food(0.1, 0.2, 0.3),
            make_food(-0.2, 0.0, 0.1),
        ],
        minimap=[
            make_minimap(0.5, -0.5),
        ],
    )

    out = prepare_observation(obs)

    # Food
    assert out["food"].shape == (1, 2, D_FOOD)
    assert out["food_mask"].tolist() == [[True, True]]

    # Minimap
    assert out["minimap"].shape == (1, 1, D_MINIMAP)
    assert out["minimap_mask"].tolist() == [[True]]


def test_prepare_observation_tensor_types():
    """All outputs must be torch tensors with expected dtypes."""
    obs = make_observation(player=make_slither())
    out = prepare_observation(obs)

    for key, value in out.items():
        assert isinstance(value, torch.Tensor), f"{key} is not a tensor"

    assert out["entity_mask"].dtype == torch.bool
    assert out["entity_is_player"].dtype == torch.bool
    assert out["entity_segment_mask"].dtype == torch.bool
    assert out["food_mask"].dtype == torch.bool
    assert out["minimap_mask"].dtype == torch.bool
