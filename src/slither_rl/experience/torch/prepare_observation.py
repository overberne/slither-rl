# pyright: reportUnknownMemberType=false
import torch
from slither_gym.spaces import Observation

from slither_rl.experience.features import D_FOOD, D_MINIMAP, D_SEGMENT
from slither_rl.experience.torch.features import (
    food_features,
    minimap_features,
    segment_features,
    slither_features,
)


def _prepare_entities(
    obs: Observation,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Prepare player + enemies as a single padded entity set for inference.
    """

    entities = [obs["player"]] + obs["enemies"]

    # Features
    entity_feats = torch.stack([slither_features(e) for e in entities])  # [E, D]
    E = entity_feats.shape[0]

    entity_mask = torch.ones((E,), dtype=torch.bool)

    entity_is_player = torch.zeros((E,), dtype=torch.bool)
    entity_is_player[0] = True

    # Segments
    seg_lists: list[torch.Tensor] = []
    for e in entities:
        if e["segments"]:
            seg_lists.append(torch.stack([segment_features(s) for s in e["segments"]]))
        else:
            seg_lists.append(torch.empty((0, D_SEGMENT)))

    max_segs = max((s.shape[0] for s in seg_lists), default=0)

    entity_segments = torch.zeros((E, max_segs, D_SEGMENT))
    entity_segment_mask = torch.zeros((E, max_segs), dtype=torch.bool)

    for i, segs in enumerate(seg_lists):
        n = segs.shape[0]
        if n > 0:
            entity_segments[i, :n] = segs
            entity_segment_mask[i, :n] = True

    # Add batch dimension (T = 1)
    return (
        entity_feats.unsqueeze(0),  # [1, E, D]
        entity_mask.unsqueeze(0),  # [1, E]
        entity_is_player.unsqueeze(0),  # [1, E]
        entity_segments.unsqueeze(0),  # [1, E, N_seg, D_seg]
        entity_segment_mask.unsqueeze(0),  # [1, E, N_seg]
    )


def prepare_observation(obs: Observation) -> dict[str, torch.Tensor]:
    """
    Prepare a single environment observation for model inference.

    This function converts a single environment observation into the same
    batched tensor structure produced by ``collate_rollout``, with a leading
    batch dimension of size one. It performs padding and mask construction for
    variable-length entity sets, ensuring that inference-time inputs are
    structurally identical to training-time inputs.

    Parameters
    ----------
    obs : Observation
        A single environment observation in native Python and NumPy format.

    Returns
    -------
    prepared_obs : dict[str, torch.Tensor]
        Batched observation dictionary suitable for direct input to the model.
        All tensors include a leading batch dimension of size one, and
        variable-length entities are accompanied by corresponding masks.

    Notes
    -----
    - This function contains no learnable parameters and performs no stochastic
      operations.
    - The returned structure is intended to be consumed by the same encoder
      used during training, without special-case logic for inference.
    """

    (
        entities,
        entity_mask,
        entity_is_player,
        entity_segments,
        entity_segment_mask,
    ) = _prepare_entities(obs)

    # Food
    if obs["food"]:
        food = torch.stack([food_features(f) for f in obs["food"]])
        food_mask = torch.ones((food.shape[0],), dtype=torch.bool)
    else:
        food = torch.empty((0, D_FOOD))
        food_mask = torch.empty((0,), dtype=torch.bool)

    food = food.unsqueeze(0)  # [1, N_food, D_food]
    food_mask = food_mask.unsqueeze(0)  # [1, N_food]

    # Minimap
    if obs["minimap"]:
        minimap = torch.stack([minimap_features(m) for m in obs["minimap"]])
        minimap_mask = torch.ones((minimap.shape[0],), dtype=torch.bool)
    else:
        minimap = torch.empty((0, D_MINIMAP))
        minimap_mask = torch.empty((0,), dtype=torch.bool)

    minimap = minimap.unsqueeze(0)  # [1, N_minimap, D_minimap]
    minimap_mask = minimap_mask.unsqueeze(0)  # [1, N_minimap]

    # Global scalars [1, D_globals]
    globals_ = torch.cat(
        [
            torch.from_numpy(obs["nearest_border_sin"]),
            torch.from_numpy(obs["nearest_border_cos"]),
            torch.from_numpy(obs["distance_to_border"]),
            torch.from_numpy(obs["time_since_last_decision"]),
        ]
    ).unsqueeze(0)

    return {
        # Entities
        "entities": entities,  # [1, E, D]
        "entity_mask": entity_mask,  # [1, E]
        "entity_is_player": entity_is_player,  # [1, E]
        # Segments
        "entity_segments": entity_segments,  # [1, E, N_seg, D_seg]
        "entity_segment_mask": entity_segment_mask,  # [1, E, N_seg]
        # Food
        "food": food,  # [1, N_food, D_food]
        "food_mask": food_mask,  # [1, N_food]
        # Minimap
        "minimap": minimap,  # [1, N_minimap, D_minimap]
        "minimap_mask": minimap_mask,  # [1, N_minimap]
        # Globals
        "globals": globals_,  # [1, D_globals]
    }
