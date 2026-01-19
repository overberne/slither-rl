# pyright: reportUnknownMemberType=false
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from slither_gym import Action, Observation

from slither_rl.experience.features import D_FOOD, D_MINIMAP, D_SEGMENT
from slither_rl.experience.torch.features import (
    food_features,
    minimap_features,
    segment_features,
    slither_features,
)
from slither_rl.experience.trajectory import Trajectory


def _pad_tensor_list(
    tensors: list[torch.Tensor],
    pad_value: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pad a list of [N_i, D] tensors into a batch [B, N_max, D] with a mask.

    Each input tensor may have a different first-dimension length ``N_i`` but
    must share the same feature dimension ``D``. Shorter tensors are padded
    along the first dimension up to ``N_max = max(N_i)`` using ``pad_value``.

    A boolean mask is returned to indicate which entries correspond to valid
    (non-padded) elements.

    Returns empty tensors if all inputs are empty.

    Parameters
    ----------
    tensors : list of torch.Tensor
        List of 2D tensors with shape ``(N_i, D)``, where ``N_i`` may vary
        between tensors but ``D`` must be the same for all. Tensors may be
        empty (i.e., ``N_i == 0``).
    pad_value : float, optional
        Value used to pad shorter tensors along the first dimension.
        Default is ``0.0``.

    Returns
    -------
    padded : torch.Tensor
        A tensor of shape ``(B, N_max, D)``, where ``B`` is the number of input
        tensors and ``N_max`` is the maximum ``N_i`` across inputs. Entries
        beyond the original length of each tensor are filled with
        ``pad_value``.
    mask : torch.Tensor
        A boolean tensor of shape ``(B, N_max)`` indicating valid (True)
        elements corresponding to the original tensor values and False for
        padded positions.

    Raises
    ------
    ValueError
        If ``tensors`` is an empty list.

    Notes
    -----
    This function assumes all input tensors have the same feature dimension
    ``D``. No explicit check is performed beyond indexing the first tensor.

    Examples
    --------
    >>> t1 = torch.randn(3, 4)
    >>> t2 = torch.randn(1, 4)
    >>> padded, mask = pad_tensor_list([t1, t2])
    >>> padded.shape
    torch.Size([2, 3, 4])
    >>> mask
    tensor([[ True,  True,  True],
            [ True, False, False]])
    """
    B = len(tensors)

    if B == 0:
        raise ValueError("pad_tensor_list expects at least one element")

    lengths = [t.shape[0] for t in tensors]
    max_len = max(lengths)

    D = tensors[0].shape[1]

    padded = torch.full((B, max_len, D), pad_value)
    mask = torch.zeros((B, max_len), dtype=torch.bool)

    for i, t in enumerate(tensors):
        if t.numel() == 0:
            continue
        padded[i, : t.shape[0]] = t
        mask[i, : t.shape[0]] = True

    return padded, mask


def _collate_entities(
    observations: list[Observation],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collate player + enemies into a single entity tensor with segments.
    """
    T = len(observations)
    entity_feats_per_t: list[torch.Tensor] = []
    entity_segs_per_t: list[list[torch.Tensor]] = []

    for obs in observations:
        entities = [obs["player"]] + obs["enemies"]

        # Entity features
        feats = torch.stack([slither_features(e) for e in entities])
        entity_feats_per_t.append(feats)

        # Entity segments
        segs_per_entity: list[torch.Tensor] = []
        for e in entities:
            if e["segments"]:
                segs_per_entity.append(torch.stack([segment_features(s) for s in e["segments"]]))
            else:
                segs_per_entity.append(torch.empty((0, D_SEGMENT)))
        entity_segs_per_t.append(segs_per_entity)

    # Pad entities
    entity_feats, entity_mask = _pad_tensor_list(entity_feats_per_t)
    E = entity_feats.shape[1]

    entity_is_player = torch.zeros((T, E), dtype=torch.bool)
    entity_is_player[:, 0] = True

    # Pad segments
    max_segs = max(
        (seg.shape[0] for t in entity_segs_per_t for seg in t),
        default=0,
    )

    seg_dim = 2
    entity_segments = torch.zeros((T, E, max_segs, seg_dim))
    entity_segment_mask = torch.zeros((T, E, max_segs), dtype=torch.bool)

    for t in range(T):
        for e, segs in enumerate(entity_segs_per_t[t]):
            n = segs.shape[0]
            if n > 0:
                entity_segments[t, e, :n] = segs
                entity_segment_mask[t, e, :n] = True

    return (
        entity_feats,
        entity_mask,
        entity_is_player,
        entity_segments,
        entity_segment_mask,
    )


def _collate_food(observations: list[Observation]) -> tuple[torch.Tensor, torch.Tensor]:
    return _pad_tensor_list(
        [
            (
                torch.stack([food_features(f) for f in obs["food"]])
                if obs["food"]
                else torch.empty((0, D_FOOD))
            )
            for obs in observations
        ]
    )


def _collate_minimap(observations: list[Observation]) -> tuple[torch.Tensor, torch.Tensor]:
    return _pad_tensor_list(
        [
            (
                torch.stack([minimap_features(m) for m in obs["minimap"]])
                if obs["minimap"]
                else torch.empty((0, D_MINIMAP))
            )
            for obs in observations
        ]
    )


def _collate_globals(observations: list[Observation]) -> torch.Tensor:
    return torch.stack(
        [
            torch.cat(
                [
                    torch.from_numpy(obs["nearest_border_sin"]),
                    torch.from_numpy(obs["nearest_border_cos"]),
                    torch.from_numpy(obs["distance_to_border"]),
                    torch.from_numpy(obs["time_since_last_decision"]),
                ]
            )
            for obs in observations
        ]
    )


def _collate_actions(actions: list[Action]) -> dict[str, torch.Tensor]:
    return {
        k: torch.stack([torch.from_numpy(cast(NDArray[np.float32], a[k])) for a in actions])
        for k in Action.__required_keys__
    }


def collate_trajectory(transitions: Trajectory) -> dict[str, torch.Tensor]:
    """
    Collate a trajectory of transitions into batched tensor representations.

    This function converts the list-based output of ``collect_rollout`` into
    a nested dictionary of batched tensors suitable for model training. It
    handles variable-length entity sets by padding along entity dimensions and
    constructing explicit boolean masks for attention-based encoders.

    The resulting batch preserves the temporal ordering of the trajectory and
    introduces a leading batch (or time) dimension of size ``T``, where
    ``T`` is the trajectory length.

    Parameters
    ----------
    transitions : Trajectory
        Trajectory data as returned by ``collect_rollout``. All lists are expected
        to have equal length.

    Returns
    -------
    batch : dict[str, torch.Tensor]
        Dictionary containing collated tensors.

        - Batched observation tensors with explicit padding and masks for
          variable-length entities.
        - Batched action tensors.
        - Reward and termination flag tensors.
        - Batched auxiliary policy variables, if present.

        All tensors include a leading dimension corresponding to trajectory
        timestep.

    Notes
    -----
    - Variable-length entity collections (e.g., enemies, food, segments) are
      padded to the maximum size observed within the trajectory.
    - Boolean masks indicate which entries correspond to valid entities.
    - No device placement or gradient control is performed by this function.
    """
    observations: list[Observation] = transitions["observations"]
    actions: list[Action] = transitions["actions"]

    (
        entities,
        entity_mask,
        entity_is_player,
        entity_segments,
        entity_segment_mask,
    ) = _collate_entities(observations)

    food, food_mask = _collate_food(observations)
    minimap, minimap_mask = _collate_minimap(observations)
    globals_ = _collate_globals(observations)
    action_batch = _collate_actions(actions)

    batch: dict[str, torch.Tensor] = {
        # Entities
        "entities": entities,  # [T, E, D]
        "entity_mask": entity_mask,  # [T, E]
        "entity_is_player": entity_is_player,  # [T, E]
        # Segments
        "entity_segments": entity_segments,  # [T, E, N_seg, D_seg]
        "entity_segment_mask": entity_segment_mask,  # [T, E, N_seg]
        # Food
        "food": food,  # [T, N_food, D_food]
        "food_mask": food_mask,  # [T, N_food]
        # Minimap
        "minimap": minimap,  # [T, N_minimap, D_minimap]
        "minimap_mask": minimap_mask,  # [T, N_minimap]
        # Globals
        "globals": globals_,  # [T, D_globals]
        # Episode signals
        "rewards": torch.tensor(transitions["rewards"], dtype=torch.float32),
        "terminated": torch.tensor(transitions["terminated"]),
        "truncated": torch.tensor(transitions["truncated"]),
    }

    batch.update(action_batch)

    # Policy / auxiliary variables
    for k, v in transitions.items():
        if k not in batch and k not in {
            "observations",
            "actions",
            "rewards",
            "terminated",
            "truncated",
        }:
            batch[k] = torch.tensor(v)

    return batch
