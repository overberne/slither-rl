# pyright: reportUnknownMemberType=false
import torch
from slither_gym.spaces import Slither, SlitherSegment, Food, MinimapSector


def slither_features(slither: Slither) -> torch.Tensor:
    return torch.cat(
        [
            torch.from_numpy(slither['x']),
            torch.from_numpy(slither['y']),
            torch.from_numpy(slither['heading_cos']),
            torch.from_numpy(slither['heading_sin']),
            torch.from_numpy(slither['speed']),
            torch.from_numpy(slither['relative_heading_cos']),
            torch.from_numpy(slither['relative_heading_sin']),
            torch.from_numpy(slither['relative_speed']),
            torch.from_numpy(slither['length']),
            torch.from_numpy(slither['boosting'].astype('float32')),
        ],
        dim=-1,
    )


def segment_features(segment: SlitherSegment) -> torch.Tensor:
    return torch.cat(
        [
            torch.from_numpy(segment['x']),
            torch.from_numpy(segment['y']),
        ],
        dim=-1,
    )


def food_features(food: Food) -> torch.Tensor:
    return torch.cat(
        [
            torch.from_numpy(food['x']),
            torch.from_numpy(food['y']),
            torch.from_numpy(food['size']),
        ],
        dim=-1,
    )


def minimap_features(sector: MinimapSector) -> torch.Tensor:
    return torch.cat(
        [
            torch.from_numpy(sector['x']),
            torch.from_numpy(sector['y']),
        ],
        dim=-1,
    )
