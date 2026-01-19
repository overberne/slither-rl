import numpy as np
from slither_gym.spaces import Action, Food, MinimapSector, Observation, Slither, SlitherSegment


def arr(value: float) -> np.ndarray:
    """Convenience helper for scalar float arrays."""
    return np.array([value], dtype=np.float32)


def make_segment(x: float, y: float) -> SlitherSegment:
    return {
        "x": arr(x),
        "y": arr(y),
    }


def make_slither(
    *,
    x: float = 0.0,
    y: float = 0.0,
    heading_cos: float = 1.0,
    heading_sin: float = 0.0,
    speed: float = 0.0,
    rel_heading_cos: float = 1.0,
    rel_heading_sin: float = 0.0,
    rel_speed: float = 0.0,
    length: float = 0.5,
    boosting: int = 0,
    segments: list[SlitherSegment] | None = None,
) -> Slither:
    return {
        "x": arr(x),
        "y": arr(y),
        "heading_cos": arr(heading_cos),
        "heading_sin": arr(heading_sin),
        "speed": arr(speed),
        "relative_heading_cos": arr(rel_heading_cos),
        "relative_heading_sin": arr(rel_heading_sin),
        "relative_speed": arr(rel_speed),
        "length": arr(length),
        "boosting": np.array([boosting], dtype=np.int8),
        "segments": segments or [],
    }


def make_food(x: float, y: float = 0.0, size: float = 0.1) -> Food:
    return {
        "x": arr(x),
        "y": arr(y),
        "size": arr(size),
    }


def make_minimap(x: float, y: float = 0.0) -> MinimapSector:
    return {
        "x": arr(x),
        "y": arr(y),
    }


def make_observation(
    *,
    player: Slither | None = None,
    enemies: list[Slither] | None = None,
    food: list[Food] | None = None,
    minimap: list[MinimapSector] | None = None,
) -> Observation:
    return {
        "player": player or make_slither(),
        "enemies": enemies or [],
        "food": food or [],
        "minimap": minimap or [],
        "nearest_border_sin": arr(0.0),
        "nearest_border_cos": arr(1.0),
        "distance_to_border": arr(0.5),
        "time_since_last_decision": arr(0.1),
    }


def make_action() -> Action:
    return {
        "heading_cos": arr(1.0),
        "heading_sin": arr(0.0),
        "boost": np.array([0], dtype=np.int8),
    }
