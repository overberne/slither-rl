from typing import Any, Protocol


class Agent[TObservation, TAction](Protocol):
    """
    An agent that can act in an environment based on observations.

    Agnostic to the specific types of observations and actions used,
    and to the underlying model or policy implementation.
    """

    def act(self, observation: TObservation) -> tuple[TAction, dict[str, Any]]: ...
