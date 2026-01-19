from typing import Any
from lepel import PipelineStep


class Eval(PipelineStep):
    def __init__(self) -> None:
        super().__init__()

    def run(self, *args: Any, **kwargs: Any) -> None:
        return
