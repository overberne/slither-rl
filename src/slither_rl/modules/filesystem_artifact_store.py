from pathlib import Path
from typing import Any


class FileSystemArtifactStore:
    def __init__(
        self,
        output_dir: Path,
        **kwargs: Any,
    ) -> None:
        pass

    def store(self, artifact: Any, name: str, type: str) -> None:
        pass

    def load(self, name: str, type: str) -> Any:
        pass
