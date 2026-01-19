from typing import Protocol, Any


class ArtifactStore(Protocol):
    def store(self, artifact: Any, name: str, type: str) -> None: ...
    def load(self, name: str, type: str) -> Any: ...


class NullArtifactStore:
    def store(self, artifact: Any, name: str, type: str) -> None:
        pass

    def load(self, name: str, type: str) -> Any:
        pass
