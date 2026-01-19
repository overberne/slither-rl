import os
import tempfile
from typing import Any

import cloudpickle as pickle

try:
    import wandb
except ImportError:
    wandb = None


class WandBRun:
    """Weights & Biases–backed implementation of a step-based summary writer
    and artifact store.

    This class provides a thin, opinionated wrapper around the W&B run API,
    exposing a minimal logging surface suitable for deterministic training
    loops while also supporting persistence of arbitrary Python objects via
    W&B artifacts.

    Design assumptions
    ------------------
    - Exactly one active W&B run is owned by each instance
    - Global step management is handled externally by the caller
    - Artifact payloads are cloudpickle-serializable Python objects
    - Each artifact contains exactly one file named ``artifact.pkl``

    Notes
    -----
    - Artifact versioning, immutability, and storage are fully delegated to
      W&B.
    - This class does not manage artifact aliases beyond resolving ``:latest``
      during loading.
    """

    def __init__(
        self,
        entity: str | None = None,
        project: str | None = None,
        dir: str | None = None,
        id: str | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize and start a W&B run.

        Parameters
        ----------
        entity : str | None, optional
            W&B entity (user or organization). If None, the default configured
            entity is used.
        project : str | None, optional
            W&B project name. If None, the default project is used.
        dir : str | None, optional
            Local directory where W&B run data and metadata are written.
        id : str | None, optional
            Explicit run ID. Supplying an existing ID allows resuming a run
            when used in conjunction with appropriate ``resume`` settings.
        name : str | None, optional
            Human-readable run name shown in the W&B UI.
        **kwargs : Any
            Additional keyword arguments forwarded directly to ``wandb.init``.

        Notes
        -----
        - Calling this constructor immediately creates or resumes a W&B run.
        - Run lifecycle termination (via ``wandb.finish``) is not managed
          automatically by this class.
        """
        if wandb is None:
            raise RuntimeError('WandB is required')
        self._run = wandb.init(entity=entity, project=project, dir=dir, id=id, name=name, **kwargs)

    def finish(self, exit_code: int | None = None) -> None:
        """Finish the run and upload any remaining data, optionally passing an exit code.

        Parameters
        ----------
        exit_code : int | None, optional
            Integer indicating the run's exit status. Use 0 for success,
            any other value marks the run as failed, by default None
        """
        self._run.finish(exit_code=exit_code)

    def log(self, mapping: dict[str, Any], *, step: int | None = None) -> None:
        """Log a batch of scalar metrics or structured values.

        Parameters
        ----------
        mapping : dict[str, Any]
            Dictionary mapping metric names to values. Values must be
            serializable by W&B (e.g. scalars, lists, NumPy arrays, or W&B
            value types).
        step : int | None, optional
            Global step index to associate with the logged values. If None,
            W&B will use its internal step counter.

        Notes
        -----
        - When ``step`` is provided, it overrides W&B's internal step
          management and must be monotonically increasing across calls.
        - This method is suitable for deterministic training loops that
          explicitly manage step state.
        """
        self._run.log(mapping, step)

    def log_histogram(self, mapping: dict[str, Any], *, step: int | None = None) -> None:
        """Log a batch of histogram-valued metrics.

        Parameters
        ----------
        mapping : dict[str, Any]
            Dictionary mapping metric names to collections of values
            representing distributions (e.g. arrays, tensors, lists).
        step : int | None, optional
            Global step index to associate with the histograms.

        Notes
        -----
        - Each value in ``mapping`` is wrapped in ``wandb.Histogram`` before
          logging.
        """
        if wandb is None:
            raise RuntimeError('WandB is required')
        histograms = {key: wandb.Histogram(values) for key, values in mapping.items()}
        self._run.log(histograms, step)

    def log_scalar(self, key: str, value: Any, *, step: int | None = None):
        """Log a single scalar metric.

        Parameters
        ----------
        key : str
            Metric name.
        value : Any
            Scalar value to log.
        step : int | None, optional
            Global step index to associate with the metric.

        Notes
        -----
        - This is a convenience wrapper around ``log`` for single-key cases.
        """
        self._run.log({key: value}, step)

    def log_scalar_histogram(self, key: str, values: Any, *, step: int | None = None) -> None:
        """Log a single histogram-valued metric.

        Parameters
        ----------
        key : str
            Metric name.
        values : Any
            Collection of values representing a distribution.
        step : int | None, optional
            Global step index to associate with the histogram.

        Notes
        -----
        - Internally wraps ``values`` in ``wandb.Histogram``.
        - Common use cases include logging action distributions, gradients,
          advantages, or value estimates.
        """
        if wandb is None:
            raise RuntimeError('WandB is required')
        self._run.log({key: wandb.Histogram(values)}, step)

    def store(self, artifact: Any, name: str, type: str) -> None:
        """Persist a Python object as a W&B artifact.

        The object is serialized using `cloudpickle` and stored as a single
        file named `artifact.pkl` within the artifact.

        Parameters
        ----------
        artifact : Any
            Arbitrary Python object to persist. Must be cloudpickle-serializable.
        name : str
            Artifact name (without version). W&B will automatically
            version the artifact on each call.
        type : str
            Artifact type (e.g., "model", "dataset", "checkpoint").

        Raises
        ------
        cloudpickle.PicklingError
            If the object cannot be serialized.
        OSError
            If the temporary file cannot be written.

        Notes
        -----
        - Each call creates a new artifact version.
        - No aliases (e.g., "latest") are explicitly set here.
        """
        if wandb is None:
            raise RuntimeError('WandB is required')
        wandb_artifact = wandb.Artifact(name=name, type=type)

        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = os.path.join(tmpdir, 'artifact.pkl')

            with open(file_path, 'wb') as f:
                pickle.dump(artifact, f)  # type: ignore

            wandb_artifact.add_file(file_path, name='artifact.pkl')
            self._run.log_artifact(wandb_artifact)

    def load(self, name: str, type: str) -> Any:
        """Load and return a Python object previously stored as a W&B artifact.

        The artifact is resolved using the `:latest` alias and is expected
        to contain a file named `artifact.pkl` created by `store`.

        Parameters
        ----------
        name : str
            Artifact name (without version).
        type : str
            Artifact type. Must match the type used during storage.

        Returns
        -------
        Any
            The deserialized Python object originally passed to `store`.

        Raises
        ------
        FileNotFoundError
            If the artifact does not contain `artifact.pkl`.
        cloudpickle.UnpicklingError
            If the stored file cannot be deserialized.
        wandb.errors.CommError
            If the artifact cannot be resolved or downloaded.

        Notes
        -----
        - The artifact is downloaded to a local cache directory managed by W&B.
        - Using `:latest` means results are not reproducible unless
          artifact versions are pinned externally.
        """
        artifact_ref = f'{self._run.entity}/{self._run.project}/{name}:latest'
        artifact = self._run.use_artifact(artifact_ref, type=type)

        artifact_dir = artifact.download()
        file_path = os.path.join(artifact_dir, 'artifact.pkl')

        with open(file_path, 'rb') as f:
            return pickle.load(f)
