from pathlib import Path
from typing import Any

from torch.utils.tensorboard import SummaryWriter


class TensorboardSummaryWriter:
    """TensorBoard-backed implementation of the `SummaryWriter` logging interface.

    This class provides a thin adapter over `torch.utils.tensorboard.SummaryWriter`
    to match the common logging API used by training loops and other logging
    backends (e.g. W&B).

    Parameters
    ----------
    log_dir : pathlib.Path
        Directory where TensorBoard event files will be written.
    filename_suffix : str
        Suffix added to all event filenames in the log_dir directory, by default ''.

    Notes
    -----
    - Scalar metrics are logged using `add_scalar`.
    - Histogram metrics are logged using `add_histogram`.
    - Step purging is supported via reinitialization of the underlying
      TensorBoard writer.
    """

    def __init__(self, log_dir: Path, filename_suffix: str = '') -> None:
        """Initialize a TensorBoard summary writer.

        Parameters
        ----------
        log_dir : pathlib.Path
            Directory where TensorBoard event files will be written.
        filename_suffix : str | None
            Suffix added to all event filenames in the log_dir directory, by default None.
        """
        self._writer = SummaryWriter(log_dir=log_dir, filename_suffix=filename_suffix)

    def log(self, mapping: dict[str, Any], *, step: int | None = None) -> None:
        """Log a batch of scalar metrics.

        Parameters
        ----------
        mapping : dict[str, Any]
            Dictionary mapping metric names to scalar values.
        step : int | None, optional
            Global step index to associate with the metrics.
        """
        for key, value in mapping.items():
            self._writer.add.add_scalar(key, value, step)  # type: ignore

    def log_histogram(self, mapping: dict[str, Any], *, step: int | None = None) -> None:
        """Log a batch of histogram-valued metrics.

        Parameters
        ----------
        mapping : dict[str, Any]
            Dictionary mapping metric names to collections of values.
        step : int | None, optional
            Global step index to associate with the histograms.
        """
        for key, values in mapping.items():
            self._writer.add_histogram(key, values, step)  # type: ignore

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
        """
        self._writer.add_scalar(key, value, step)  # type: ignore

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
        """
        self._writer.add_histogram(key, values, step)  # type: ignore

    def purge_steps_after(self, step: int) -> None:
        """Discard all logged events at or after a given step and continue logging.

        This method reinitializes the underlying TensorBoard writer using
        TensorBoard's `purge_step` mechanism.

        Parameters
        ----------
        step : int
            Last valid step to keep. All events with step values greater
            than this will be purged.

        Notes
        -----
        - This mirrors TensorBoard's file-based semantics and is useful when
          resuming from a checkpoint taken at an earlier step.
        - After calling this method, subsequent logs should use step values
          strictly greater than `step`.
        """
        self._writer = SummaryWriter(
            self._writer.log_dir,  # pyright: ignore[reportUnknownMemberType]
            purge_step=step + 1,
        )
