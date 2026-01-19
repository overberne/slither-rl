from typing import Protocol, Any


class SummaryWriter(Protocol):
    """
    Abstract logging interface for step-based metric and histogram logging.
    """

    def log(self, mapping: dict[str, Any], *, step: int | None = None) -> None:
        """Log a batch of scalar metrics or structured values.

        Parameters
        ----------
        mapping : dict[str, Any]
            Dictionary mapping metric names to values. Values are expected
            to be scalar-like or otherwise supported by the concrete
            implementation.
        step : int | None, optional
            Global step index to associate with the logged values. If None,
            the backend may choose an implicit or auto-incremented step.

        Notes
        -----
        - This method is intended as a convenience for logging multiple
          metrics at the same step.
        - Step semantics (e.g. monotonicity, overwriting) are backend-
          dependent.
        """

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
        - Concrete implementations may impose constraints on value shapes
          or data types.
        """

    def log_scalar(self, key: str, value: Any, *, step: int | None = None) -> None:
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
        - Intended for logging distributions such as action probabilities,
          gradients, or value estimates.
        """


class NullSummaryWriter:
    def log(self, mapping: dict[str, Any], *, step: int | None = None) -> None:
        pass

    def log_histogram(self, mapping: dict[str, Any], *, step: int | None = None) -> None:
        pass

    def log_scalar(self, key: str, value: Any, *, step: int | None = None):
        pass

    def log_scalar_histogram(self, key: str, values: Any, *, step: int | None = None) -> None:
        pass
