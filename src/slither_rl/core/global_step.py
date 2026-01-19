from typing import Any


class GlobalStep:
    """
    Monotonically increasing global step counter.

    The counter can be advanced either explicitly via :meth:`inc` or
    implicitly by iterating over the next ``n`` steps using a
    range-like call interface.

    Parameters
    ----------
    initial_step : int, optional
        Initial value of the global step counter. Must be non-negative.
        Default is ``0``.
    """

    def __init__(self, initial_step: int = 0) -> None:
        if initial_step < 0:
            raise ValueError('initial_step must be non-negative')
        self._step: int = initial_step

    @property
    def value(self) -> int:
        """
        Current value of the global step.

        Returns
        -------
        int
            The current step value without modifying the counter.
        """
        return self._step

    def inc(self, n: int = 1) -> int:
        """
        Increment the global step counter.

        Parameters
        ----------
        n : int, optional
            Number of steps to increment by. Must be non-negative.
            Default is ``1``.

        Returns
        -------
        int
            The updated global step value.

        Raises
        ------
        ValueError
            If ``n`` is negative.
        """
        if n < 0:
            raise ValueError('n must be non-negative')
        self._step += n
        return self._step

    def __call__(self, n: int) -> range:
        """
        Iterate over the next ``n`` global steps.

        This method behaves similarly to ``range(n)``, but advances
        the internal global step counter as a side effect.

        Parameters
        ----------
        n : int
            Number of steps to iterate over. Must be non-negative.

        Returns
        -------
        range
            A range object starting from the current global step.

        Raises
        ------
        ValueError
            If ``n`` is negative.
        """
        if n < 0:
            raise ValueError('n must be non-negative')

        start = self._step
        end = start + n
        self._step = end
        return range(start, end)

    def state_dict(self) -> dict[str, Any]:
        """
        Serialize the state of the global step counter.

        Returns
        -------
        dict[str, Any]
            Dictionary containing the current global step.
        """
        return {'step': self._step}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """
        Restore the state of the global step counter.

        Parameters
        ----------
        state_dict : dict[str, Any]
            State dictionary produced by :meth:`state_dict`.

        Raises
        ------
        ValueError
            If the state dictionary does not contain a valid step value.
        """
        step = state_dict.get('step')
        if not isinstance(step, int) or step < 0:
            raise ValueError('state_dict["step"] must be a non-negative int')
        self._step = step
