from typing import Any, TypeVar, cast, overload

import torch

T = TypeVar("T", covariant=True)


@overload
def move_to_device(
    data: torch.Tensor,
    device: torch.device | str,
    non_blocking: bool = False,
) -> torch.Tensor:
    """
    Move a tensor to the specified device.

    Parameters
    ----------
    data : torch.Tensor
        Input tensor.
    device : torch.device or str
        Target device.
    non_blocking : bool, optional
        Whether the transfer should be non-blocking when possible.

    Returns
    -------
    torch.Tensor
        The input tensor moved to ``device``.
    """
    ...


@overload
def move_to_device(
    data: dict[str, T],
    device: torch.device | str,
    non_blocking: bool = False,
) -> dict[str, T]:
    """
    Recursively move tensors contained in a dictionary to the specified device.

    Parameters
    ----------
    data : dict[str, T]
        Dictionary whose values may contain tensors or nested containers.
    device : torch.device or str
        Target device.
    non_blocking : bool, optional
        Whether the transfer should be non-blocking when possible.

    Returns
    -------
    dict[str, T]
        A new dictionary with the same keys and value structure as ``data``,
        with all tensors moved to ``device``.
    """
    ...


@overload
def move_to_device(
    data: list[T],
    device: torch.device | str,
    non_blocking: bool = False,
) -> list[T]:
    """
    Recursively move tensors contained in a list to the specified device.

    Parameters
    ----------
    data : list[T]
        List whose elements may contain tensors or nested containers.
    device : torch.device or str
        Target device.
    non_blocking : bool, optional
        Whether the transfer should be non-blocking when possible.

    Returns
    -------
    list[T]
        A new list with the same element structure as ``data``, with all
        tensors moved to ``device``.
    """
    ...


@overload
def move_to_device(
    data: tuple[T, ...],
    device: torch.device | str,
    non_blocking: bool = False,
) -> tuple[T, ...]:
    """
    Recursively move tensors contained in a tuple to the specified device.

    Parameters
    ----------
    data : tuple[T, ...]
        Tuple whose elements may contain tensors or nested containers.
    device : torch.device or str
        Target device.
    non_blocking : bool, optional
        Whether the transfer should be non-blocking when possible.

    Returns
    -------
    tuple[T, ...]
        A new tuple with the same element structure as ``data``, with all
        tensors moved to ``device``.
    """
    ...


@overload
def move_to_device(
    data: T,
    device: torch.device | str,
    non_blocking: bool = False,
) -> T:
    """
    Return a non-tensor object unchanged.

    Parameters
    ----------
    data : T
        Any non-tensor input.
    device : torch.device or str
        Target device (unused).
    non_blocking : bool, optional
        Whether the transfer should be non-blocking when possible (unused).

    Returns
    -------
    T
        The input value, returned unchanged.
    """
    ...


def move_to_device(
    data: torch.Tensor | dict[str, Any] | list[Any] | tuple[Any, ...] | Any,
    device: torch.device | str,
    non_blocking: bool = False,
) -> torch.Tensor | dict[str, Any] | list[Any] | tuple[Any, ...] | Any:
    """
    Recursively move tensors in a nested data structure to a target device.

    This function traverses arbitrarily nested Python containers and applies
    ``Tensor.to(device)`` to all ``torch.Tensor`` instances it encounters,
    preserving the original structure and container types. Non-tensor objects
    are returned unchanged.

    The function is intended to be used at the execution boundary of a model
    (e.g., prior to a forward pass) and deliberately performs no collation,
    padding, or batching logic.

    Parameters
    ----------
    data : Any
        Input data structure. May consist of arbitrarily nested combinations
        of ``dict``, ``list``, and ``tuple`` objects containing
        ``torch.Tensor`` instances, as well as non-tensor values.
    device : torch.device or str
        Target device to which all tensors will be moved (e.g., ``"cpu"``,
        ``"cuda"``, or ``torch.device("cuda:0")``).
    non_blocking : bool, optional
        If ``True``, and if the source tensors are in pinned memory, the
        transfer may be performed asynchronously with respect to the host.
        Defaults to ``False``.

    Returns
    -------
    Any
        A new data structure with the same layout as ``data``, where all
        ``torch.Tensor`` instances have been moved to ``device``.

    Notes
    -----
    - The input structure is not modified in place.
    - Container types (``dict``, ``list``, ``tuple``) are preserved.
    - This function does not call ``.eval()`` or ``.train()`` on any modules.
    - Device placement is intentionally decoupled from collation and model
      execution logic.
    """

    if torch.is_tensor(data):
        return data.to(device, non_blocking=non_blocking)

    if isinstance(data, dict):
        data = cast(dict[str, Any], data)
        return {key: move_to_device(value, device, non_blocking) for key, value in data.items()}

    if isinstance(data, list):
        data = cast(list[Any], data)
        return [move_to_device(value, device, non_blocking) for value in data]

    if isinstance(data, tuple):
        data = cast(tuple[Any, ...], data)
        return tuple(
            move_to_device(value, device, non_blocking)
            for value in data  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        )

    # Non-tensor leaf (e.g., int, float, None, str)
    return data
