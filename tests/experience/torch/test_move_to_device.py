# pyright: reportUnknownMemberType=false
import copy
import pytest
import torch

from slither_rl.experience.torch import move_to_device


@pytest.mark.parametrize("device", ["cpu", torch.device("cpu")])
def test_tensor_moved_to_device(device: torch.device | str):
    x = torch.randn(2, 3)
    y = move_to_device(x, device)

    assert isinstance(y, torch.Tensor)
    assert y.device.type == "cpu"
    assert torch.allclose(x, y)


def test_non_tensor_passthrough():
    data = {
        "int": 1,
        "float": 2.5,
        "str": "abc",
        "none": None,
    }

    result = move_to_device(data, "cpu")

    assert result == data
    assert result is not data  # new container


def test_list_structure_preserved():
    data = [torch.tensor([1, 2]), 3, "x"]
    result = move_to_device(data, "cpu")

    assert isinstance(result, list)
    assert isinstance(result[0], torch.Tensor)
    assert result[0].device.type == "cpu"
    assert result[1:] == data[1:]


def test_tuple_structure_preserved():
    data = (torch.tensor(1), {"a": torch.tensor(2)})
    result = move_to_device(data, "cpu")

    assert isinstance(result, tuple)
    assert result[0].device.type == "cpu"  # pyright: ignore[reportAttributeAccessIssue]
    assert isinstance(result[1], dict)
    assert result[1]["a"].device.type == "cpu"


def test_dict_structure_preserved():
    data = {
        "x": torch.randn(2),
        "y": [torch.randn(3), {"z": torch.randn(1)}],
    }

    result = move_to_device(data, "cpu")

    assert isinstance(result, dict)
    assert result.keys() == data.keys()
    assert result["x"].device.type == "cpu"  # pyright: ignore[reportAttributeAccessIssue]
    assert result["y"][0].device.type == "cpu"  # pyright: ignore[reportAttributeAccessIssue]
    assert result["y"][1]["z"].device.type == "cpu"  # pyright: ignore[reportArgumentType]


def test_nested_mixed_structure():
    data = {
        "a": [
            torch.tensor(1),
            (torch.tensor(2), {"b": torch.tensor(3)}),
        ],
        "c": "unchanged",
    }

    result = move_to_device(data, "cpu")

    assert result["a"][0].device.type == "cpu"  # pyright: ignore[reportAttributeAccessIssue]
    assert result["a"][1][0].device.type == "cpu"  # pyright: ignore[reportAttributeAccessIssue]
    assert result["a"][1][1]["b"].device.type == "cpu"  # pyright: ignore
    assert result["c"] == "unchanged"


def test_input_not_modified_in_place():
    data = {
        "x": torch.tensor(1),
        "y": [torch.tensor(2)],
    }
    original = copy.deepcopy(data)

    result = move_to_device(data, "cpu")

    # Original tensors remain untouched
    assert data["x"].device == original["x"].device  # pyright: ignore[reportAttributeAccessIssue]
    assert data["y"][0].device == original["y"][0].device

    # Result is distinct
    assert result is not data
    assert result["y"] is not data["y"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_transfer():
    data = {
        "x": torch.randn(2),
        "y": [torch.randn(3)],
    }

    result = move_to_device(data, "cuda")

    assert result["x"].device.type == "cuda"  # pyright: ignore[reportAttributeAccessIssue]
    assert result["y"][0].device.type == "cuda"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_non_blocking_argument_respected():
    x = torch.randn(10, pin_memory=True)
    y = move_to_device(x, "cuda", non_blocking=True)

    assert y.device.type == "cuda"
