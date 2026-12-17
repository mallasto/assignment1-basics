import os
import typing

import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
):
    state: dict[str, typing.Any] = {}
    state["model"] = model.state_dict()
    state["opt"] = optimizer.state_dict()
    state["iteration"] = iteration
    torch.save(state, out)


def load_checkpoint(
    src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    state = torch.load(src, map_location="cpu", weights_only=True)

    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["opt"])
    return state["iteration"]
