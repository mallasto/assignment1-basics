import numpy as np
import torch
from numpy.typing import NDArray


def data_loader(
    x: NDArray[np.int64],
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 1:
        raise ValueError("x must be a one-dimensional array of token IDs")
    if context_length <= 0 or batch_size <= 0:
        raise ValueError("batch_size and context_length must be positive")
    if len(x) <= context_length:
        raise ValueError("x must contain at least context_length + 1 tokens")

    # Move token IDs to the requested device before sampling and indexing.
    token_ids = torch.as_tensor(x, dtype=torch.long, device=device)

    # randint's upper bound is exclusive. This samples starts from 0 through
    # len(x) - context_length - 1, so every input window has a following target.
    starts = torch.randint(
        low=0,
        high=len(x) - context_length,
        size=(batch_size,),
        device=token_ids.device,
    )

    # Build each input window from context_length consecutive token positions.
    offsets = torch.arange(context_length, device=token_ids.device)
    positions = starts[:, None] + offsets

    # Targets are the same windows shifted one token to the right.
    inputs = token_ids[positions]
    targets = token_ids[positions + 1]
    return inputs, targets
