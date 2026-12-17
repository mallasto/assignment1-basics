import math
from collections.abc import Callable, Iterable
from typing import overload

import torch
from torch.nn import Parameter
from torch.optim import Optimizer


def get_lr_cosine_schedule(
    t: int,
    alpha_max: float,
    alpha_min: float,
    first_iter: int,
    last_iter: int,
) -> float:
    if t < first_iter:
        return (t / first_iter) * alpha_max
    elif t <= last_iter:
        return alpha_min + 0.5 * (
            1 + math.cos(math.pi * (t - first_iter) / (last_iter - first_iter))
        ) * (alpha_max - alpha_min)

    return alpha_min


def clip_gradient(params: list[Parameter], max_norm: float, eps=1e-6):
    grad_norms: list[torch.Tensor] = []
    for param in params:
        if param.grad is None:
            continue
        grad_norms.append(torch.linalg.norm(param.grad))

    if not grad_norms:
        return

    grad_norm = torch.linalg.norm(torch.stack(grad_norms))
    if grad_norm > max_norm:
        for param in params:
            if param.grad is None:
                continue
            param.grad *= max_norm / (grad_norm + eps)


class MyOptimizer(Optimizer):

    def __init__(self, params: Parameter, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate:{lr}")

        defaults = {"lr": lr}
        super().__init__(params, defaults)

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        # iterates on each parameter tensor p.data _in place_ using p.grad (if exists)
        loss = None if closure is None else closure()

        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                t = state.get("t", 0)
                grad = p.grad.data
                p.data -= lr / math.sqrt(t + 1) * grad
                state["t"] = t + 1

        return loss


class AdamW(Optimizer):

    def __init__(
        self,
        params: Parameter,
        lr=1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 1.0,
        eps=1e-8,
    ):
        if lr < 0:
            raise ValueError(f"Invalid learning rate:{lr}")

        defaults = {
            "lr": lr,
            "betas": betas,
            "weight_decay": weight_decay,
            "eps": eps,
        }
        super().__init__(params, defaults)

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        # iterates on each parameter tensor p.data _in place_ using p.grad (if exists)
        loss = None if closure is None else closure()

        for group in self.param_groups:
            lr = group["lr"]
            betas = group["betas"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad.data

                # get state
                state = self.state[p]
                t = state.get("t", 1)
                m = state.get("m", torch.zeros(p.data.shape))
                v = state.get("v", torch.zeros(p.data.shape))

                # adjust alpha to timestep
                alpha_t = lr * math.sqrt(1 - betas[1] ** t) / (1 - betas[0] ** t)

                # update hyper-parameters
                state["t"] = t + 1
                state["m"] = betas[0] * m + (1 - betas[0]) * grad
                state["v"] = betas[1] * v + (1 - betas[1]) * grad**2

                # update param
                p.data -= lr * weight_decay * p.data  # weight decay
                p.data -= alpha_t * state["m"] / (torch.sqrt(state["v"]) + eps)

        return loss
