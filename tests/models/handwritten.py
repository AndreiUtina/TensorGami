"""Small networks with the bookkeeping that people write out in ``forward``: masks and positions,
norms and activations of their own, scales, similarities, results in all kinds of containers.

:data:`HANDWRITTEN` holds how each of them is made, and an input for it. What a figure shows of
them is written down in ``test_bookkeeping.py``."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

D = 32


class Net(nn.Module):
    """A network whose ``forward`` is the function ``run(net, *inputs)``."""

    def __init__(self, run: Callable[..., Any], **parts: nn.Module | nn.Parameter) -> None:
        super().__init__()
        self.run = run
        for name, part in parts.items():
            setattr(self, name, part)

    def forward(self, *inputs: Tensor) -> Any:
        return self.run(self, *inputs)


# --------------------------------------------------------------------------- parts


class RMSNorm(nn.Module):
    """As in LLaMA's reference code."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)

    def forward(self, x: Tensor) -> Tensor:
        return self._norm(x.float()).type_as(x) * self.weight


class Swish(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x * torch.sigmoid(x)


class GeM(nn.Module):
    """Generalised mean pooling (Radenović et al. 2018)."""

    def __init__(self) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.tensor(3.0))

    def forward(self, x: Tensor) -> Tensor:
        return x.clamp(min=1e-6).pow(self.p).mean((2, 3)).pow(1 / self.p)


class Attention(nn.Module):
    def __init__(self, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.query, self.key, self.value, self.out = (nn.Linear(D, D) for _ in range(4))

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        b, n, _ = x.shape
        layers = self.query, self.key, self.value
        q, k, v = (f(x).view(b, n, self.heads, -1).transpose(1, 2) for f in layers)
        scores = q @ k.transpose(-1, -2) / math.sqrt(D // self.heads)
        if mask is not None:
            added = mask.dtype.is_floating_point
            scores = scores + mask if added else scores.masked_fill(mask, -math.inf)
        return self.out((scores.softmax(-1) @ v).transpose(1, 2).reshape(b, n, D))


class Block(nn.Module):
    def __init__(self, norm: Callable[[int], nn.Module] = nn.LayerNorm) -> None:
        super().__init__()
        self.norm1, self.norm2, self.attention = norm(D), norm(D), Attention()
        self.mlp = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        x = x + self.attention(self.norm1(x), mask)
        return x + self.mlp(self.norm2(x))


# --------------------------------------------------------------------------- words


# --------------------------------------------------------------------------- pictures


class ExciteAndPool(nn.Module):
    """Squeeze-and-excitation (Hu et al. 2018) with means, and a pooling of its own."""

    def __init__(self) -> None:
        super().__init__()
        self.conv, self.pool = nn.Conv2d(3, 16, 3, padding=1), GeM()
        self.down, self.up, self.head = nn.Linear(16, 4), nn.Linear(4, 16), nn.Linear(16, 10)

    def forward(self, x: Tensor) -> Tensor:
        x = F.relu(self.conv(x))
        weights = torch.sigmoid(self.up(F.relu(self.down(x.mean((2, 3))))))
        return self.head(self.pool(x * weights[:, :, None, None]))


class Styled(nn.Module):
    """The norm of each pixel (Karras et al. 2018), and the statistics of another picture (Huang
    & Belongie 2017)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 3, 3, padding=1)

    def forward(self, x: Tensor, style: Tensor) -> Tensor:
        x = self.conv1(x)
        x = x / torch.sqrt(torch.mean(x**2, dim=1, keepdim=True) + 1e-8)
        over = {"dim": (2, 3), "keepdim": True}
        x = (x - x.mean(**over)) / x.std(**over) * style.std(**over) + style.mean(**over)
        return self.conv2(x)


# --------------------------------------------------------------------------- vectors


class OwnActivations(nn.Module):
    """One written out in ``forward``, one that is a module, one with a scale."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.b, self.c = nn.Linear(D, D), nn.Linear(D, 64), nn.Linear(64, D)
        self.swish, self.head = Swish(), nn.Linear(D, 4)

    def forward(self, x: Tensor) -> Tensor:
        x = self.a(x)
        x = self.swish(self.b(x * torch.sigmoid(x)))
        return self.head(torch.sin(30 * self.c(x)))


class Cosine(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Linear(D, 16), nn.Linear(D, 16)

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        a, b = self.a(x), self.b(y)
        lengths = a.pow(2).sum(-1).sqrt() * b.pow(2).sum(-1).sqrt()
        return (a * b).sum(-1) / (lengths + 1e-8)


class RungeKutta(nn.Module):
    """One step of an ODE solver: the same layers four times."""

    def __init__(self) -> None:
        super().__init__()
        self.f = nn.Sequential(nn.Linear(D, 64), nn.Tanh(), nn.Linear(64, D))

    def forward(self, y: Tensor) -> Tensor:
        h, f = 0.1, self.f
        k1 = f(y)
        k2 = f(y + h / 2 * k1)
        k3 = f(y + h / 2 * k2)
        k4 = f(y + h * k3)
        return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


# --------------------------------------------------------------------------- results


@dataclass
class Result:
    logits: Tensor
    hidden: Tensor
    loss: Tensor | None = None


class Prediction:
    """No tuple, no dictionary, no dataclass."""

    def __init__(self, **found: Any) -> None:
        self.__dict__.update(found)


class Returns(nn.Module):
    """Two heads, whose results ``pack`` puts into something."""

    def __init__(self, pack: Callable[[Tensor, Tensor], Any]) -> None:
        super().__init__()
        self.body, self.a, self.b = nn.Linear(D, 16), nn.Linear(16, 4), nn.Linear(16, 4)
        self.pack = pack

    def forward(self, x: Tensor) -> Any:
        x = F.relu(self.body(x))
        return self.pack(self.a(x), F.softplus(self.b(x)))


# --------------------------------------------------------------------------- all of them


def _ids() -> Tensor:
    return torch.randint(1, 50, (1, 6))


def _picture(channels: int = 3) -> Tensor:
    return torch.randn(1, channels, 16, 16)


def _vector() -> Tensor:
    return torch.randn(2, D)


HANDWRITTEN: dict[str, tuple[Callable[[], nn.Module], Callable[[], Any]]] = {
    "excite_and_pool": (ExciteAndPool, _picture),
    "styled": (Styled, lambda: (_picture(), _picture(16))),
    "own_activations": (OwnActivations, _vector),
    "cosine": (Cosine, lambda: (_vector(), _vector())),
    "runge_kutta": (RungeKutta, _vector),
}
