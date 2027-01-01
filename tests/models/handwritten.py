"""Small networks with the bookkeeping that people write out in ``forward``: masks and positions,
norms and activations of their own, scales, similarities, results in all kinds of containers.

:data:`HANDWRITTEN` holds how each of them is made, and an input for it. What a figure shows of
them is written down in ``test_bookkeeping.py``."""

from __future__ import annotations

import math
from collections import namedtuple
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


class Sinusoid(nn.Module):
    """Positions computed in ``forward``, for as many words as come in."""

    def forward(self, x: Tensor) -> Tensor:
        words, size = x.shape[1:]
        position = torch.arange(words).unsqueeze(1)
        wave = torch.exp(torch.arange(0, size, 2) * (-math.log(10000.0) / size))
        table = torch.zeros(words, size)
        table[:, 0::2] = torch.sin(position * wave)
        table[:, 1::2] = torch.cos(position * wave)
        return x + table


class Rotary(nn.Module):
    """The angles of rotary positions (Su et al. 2021): no input but the length."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.register_buffer("wave", 1.0 / 10000 ** (torch.arange(0, size, 2).float() / size))

    def forward(self, words: int) -> tuple[Tensor, Tensor]:
        angle = torch.outer(torch.arange(words).float(), self.wave)
        angle = torch.cat([angle, angle], -1)
        return angle.cos(), angle.sin()


class TimeEmbedding(nn.Module):
    """The step of a diffusion, as sines and cosines."""

    def forward(self, t: Tensor) -> Tensor:
        half = D // 2
        wave = torch.exp(torch.arange(half) * -(math.log(10000) / (half - 1)))
        angle = t[:, None] * wave[None]
        return torch.cat([angle.sin(), angle.cos()], -1)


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


class CausalDecoder(nn.Module):
    """Makes its mask (zeros and −∞, as ``nn.Transformer`` does) and its positions itself."""

    def __init__(self) -> None:
        super().__init__()
        self.embed, self.positions = nn.Embedding(50, D), Sinusoid()
        self.blocks = nn.ModuleList(Block(RMSNorm) for _ in range(4))
        self.head = nn.Linear(D, 50)

    def forward(self, ids: Tensor) -> Tensor:
        n = ids.size(1)
        mask = (torch.triu(torch.ones(n, n)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float("-inf")).masked_fill(mask == 1, 0.0)
        x = self.positions(self.embed(ids))
        for block in self.blocks:
            x = block(x, mask)
        return self.head(x)


class PaddedEncoder(nn.Module):
    """The padding is told by the ids. Of the words that are left it takes the mean."""

    def __init__(self) -> None:
        super().__init__()
        self.embed, self.block, self.head = nn.Embedding(50, D), Block(), nn.Linear(D, 2)

    def forward(self, ids: Tensor) -> Tensor:
        padding = ids == 0
        x = self.block(self.embed(ids), padding[:, None, None, :])
        kept = (~padding).unsqueeze(-1).float()
        return self.head((x * kept).sum(1) / kept.sum(1).clamp(min=1))


class LastWord(nn.Module):
    """Reads off the state at the last word that is no padding."""

    def __init__(self) -> None:
        super().__init__()
        self.embed, self.head = nn.Embedding(50, D), nn.Linear(D, 2)
        self.rnn = nn.GRU(D, D, batch_first=True)

    def forward(self, ids: Tensor) -> Tensor:
        last = (ids != 0).sum(1) - 1
        states, _ = self.rnn(self.embed(ids))
        return self.head(states[torch.arange(ids.size(0)), last])


class RotaryAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rotary = Rotary(D // 4)
        self.query, self.key, self.value = (nn.Linear(D, D) for _ in range(3))

    @staticmethod
    def turned(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        a, b = x.chunk(2, -1)
        return x * cos + torch.cat([-b, a], -1) * sin

    def forward(self, x: Tensor) -> Tensor:
        b, n, _ = x.shape
        layers = self.query, self.key, self.value
        q, k, v = (f(x).view(b, n, 4, -1).transpose(1, 2) for f in layers)
        q, k = (self.turned(part, *self.rotary(n)) for part in (q, k))
        weights = (q @ k.transpose(-1, -2) / 8**0.5).softmax(-1)
        return (weights @ v).transpose(1, 2).flatten(2)


# --------------------------------------------------------------------------- pictures


class TimeConditioned(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.time = nn.Sequential(TimeEmbedding(), nn.Linear(D, D), nn.SiLU(), nn.Linear(D, 16))
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 3, 3, padding=1)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        return self.conv2(F.silu(self.conv1(x) + self.time(t)[:, :, None, None]))


class Preconditioned(nn.Module):
    """A denoiser with scales made from the noise level (Karras et al. 2022)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 3, 3, padding=1)
        )

    def forward(self, x: Tensor, sigma: Tensor) -> Tensor:
        data, noise = 0.5, sigma[:, None, None, None]
        total = noise**2 + data**2
        return x * data**2 / total + self.net(x / total.sqrt()) * noise * data / total.sqrt()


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


class Contrastive(nn.Module):
    """The similarities of CLIP (Radford et al. 2021)."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Linear(D, 16), nn.Linear(D, 16)
        self.scale = nn.Parameter(torch.tensor(2.6))

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        a, b = self.a(x), self.b(y)
        a = a / a.norm(dim=-1, keepdim=True)
        b = b / b.norm(dim=-1, keepdim=True)
        return self.scale.exp() * a @ b.t()


class Cosine(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Linear(D, 16), nn.Linear(D, 16)

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        a, b = self.a(x), self.b(y)
        lengths = a.pow(2).sum(-1).sqrt() * b.pow(2).sum(-1).sqrt()
        return (a * b).sum(-1) / (lengths + 1e-8)


class LayerScaled(nn.Module):
    """Each residual branch has a scale that it learns (Touvron et al. 2021)."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(D, D) for _ in range(3))
        self.norms = nn.ModuleList(nn.LayerNorm(D) for _ in range(3))
        self.scales = nn.ParameterList(nn.Parameter(torch.ones(D)) for _ in range(3))

    def forward(self, x: Tensor) -> Tensor:
        for layer, norm, scale in zip(self.layers, self.norms, self.scales, strict=True):
            x = x + scale * F.gelu(layer(norm(x)))
        return x


class ScaledResidual(nn.Module):
    """A small step, and a sum that keeps its size."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(D, D) for _ in range(4))
        self.head = nn.Linear(D, 4)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = (x + 0.1 * F.relu(layer(x))) * 2**-0.5
        return self.head(x)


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


class Highway(nn.Module):
    """``t · h(x) + (1 − t) · x`` (Srivastava et al. 2015): no residual connection."""

    def __init__(self) -> None:
        super().__init__()
        self.layer, self.gate = nn.Linear(D, D), nn.Linear(D, D)

    def forward(self, x: Tensor) -> Tensor:
        t = torch.sigmoid(self.gate(x))
        return t * torch.relu(self.layer(x)) + (1 - t) * x


class VectorQuantised(nn.Module):
    """The nearest entry of a codebook, with the gradient passed straight through it (van den
    Oord et al. 2017)."""

    def __init__(self) -> None:
        super().__init__()
        self.encode, self.decode = nn.Linear(D, 8), nn.Linear(8, D)
        self.codes = nn.Embedding(16, 8)

    def forward(self, x: Tensor) -> Tensor:
        z, codes = self.encode(x), self.codes.weight
        far = (z**2).sum(1, keepdim=True) - 2 * z @ codes.t() + (codes**2).sum(1)
        nearest = self.codes(far.argmin(1))
        return self.decode(z + (nearest - z).detach())


class Capsule(nn.Module):
    """Its activation is too long for a formula (Sabour et al. 2017)."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Linear(D, D), nn.Linear(D, 4)

    def forward(self, x: Tensor) -> Tensor:
        x = self.a(x)
        size = (x**2).sum(-1, keepdim=True)
        return self.b(size / (1 + size) * x / torch.sqrt(size + 1e-8))


# --------------------------------------------------------------------------- results


@dataclass
class Result:
    logits: Tensor
    hidden: Tensor
    loss: Tensor | None = None


Moments = namedtuple("Moments", "mean variance")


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


def _words() -> Tensor:
    return torch.randn(1, 6, D)


def _picture(channels: int = 3) -> Tensor:
    return torch.randn(1, channels, 16, 16)


def _vector() -> Tensor:
    return torch.randn(2, D)


HANDWRITTEN: dict[str, tuple[Callable[[], nn.Module], Callable[[], Any]]] = {
    "causal_decoder": (CausalDecoder, _ids),
    "padded_encoder": (PaddedEncoder, _ids),
    "last_word": (LastWord, _ids),
    "rotary_attention": (RotaryAttention, _words),
    "time_conditioned": (TimeConditioned, lambda: (_picture(), torch.tensor([3.0]))),
    "preconditioned": (Preconditioned, lambda: (_picture(), torch.tensor([0.3]))),
    "excite_and_pool": (ExciteAndPool, _picture),
    "styled": (Styled, lambda: (_picture(), _picture(16))),
    "own_activations": (OwnActivations, _vector),
    "contrastive": (Contrastive, lambda: (_vector(), _vector())),
    "cosine": (Cosine, lambda: (_vector(), _vector())),
    "layer_scaled": (LayerScaled, _vector),
    "scaled_residual": (ScaledResidual, _vector),
    "runge_kutta": (RungeKutta, _vector),
    "highway": (Highway, _vector),
    "vector_quantised": (VectorQuantised, _vector),
    "capsule": (Capsule, _vector),
}
