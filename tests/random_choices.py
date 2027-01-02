"""Programs that choose entries of tensors by indices and masks, made up at random. How these are
computed is no box in a figure, but what is computed from them is. The same seed always gives the
same program."""

from __future__ import annotations

import random
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

Step = tuple[str, str, Callable]  # what it makes, what it takes, and how

WHOLE: tuple[Step, ...] = (  # i: whole numbers, m: a mask, x: decimals
    ("i", "i", lambda net, i: i + 1),
    ("i", "i", lambda net, i: (i - 2).clamp(min=0)),
    ("i", "i", lambda net, i: i % 4),
    ("i", "i", lambda net, i: i.flip(-1)),
    ("i", "ii", lambda net, i, j: i * j),
    ("i", "ii", lambda net, i, j: i.gather(1, j.abs() % 4)),
    ("i", "iii", lambda net, i, j, k: i.scatter(1, j.abs() % 4, k)),
    ("i", "ii", lambda net, i, j: torch.zeros_like(i).scatter(1, j.abs() % 4, i * 2)),
    ("i", "im", lambda net, i, m: i.masked_fill(m, 0)),
    ("i", "mii", lambda net, m, i, j: torch.where(m, i, j)),
    ("i", "mi", lambda net, m, i: torch.where(m, i + 1, i)),
    ("i", "m", lambda net, m: m.cumsum(-1) - 1),
    ("i", "m", lambda net, m: m.sum(-1, keepdim=True) + m.long()),
    ("i", "x", lambda net, x: x.long()),
    ("i", "x", lambda net, x: (x * 2).to(torch.long)),
    ("i", "x", lambda net, x: x.topk(4, -1).indices),
    ("m", "i", lambda net, i: i > 2),
    ("m", "i", lambda net, i: i.bool()),
    ("m", "ii", lambda net, i, j: i < j),
    ("m", "x", lambda net, x: x > 0),
    ("m", "x", lambda net, x: x.to(torch.bool)),
    ("m", "m", lambda net, m: ~m),
    ("m", "mm", lambda net, m, k: m | ~k),
    ("m", "m", lambda net, m: m & torch.ones(3, 4).triu().bool()),
    ("m", "mi", lambda net, m, i: m.gather(1, i.abs() % 4)),
)
DECIMAL: tuple[Step, ...] = (
    # entries of it are chosen,
    ("x", "xi", lambda net, x, i: x.gather(1, i.abs() % 4)),
    ("x", "xi", lambda net, x, i: x[torch.arange(3), i[:, 0].abs() % 4][:, None] + x),
    ("x", "xi", lambda net, x, i: x.index_select(1, i[0].abs() % 4)),
    ("x", "xm", lambda net, x, m: x.masked_fill(m, 0)),
    ("x", "mxx", lambda net, m, x, y: torch.where(m, x, y)),
    ("x", "mxi", lambda net, m, x, i: torch.where(m, x, (i + 1).float())),
    ("x", "ix", lambda net, i, x: torch.zeros(3, 4).scatter(1, i.abs() % 4, x)),
    ("x", "xix", lambda net, x, i, y: x.scatter_add(1, i.abs() % 4, y)),
    # they are written into another one, or added up there,
    ("x", "xix", lambda net, x, i, y: _with(x, i[0].abs() % 3, y[:1])),
    ("x", "xmx", lambda net, x, m, y: _with(x, m, y[m])),
    ("x", "xm", lambda net, x, m: _with(x, m, 0)),
    ("x", "xx", lambda net, x, y: _with(x, (slice(None), 0), y[:, 1])),
    ("x", "x", lambda net, x: _with(x, (slice(None), 1), net.table[0])),
    ("x", "ix", lambda net, i, x: torch.zeros(3, 4).index_add(0, i[:, 0].abs() % 3, x)),
    ("x", "xix", lambda net, x, i, y: x.index_add(0, i[:, 0].abs() % 3, y)),
    ("x", "ix", lambda net, i, x: _largest(i.abs() % 4, x)),
    ("x", "i", lambda net, i: torch.bincount(i[0].abs() % 4, minlength=4).expand(3, 4) / 2),
    # or stand side by side there,
    ("x", "xx", lambda net, x, y: _parts((0, 2, x[:, 2:]), (2, 4, y[:, 2:]))),
    ("x", "xx", lambda net, x, y: _parts((1, 3, x[:, 1:3]), (3, 4, y[:, :1]))),
    (
        "x",
        "xxx",
        lambda net, x, y, z: _parts((0, 3, x[:, 1:]), (2, 4, y[:, 1:3]), (0, 1, z[:, :1])),
    ),
    ("x", "x", lambda net, x: _parts((0, 1, x[:, 3:]), (1, 4, net.experts[0, :3, 1:]))),
    ("x", "x", lambda net, x: _parts((1, 4, x[:, :3]))),
    # or those of a table,
    ("x", "i", lambda net, i: net.table[i.abs() % 9]),
    ("x", "i", lambda net, i: net.steps_taken[i.abs() % 9 + 1]),
    ("x", "i", lambda net, i: net.embed(i.abs() % 9).mean(-1)),
    ("x", "i", lambda net, i: F.embedding(i.abs() % 9, net.embed.weight).sum(-1)),
    ("x", "i", lambda net, i: F.one_hot(i[:, 0].abs() % 4, 4).float()),
    # a layer takes its weights from one, or a mask,
    ("x", "xi", lambda net, x, i: F.linear(x, net.experts[i[0, 0].abs() % 3 + 1])),
    ("x", "xm", lambda net, x, m: _attention(x, ~m[:, :3])),
    ("x", "xm", lambda net, x, m: _attention(x, m[:, :3].float() * -9)),
    ("x", "xm", lambda net, x, m: _attention(x, x.new_zeros(3, 3).masked_fill(m[:, :3], -9))),
    ("x", "xm", lambda net, x, m: net.own(x, ~m)),
    # and here they are data
    ("x", "mx", lambda net, m, x: F.scaled_dot_product_attention(m.float() * 0.5, x, x)),
    ("x", "xm", lambda net, x, m: x * m),
    ("x", "xi", lambda net, x, i: x + i),
    ("x", "i", lambda net, i: net.layer((i + 1).to(torch.float32))),
    ("x", "m", lambda net, m: net.layer(m.float() * 0.5)),
    ("x", "i", lambda net, i: i / 4),
    ("x", "x", lambda net, x: x.long().float()),
    ("x", "x", lambda net, x: net.layer(x) * 0.5),
    ("x", "xx", lambda net, x, y: _correlated(x, y)),
    ("x", "x", lambda net, x: x.mean(0, keepdim=True).expand(3, 4)),
    ("x", "x", lambda net, x: x.amax(1, keepdim=True) + torch.cat((x.mean(0), x.amax(0)))[2:6]),
)


def _attention(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(x, x, x, mask)


def _with(x: torch.Tensor, where, new: torch.Tensor | int) -> torch.Tensor:
    """``x`` with something else at some places."""
    x = x.clone()
    x[where] = new
    return x


def _parts(*parts: tuple[int, int, torch.Tensor]) -> torch.Tensor:
    """Zeros, with a tensor from column a to column b, for each part (a, b, tensor)."""
    made = torch.zeros(3, 4)
    for start, end, part in parts:
        made[:, start:end] = part
    return made


def _correlated(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x, y = (torch.fft.rfft(z.contiguous()) for z in (x, y))  # MKL needs its own copy of each
    return torch.fft.irfft(x * y.conj(), n=4)


def _largest(where: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.zeros(3, 4).scatter_reduce(1, where, x, "amax", include_self=False)


class _Own(nn.Module):
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (x * mask).cumsum(-1) / 2


class Choices(nn.Module):
    """Takes whole numbers, decimals and maybe a mask, all of shape (3, 4)."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        rng = random.Random(seed)
        torch.manual_seed(seed)
        self.layer, self.embed, self.own = nn.Linear(4, 4), nn.Embedding(9, 5), _Own()
        self.table = nn.Parameter(torch.randn(9))
        self.experts = nn.Parameter(torch.randn(4, 4, 4))
        self.register_buffer("steps_taken", torch.rand(10))
        made = ["i", "x", *rng.choice(("", "m"))]
        example = {
            "i": torch.randint(0, 9, (3, 4)),
            "x": torch.randn(3, 4) * 3,
            "m": torch.rand(3, 4) > 0.5,
        }
        self.inputs = [example[kind] for kind in made]
        self.steps: list[tuple[Callable, list[int]]] = []
        for _ in range(rng.choice((3, 5, 8, 12))):
            kind, takes, run = rng.choice(WHOLE + DECIMAL)
            known = [[k for k, made_ in enumerate(made) if made_ == want][-4:] for want in takes]
            if all(known):
                self.steps.append((run, [rng.choice(ks) for ks in known]))
                made.append(kind)
        read = {k for _, taken in self.steps for k in taken}
        ends = [k for k in range(len(made)) if k not in read]
        self.returned = ends if rng.random() < 0.6 else ends[-1:]

    def forward(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        made = [*inputs]
        for run, taken in self.steps:
            made.append(run(self, *(made[k] for k in taken)))
        return tuple(made[k] for k in self.returned)
