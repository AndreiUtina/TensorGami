"""Programs of arithmetic made up at random, between a few layers. The same seed always gives the
same program, so one whose figure says something wrong can be drawn again."""

from __future__ import annotations

import random
from collections.abc import Callable

import torch
from torch import nn

NUMBERS = (2, 3, 4, 10, 0.5, 0.25, 0.1, 1.5)

Step = tuple[Callable, list[int]]  # what it does to which of the tensors made so far


def _with_number(rng: random.Random) -> Callable:
    c, d = rng.sample(NUMBERS, 2)
    return rng.choice(
        (
            lambda a, _: a + c,
            lambda a, _: c + a,
            lambda a, _: a - c,
            lambda a, _: c - a,
            lambda a, _: a * c,
            lambda a, _: c * a,
            lambda a, _: a * -c,
            lambda a, _: a / c,
            lambda a, _: c / a,
            lambda a, _: a**2,
            lambda a, _: a**3,
            lambda a, _: a**0.5,
            lambda a, _: a**-1,
            lambda a, _: c**a,
            lambda a, _: torch.pow(c, a),
            lambda a, _: a.clamp(min=0.1),
            lambda a, _: a.clamp(max=c),
            lambda a, _: torch.clamp(a, None, c),
            lambda a, _: a.clamp(-c, d),
            lambda a, _: a // 2,
            lambda a, _: torch.div(a, 4, rounding_mode="floor"),
            lambda a, _: a % 2,
            lambda a, _: torch.rsub(a, c),
            lambda a, _: a + torch.ones(4) if a.shape[-1] == 4 else a + 1,
            lambda a, _: a * torch.full((1,), float(c)),
            lambda a, _: torch.tensor(float(c)) - a,
            lambda a, _: a * torch.tensor(4.0).sqrt(),
            lambda a, _: torch.zeros(1) + a,
        )
    )


def _of_one(rng: random.Random) -> Callable:
    names = """neg abs sqrt rsqrt square reciprocal exp log sin cos tanh sigmoid relu sign round
               floor"""
    name = rng.choice(names.split())
    return rng.choice(
        (
            lambda a, _: getattr(a, name)(),
            lambda a, _: getattr(torch, name)(a),
            lambda a, _: nn.functional.gelu(a),
            lambda a, _: a.softmax(-1),
            lambda a, _: a + a,
            lambda a, _: a * a,
            lambda a, _: a.view(-1, a.shape[-1]),
        )
    )


def _reduced(rng: random.Random) -> Callable:
    name = rng.choice("sum mean amax amin std var norm logsumexp".split())
    return lambda a, _: getattr(a, name)(dim=-1, keepdim=True)


def _with_weight(rng: random.Random) -> Callable:
    w, v = rng.sample(("gain", "shift", "scale", "table"), 2)
    return rng.choice(
        (
            lambda a, net: a * getattr(net, w),
            lambda a, net: getattr(net, w) * a,
            lambda a, net: a + getattr(net, w),
            lambda a, net: getattr(net, w) - a,
            lambda a, net: a - getattr(net, w),
            lambda a, net: a / getattr(net, w),
            lambda a, net: getattr(net, w) / a,
            lambda a, net: (getattr(net, w) * getattr(net, v)) * a,
            lambda a, net: getattr(net, w).exp() * a,
            lambda a, net: a * (getattr(net, w) + 1),
            lambda a, net: torch.maximum(a, getattr(net, w)),
        )
    )


def _of_two(rng: random.Random) -> Callable:
    c = rng.choice(NUMBERS)
    return rng.choice(
        (
            lambda a, b, _: a + b,
            lambda a, b, _: a + b,
            lambda a, b, _: a - b,
            lambda a, b, _: a * b,
            lambda a, b, _: a / b,
            lambda a, b, _: torch.add(a, b, alpha=c),
            lambda a, b, _: torch.sub(a, b, alpha=c),
            lambda a, b, _: a + c * b,
            lambda a, b, _: a * (b > 0),
            lambda a, b, _: torch.maximum(a, b),
            lambda a, b, _: torch.min(a, b),
        )
    )


class Program(nn.Module):
    """Takes one or two tensors of shape (3, 4)."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        rng = random.Random(seed)
        torch.manual_seed(seed)
        for name in ("gain", "shift", "scale"):
            shape = () if rng.random() < 0.3 else (4,)
            setattr(self, name, nn.Parameter(torch.rand(shape) + 0.5))
        self.register_buffer("table", torch.rand(4) + 0.5)
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(rng.choice((0, 1, 1, 2, 4))))
        self.inputs = [torch.randn(3, 4) for _ in range(rng.choice((1, 1, 2)))]
        self.steps: list[Step] = []
        made, waiting = [*self.inputs], list(self.layers)
        wanted = rng.choice((3, 5, 8, 12))
        while len(self.steps) < wanted:
            step = self._step(rng, made, waiting)
            with torch.no_grad():
                results = self._run(step, made)
            if step and all(r.isfinite().all() and 1e-3 < r.abs().max() < 1e3 for r in results):
                self.steps.append(step)
                made += results
        read = {k for _, taken in self.steps for k in taken}
        ends = [k for k in range(len(self.inputs), len(made)) if k not in read]
        self.returned = ends if rng.random() < 0.7 else ends[-1:]

    def _step(self, rng: random.Random, made: list, waiting: list) -> Step | None:
        near = range(len(made))[-4:] if rng.random() < 0.7 else range(len(made))
        a, b = rng.choice(near), rng.choice(near)
        wide, other = made[a].shape[-1], made[b].shape[-1]
        kind = rng.choice("number number one one one reduce weight two two two layer split".split())
        if kind == "layer":
            if not (waiting and wide == 4):
                return None
            index = len(self.layers) - len(waiting)
            waiting.pop()
            return lambda x, net: net.layers[index](x), [a]
        if kind == "split":
            if wide == 2 == other and a != b:
                return lambda x, y, _: torch.cat([x, y], -1), [a, b]
            return (lambda x, _: x.chunk(2, -1), [a]) if wide == 4 else None
        if kind == "two":
            fits = a != b and (wide == other or 1 in (wide, other))
            return (_of_two(rng), [a, b]) if fits else None
        if kind == "reduce" and wide == 1 or kind == "weight" and wide == 2:
            return None
        make = {"number": _with_number, "one": _of_one, "reduce": _reduced, "weight": _with_weight}
        return make[kind](rng), [a]

    def _run(self, step: Step | None, made: list) -> list[torch.Tensor]:
        if step is None:
            return []
        run, taken = step
        result = run(*(made[k] for k in taken), self)
        return [*result] if isinstance(result, tuple) else [result]

    def forward(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        made = [*inputs]
        for step in self.steps:
            made += self._run(step, made)
        return tuple(made[k] for k in self.returned)
