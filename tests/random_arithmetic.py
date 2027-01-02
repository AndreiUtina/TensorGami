"""Programs of arithmetic made up at random, between a few layers. The same seed always gives the
same program, so one whose figure says something wrong can be drawn again."""

from __future__ import annotations

import copy
import functools
import random
from collections.abc import Callable, Sequence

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


def _with_weight(rng: random.Random, names: Sequence[str]) -> Callable:
    w, v = rng.sample(names, 2)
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


def _again_and_again(times: int, as_module: bool) -> Callable:
    """A loop inside: ``h = inner(h, x)``, as a module or as plain code."""

    def run(h: torch.Tensor, x: torch.Tensor, net: Program) -> torch.Tensor:
        for _ in range(times):
            (h,) = net.inner(h, x) if as_module else Program.forward(net.inner, h, x)
        return h

    return run


class Program(nn.Module):
    """Takes one or two tensors of shape (3, 4), or as many as ``inputs`` says. ``again``: it may
    call its layers more than once; ``loops``: and run another program, whose weights have names
    that end with ``number``, in a loop."""

    def __init__(
        self,
        seed: int,
        inputs: int | None = None,
        *,
        again: bool = False,
        loops: bool = False,
        number: str = "",
    ) -> None:
        super().__init__()
        self.again = again
        rng = random.Random(seed)
        torch.manual_seed(seed)
        self.names = [f"{name}{number}" for name in ("gain", "shift", "scale", "table")]
        for name in self.names[:3]:
            shape = () if rng.random() < 0.3 else (4,)
            setattr(self, name, nn.Parameter(torch.rand(shape) + 0.5))
        self.register_buffer(self.names[3], torch.rand(4) + 0.5)
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(rng.choice((0, 1, 1, 2, 4))))
        few = rng.choice((1, 1, 2))
        self.inputs = [torch.randn(3, 4) for _ in range(inputs or few)]
        self.steps: list[Step] = []
        made, waiting = [*self.inputs], list(self.layers)
        wanted = rng.choice((3, 5, 8, 12))
        while loops and not self._goes_round(inner := Program(rng.randrange(10**6), 2, number="2")):
            pass
        self.inner = inner if loops else None
        while len(self.steps) < wanted:
            inside = loops and rng.random() < 0.3
            step = self._loop(rng, made) if inside else self._step(rng, made, waiting)
            with torch.no_grad():
                results = self._run(step, made)
            if step and all(r.isfinite().all() and 1e-3 < r.abs().max() < 1e3 for r in results):
                self.steps.append(step)
                made += results
                loops = loops and not inside
        read = {k for _, taken in self.steps for k in taken}
        ends = [k for k in range(len(self.inputs), len(made)) if k not in read]
        self.returned = ends if rng.random() < 0.7 else ends[-1:]

    @torch.no_grad()
    def whole(self) -> list[int]:
        """Which of the tensors that it makes have the shape of its inputs."""
        made = [*self.inputs]
        for step in self.steps:
            made += self._run(step, made)
        return [k for k in range(len(self.inputs), len(made)) if made[k].shape == (3, 4)]

    @staticmethod
    def _goes_round(inner: Program) -> bool:
        """Can it take what it gives? From then on it gives just that."""
        inner.returned = inner.whole()[-1:]
        return bool(inner.returned) and any(0 in taken for _, taken in inner.steps)

    @staticmethod
    def _loop(rng: random.Random, made: list) -> Step | None:
        whole = [k for k, x in enumerate(made) if x.shape == (3, 4)][-4:]
        run = _again_and_again(rng.choice((2, 3)), rng.random() < 0.5)
        return run, [rng.choice(whole), rng.choice(whole)]

    def _step(self, rng: random.Random, made: list, waiting: list) -> Step | None:
        near = range(len(made))[-4:] if rng.random() < 0.7 else range(len(made))
        a, b = rng.choice(near), rng.choice(near)
        wide, other = made[a].shape[-1], made[b].shape[-1]
        kind = rng.choice("number number one one one reduce weight two two two layer split".split())
        if kind == "layer":
            if not (waiting and wide == 4):
                return None
            index = len(self.layers) - len(waiting)
            if self.again:
                index = rng.randrange(len(self.layers))
            else:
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
        if kind == "weight":
            return _with_weight(rng, self.names), [a]
        return {"number": _with_number, "one": _of_one, "reduce": _reduced}[kind](rng), [a]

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


#: What a state begins with: nothing that the figure could show, or a tensor
STARTS = {
    "zeros": lambda given: torch.zeros(3, 4),
    "a part of zeros": lambda given: torch.zeros(2, 3, 4)[1],
    "made of zeros": lambda given: torch.zeros(3, 4) * 2,
    "an input": lambda given: given,
    "the data": None,
}


class Loop(nn.Module):
    """``h, c = body(h, c, x)``, two to four times, for one or two states: as a module or as plain
    code, with the same weights or others each time. Some do something to the states ``between`` two
    passes, and with the last ones ``after`` the loop, and some have another loop inside."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        rng = random.Random(f"loop {seed}")
        torch.manual_seed(seed)
        self.states = rng.choice((1, 1, 2))
        self.times = rng.choice((2, 3, 4))
        self.starts = [rng.choice([*STARTS]) for _ in range(self.states)]
        self.as_module, several = rng.random() < 0.5, rng.random() < 0.4
        self.between = rng.choice((_with_number, _of_one))(rng) if rng.random() < 0.25 else None
        again, goes_on, loops = rng.random() < 0.2, rng.random() < 0.4, rng.random() < 0.3
        self.inputs = [torch.randn(3, 4) for _ in range(1 + self.states)]
        while True:
            self.after = Program(rng.randrange(10**6), self.states + 1) if goes_on else None
            body = Program(rng.randrange(10**6), self.states + 1, again=again, loops=loops)
            self.bodies = nn.ModuleList([body])
            if several:
                self.bodies.extend(copy.deepcopy(body) for _ in range(self.times - 1))
                for other in self.bodies[1:]:
                    for weight in (*other.parameters(), *other.buffers()):
                        weight.data = torch.rand_like(weight) + 0.5
            if self._fits(body):
                break

    @torch.no_grad()
    def _fits(self, body: Program) -> bool:
        whole = body.whole()
        read = {k for _, taken in body.steps for k in taken}
        if len(whole) < self.states or not read.issuperset(range(self.states)):
            return False
        for each in self.bodies:
            each.returned = whole[-self.states :]
        found = self(*self.inputs)
        return all(r.isfinite().all() and 1e-3 < r.abs().max() < 1e3 for r in found)

    def forward(self, x: torch.Tensor, *given: torch.Tensor) -> tuple[torch.Tensor, ...]:
        begins = zip(self.starts, given, strict=True)
        states = tuple((STARTS[name] or (lambda _: x))(own) for name, own in begins)
        for i in range(self.times):
            if i and self.between:
                states = tuple(self.between(h, self) for h in states)
            body = self.bodies[i % len(self.bodies)]
            run = body if self.as_module else functools.partial(Program.forward, body)
            states = run(*states, x)
        return self.after(*states, x) if self.after else states
