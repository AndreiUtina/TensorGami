"""Networks made up at random, to meet what nobody thought of (no torch needed). The same seed
always gives the same network, so a figure that breaks a rule can be drawn again."""

from __future__ import annotations

import random

from tensorgami.ir import ROOT, Graph, GraphBuilder, RepeatKind, invocation_id
from tensorgami.vocabulary import OpCategory as C


def any_network(seed: int) -> Graph:
    """Layers, merges and splits wired at random, in modules inside modules."""
    rng = random.Random(seed)
    b = GraphBuilder(f"any-{seed}", root_type="Net")

    def shape() -> tuple[int, ...]:
        return (1, rng.choice((8, 16, 64, 128)), *rng.choice(((), (), (7, 7))))

    tensors = [(b.input(shape(), label=f"x{k}"), 0) for k in range(rng.choice((1, 1, 2, 3)))]
    around = [ROOT]  # the modules around the next layer
    nested = rng.choice((0.0, 0.15, 0.3))
    for i in range(rng.choice((4, 8, 14, 22))):
        if rng.random() < nested and len(around) < 4:
            around.append(b.group(f"block{i}", "Block", parent=around[-1]))
        elif rng.random() < nested and len(around) > 1:
            around.pop()
        op, category, inputs, outputs = rng.choice(
            (
                ("Linear", C.LINEAR, 1, 1),
                ("Conv2d", C.CONV, 1, 1),
                ("LayerNorm", C.NORM, 1, 1),
                ("MultiheadAttention", C.ATTENTION, rng.choice((1, 2, 3)), 1),
                ("LSTM", C.RECURRENT, rng.choice((1, 2)), rng.choice((1, 3))),
                ("split", C.RESHAPE, 1, rng.choice((2, 3, 6))),
                ("add", C.MERGE, 2, 1),
                ("cat", C.MERGE, rng.choice((2, 3, 4)), 1),
            )
        )
        layer = b.node(op, category=category, group=around[-1], outputs=[shape()] * outputs)
        near = tensors[-6:] if rng.random() < 0.7 else tensors
        for source, port in rng.sample(near, min(inputs, len(near))):
            b.edge(source, layer, source_port=port)
        tensors += [(layer, port) for port in range(outputs)]
    b.output(layer)
    return b.build()


def encoder_decoder(seed: int) -> Graph:
    """A U-Net, with or without: frames, residual blocks, several of them per level, cropped
    skips, a time step that the blocks read, and outputs on several levels."""
    rng = random.Random(seed)
    framed, residual, timed, cropped, watched = (rng.random() < 0.5 for _ in range(5))
    levels, blocks = rng.choice((3, 3, 4)), rng.choice((1, 1, 2, 3))
    b = GraphBuilder(f"u-{seed}", root_type="UNet")

    def layer(op: str, category: C, size: int, *sources: str, group: str = ROOT) -> str:
        n = b.node(op, category=category, group=group, outputs=[(1, 16, size, size)])
        for source in sources:
            b.edge(source, n)
        return n

    def block(name: str, x: str, size: int) -> str:
        group = b.group(name, "Block", module=name) if framed else ROOT
        last = layer("Conv2d", C.CONV, size, x, group=group)
        if timed and rng.random() < 0.8:
            shift = layer("Linear", C.LINEAR, size, time, group=group)
            last = layer("add", C.MERGE, size, last, shift, group=group)
        last = layer("Conv2d", C.CONV, size, last, group=group)
        if residual:
            straight = rng.random() < 0.5
            skip = x if straight else layer("Conv2d", C.CONV, size, x, group=group)
            last = layer("add", C.MERGE, size, skip, last, group=group)
        return last

    x = b.input((1, 3, 64, 64), label="x")
    if timed:
        step = b.input((1, 1), label="t")
        time = b.node("Embedding", category=C.EMBEDDING, outputs=[(1, 128)])
        b.edge(step, time)
    skips = []
    for k in range(levels):
        for n in range(blocks):
            x = block(f"down{k}.{n}", x, 64 >> k)
        skips.append(layer("Crop", C.RESHAPE, (64 >> k) - 4, x) if cropped else x)
        x = layer("MaxPool2d", C.RESAMPLE, 32 >> k, x)
    x = block("bottom", x, 64 >> levels)
    for k in reversed(range(levels)):
        x = layer("ConvTranspose2d", C.CONV, 64 >> k, x)
        x = layer("cat", C.MERGE, 64 >> k, x, skips[k])
        for n in range(blocks):
            x = block(f"up{k}.{n}", x, 64 >> k)
        if watched and k:
            b.output(layer("Conv2d", C.CONV, 64 >> k, x), label=f"level {k}")
    b.output(layer("Conv2d", C.CONV, 64, x))
    return b.build()


def recurrent_network(seed: int) -> Graph:
    """A cell of random operations with one to three states, called once per time step."""
    rng = random.Random(seed)
    steps, count, size = rng.choice((2, 3, 4)), rng.choice((1, 1, 2, 3)), rng.choice((3, 5, 8, 12))
    b = GraphBuilder(f"cell-{seed}", root_type="Net")
    kinds = (
        ("Linear", C.LINEAR, 1),
        ("sigmoid", C.ACTIVATION, 1),
        ("LayerNorm", C.NORM, 1),
        ("add", C.MERGE, 2),
        ("mul", C.MERGE, 2),
    )
    plan = []  # what the cell does, the same in every step: (operation, category, its inputs)
    for i in range(1 + count, 1 + count + size):  # what comes in, the states, the layers
        op, category, inputs = rng.choice(kinds)
        plan.append((op, category, rng.sample(range(i), min(inputs, i))))
    kept = rng.sample(range(1 + count, 1 + count + size), count)  # the states for the next step

    x, shape = b.input((1, steps, 16), label="x"), (1, 32)
    states = [
        b.node("zeros", category=C.TENSOR, label=f"s{k}", outputs=[shape]) for k in range(count)
    ]
    cells = [invocation_id("cell", t) for t in range(steps)]
    for t, cell in enumerate(cells):
        group = b.group(cell, "Cell", module="cell", call_index=t)
        frame = b.node("getitem", category=C.RESHAPE, outputs=[(1, 16)])
        b.edge(x, frame)
        made = [frame, *states]
        for op, category, inputs in plan:
            n = b.node(op, category=category, group=group, call_index=t, outputs=[shape])
            for i in inputs:
                b.edge(made[i], n)
            made.append(n)
        states = [made[i] for i in kept]
    head = b.node("Linear", category=C.LINEAR, outputs=[(1, 4)])
    b.edge(states[0], head)
    b.output(head)
    b.repeat(cells, RepeatKind.TIME, repeat_id="cell-steps")
    return b.build()
