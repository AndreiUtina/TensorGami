"""U-shaped encoder–decoders and activations that open a module (step 11b; no torch)."""

from __future__ import annotations

import pytest
from ir_fixtures import unet
from layout_checks import check_scene

from tensorgami.ir import U_LEVEL, U_SIDE, USHAPE, Graph, GraphBuilder
from tensorgami.layout import Direction, LayoutOptions, layout
from tensorgami.style import load_theme
from tensorgami.transforms import simplify
from tensorgami.transforms.ushape import FoldUShape
from tensorgami.views import get_view
from tensorgami.vocabulary import OpCategory as C

NO_WRAP = LayoutOptions(wrap_width=None, wrap_height=None)


def folded(levels: int = 3, **options):
    return FoldUShape().apply(simplify(unet(levels, **options), 2))


def diffusion_unet(levels: int = 3) -> Graph:
    """The U-Net of a diffusion model: on every level and at the bottom a residual block, with
    a shortcut of its own, that also reads the embedded time step."""
    b = GraphBuilder("diffusion", root_type="DiffusionUNet")
    x, t = b.input((1, 4, 64, 64), label="x_t"), b.input((1, 1), label="t")
    hidden = b.node("Linear", category=C.LINEAR, module="time.0", outputs=[(1, 32)])
    time = b.node("Linear", category=C.LINEAR, module="time.1", outputs=[(1, 32)])
    b.chain([t, hidden, time])

    def block(name: str, x: str, size: int) -> str:
        shape = (1, 16, size, size)
        group = b.group(name, "ResBlock", module=name)

        def node(op: str, category: C, *sources: str) -> str:
            n = b.node(op, category=category, group=group, outputs=[shape])
            for source in sources:
                b.edge(source, n)
            return n

        first = node("Conv2d", C.CONV, x)
        shifted = node("add", C.MERGE, first, node("Linear", C.LINEAR, time))
        second = node("Conv2d", C.CONV, shifted)
        return node("add", C.MERGE, node("Conv2d", C.CONV, x), second)

    skips = []
    for k in range(levels):
        x = block(f"down{k}", x, 64 >> k)
        skips.append(x)
        smaller = (1, 16, 32 >> k, 32 >> k)
        pool = b.node("AvgPool2d", category=C.RESAMPLE, outputs=[smaller])
        b.edge(x, pool)
        x = pool
    x = block("bottom", x, 64 >> levels)
    for k in reversed(range(levels)):
        shape = (1, 16, 64 >> k, 64 >> k)
        up = b.node("Upsample", category=C.RESAMPLE, outputs=[shape])
        b.edge(x, up)
        cat = b.node("cat", category=C.MERGE, outputs=[(1, 32, *shape[2:])])
        b.edge(up, cat)
        b.edge(skips[k], cat)
        x = block(f"up{k}", cat, 64 >> k)
    b.output(x, label="noise")
    return b.build()


def place(graph):
    return {n.id: (n.params[U_LEVEL], n.params[U_SIDE]) for n in graph.nodes if U_LEVEL in n.params}


# --------------------------------------------------------------------------- folding


# --------------------------------------------------------------------------- the U


def test_nested_skips_become_levels_with_two_sides_and_a_bottleneck():
    g = folded(3)
    (u,) = [x for x in g.groups if x.type_name == USHAPE]
    where = place(g)
    assert {n for n in where} == {n.id for n in g.nodes if n.group == u.id}
    by_op = {(g.node(n).op, level, side) for n, (level, side) in where.items()}
    assert ("cat", 0, "dec") in by_op and ("cat", 2, "dec") in by_op
    assert {side for level, side in where.values() if level == 3} == {"bottom"}
    assert all(g.node(n).op != "input" for n in where)  # the ends stay outside the U
    head = next(n for n in g.nodes if n.op == "Conv2d" and n.module == "head")
    assert where[head.id] == (0, "dec")  # after the outermost merge: it closes the top row


def test_a_dense_block_is_no_u():
    """Every layer reads all before it (DenseNet): that nests, too, but into every merge."""
    b = GraphBuilder("m", root_type="M")
    outputs = [b.node("Conv2d", category=C.CONV, outputs=[(1, 8, 16, 16)])]
    b.edge(b.input((1, 3, 16, 16)), outputs[0])
    for _ in range(6):
        cat = b.node("cat", category=C.MERGE, outputs=[(1, 8, 16, 16)])
        for output in outputs:
            b.edge(output, cat)
        outputs.append(b.node("Conv2d", category=C.CONV, outputs=[(1, 8, 16, 16)]))
        b.edge(cat, outputs[-1])
    b.output(outputs[-1])
    g = simplify(b.build(), 2)
    assert FoldUShape().apply(g) == g


def test_skips_nested_inside_a_repeated_block_are_not_a_u():
    """Three residuals inside each other (Mamba's mixer, say) are one block of a stack."""
    b = GraphBuilder("m", root_type="M")
    last = b.input((1, 8))
    for k in range(2):
        block = b.group(f"blocks.{k}", "Block")
        chain = [
            b.node("Linear", category=C.LINEAR, group=block, outputs=[(1, 8)]) for _ in range(5)
        ]
        b.chain([last, *chain])
        last = chain[-1]
        for source in reversed(chain[:3]):
            add = b.node("add", category=C.MERGE, group=block, outputs=[(1, 8)])
            b.edge(last, add)
            b.edge(source, add)
            last = b.node("LayerNorm", category=C.NORM, group=block, outputs=[(1, 8)])
            b.edge(add, last)
    b.output(last)
    once = simplify(b.build(), 2, fold_layers=False)
    assert FoldUShape().apply(once) != once  # nested deeply enough to look like one
    g = simplify(b.build(), 2)
    assert g.group("blocks.0").count == 2 and FoldUShape().apply(g) == g


def test_what_every_level_reads_stays_before_the_u(theme):
    """The time step of a diffusion model and its embedding are no part of the encoder."""
    g = FoldUShape().apply(simplify(diffusion_unet(3), 2))
    where = place(g)
    embedding = [n.id for n in g.nodes if n.module.startswith("time")]
    assert len(embedding) == 2 and not where.keys() & set(embedding)
    scene = layout(g, theme, NO_WRAP)
    boxes = {n.id: n.box for n in scene.nodes}
    assert max(boxes[n].right for n in embedding) < min(boxes[n].x for n in where)


def test_a_u_of_residual_blocks_keeps_the_invariants():
    """Two wires into the first block, and one more from outside into every other one."""
    theme = load_theme("origami")
    g = FoldUShape().apply(simplify(diffusion_unet(4), 2))
    scene = layout(
        g, theme, LayoutOptions(direction=Direction.TOP_BOTTOM, wrap_width=None, wrap_height=None)
    )
    check_scene(scene, g, theme)


def test_levels_are_rows_with_the_skip_across_the_middle(theme):
    g = folded(3)
    nodes = {n.id: n for n in layout(g, theme, NO_WRAP).nodes}
    where = place(g)
    for level in range(3):
        enc = [nodes[n].box for n, p in where.items() if p == (level, "enc")]
        dec = [nodes[n].box for n, p in where.items() if p == (level, "dec")]
        assert len({b.cy for b in enc + dec}) == 1  # one row per level
        assert max(b.right for b in enc) < min(b.x for b in dec)  # encoder left, decoder right
    rows = [nodes[next(n for n, p in where.items() if p == (k, "enc"))].box.cy for k in range(3)]
    assert rows == sorted(rows)  # deeper levels lower
    bottom = [nodes[n].box for n, p in where.items() if p[1] == "bottom"]
    assert min(b.y for b in bottom) > rows[-1]


# --------------------------------------------------------------------------- blocks ×N in the U


def test_a_deep_u_leaves_out_levels_with_their_frames(theme):
    g = FoldUShape(max_levels=3).apply(simplify(unet(5, blocks=2), 2))
    scene = layout(g, theme, NO_WRAP)
    check_scene(scene, g, theme)
    assert {f.id.split(".")[0] for f in scene.groups} == {
        "down0",
        "down1",
        "down4",
        "up0",
        "up1",
        "up4",
    }
    assert [n.text for n in scene.notes].count("⋮") == 2


# --------------------------------------------------------------------------- merge notes


# --------------------------------------------------------------------------- long levels


def is_u(graph: Graph) -> bool:
    return any(g.type_name == USHAPE for g in graph.groups)


def long_unet(layers: int, levels: int = 3) -> Graph:
    """A U-Net with so many different convolutions on both sides of every level."""
    b = GraphBuilder("long", root_type="LongUNet")
    x = b.input((1, 3, 64, 64))

    def side(x: str, size: int) -> str:
        for k in range(layers):
            conv = b.node("Conv2d", category=C.CONV, outputs=[(1, 16 + 8 * k, size, size)])
            b.edge(x, conv)
            x = conv
        return x

    skips = []
    for k in range(levels):
        skips.append(side(x, 64 >> k))
        x = b.node("MaxPool2d", category=C.RESAMPLE, outputs=[(1, 16, 32 >> k, 32 >> k)])
        b.edge(skips[-1], x)
    for k in reversed(range(levels)):
        up = b.node("Upsample", category=C.RESAMPLE, outputs=[(1, 16, 64 >> k, 64 >> k)])
        cat = b.node("cat", category=C.MERGE, outputs=[(1, 32, 64 >> k, 64 >> k)])
        b.chain([x, up, cat])
        b.edge(skips[k], cat)
        x = side(cat, 64 >> k)
    b.output(x)
    return b.build()


def test_a_u_with_very_long_levels_is_drawn_in_rows(theme):
    """A level stays on one line, so the U would be far wider than any page."""

    def draw(layers: int, **options) -> tuple[Graph, float]:
        options = LayoutOptions(**options)
        shown, scene = get_view("block").draw(long_unet(layers), theme, level=2, options=options)
        check_scene(scene, shown, theme)
        return shown, scene.width

    assert is_u(draw(2)[0])
    shown, length = draw(6)
    assert not is_u(shown) and length < 1.3 * 1100
    for kept in ({"u_levels": 4}, {"wrap_width": None, "wrap_height": None}):  # asked for
        assert is_u(draw(6, **kept)[0])


# --------------------------------------------------------------------------- u_levels


def test_u_levels_is_checked():
    with pytest.raises(TypeError, match="u_levels: expected a whole number ≥ 2"):
        LayoutOptions(u_levels=1)
    assert LayoutOptions(u_levels=4).u_levels == 4
