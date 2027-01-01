"""U-shaped encoder–decoders and activations that open a module (step 11b; no torch)."""

from __future__ import annotations

import dataclasses

import pytest
from ir_fixtures import ALL, residual_cnn, unet
from layout_checks import check_scene, routes

from tensorgami.ir import U_LEVEL, U_SIDE, USHAPE, Graph, GraphBuilder
from tensorgami.layout import Direction, LayoutOptions, layout
from tensorgami.layout.tracks import TRACK
from tensorgami.scene import Side
from tensorgami.style import load_theme
from tensorgami.transforms import FoldIntoPrevious, simplify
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


def test_an_activation_opening_a_module_joins_the_layer_before():
    b = GraphBuilder("m", root_type="M")
    x = b.input((1, 8))
    block = b.group("block", "Block", module="block")
    linear = b.node("Linear", category=C.LINEAR, module="fc", outputs=[(1, 8)])
    b.edge(x, linear)
    act = b.node("LeakyReLU", category=C.ACTIVATION, group=block, outputs=[(1, 8)])
    b.edge(linear, act)
    drop = b.node("Dropout", category=C.REGULARIZATION, group=block, outputs=[(1, 8)])
    b.edge(act, drop)
    b.output(drop)
    g = FoldIntoPrevious().apply(b.build())
    ops = {n.op: n for n in g.nodes}
    assert "LeakyReLU" not in ops and ops["Linear"].params["folded"] == ("LeakyReLU",)
    assert ops["Dropout"].group == "block"  # regularisation stays in its module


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


def test_the_whole_encoder_decoder_is_in_the_u():
    """Layers before the outermost skip open the top encoder row, layers after its merge close
    the top decoder row (U-Net's first convolutions, its 1×1 output layer): nothing of the
    model is left on a line of its own before or after the U."""
    g = FoldUShape().apply(simplify(unet(3, stem=True), 2))
    where = place(g)
    module = {n.module: n.id for n in g.nodes}
    assert where[module["stem"]] == (0, "enc") and where[module["head"]] == (0, "dec")
    assert where[module["up0.conv"]] == (0, "dec")
    assert {n.id for n in g.nodes if not n.is_input and not n.is_output} == set(where)


@pytest.mark.parametrize("make", [residual_cnn, ALL["transformer"], ALL["vae"]])
def test_models_without_nested_skips_are_untouched(make):
    g = simplify(make(), 2)
    assert FoldUShape().apply(g) == g


def test_two_nested_skips_are_not_enough():
    g = simplify(unet(2), 2)
    assert FoldUShape(min_levels=3).apply(g) == g
    assert FoldUShape(min_levels=2).apply(g) != g


def test_a_skip_may_have_layers_of_its_own():
    """U-Net's "copy and crop": the crop stands on the level it belongs to."""
    b = GraphBuilder("m", root_type="M")
    x, crops = b.input((1, 1, 64, 64)), []

    def layer(op: str, category: C, size: int, *sources: str) -> str:
        n = b.node(op, category=category, outputs=[(1, 8, size, size)])
        for source in sources:
            b.edge(source, n)
        return n

    for size in (62, 29, 12):
        x = layer("Conv2d", C.CONV, size, x)
        crops.append(layer("Crop", C.RESHAPE, size - 6, x))
        x = layer("MaxPool2d", C.RESAMPLE, size // 2, x)
    x = layer("Conv2d", C.CONV, 3, x)
    for crop in reversed(crops):
        size = b.get(crop).output_shapes[0][-1]
        x = layer("Conv2d", C.CONV, size, layer("ConvTranspose2d", C.CONV, size, x))
        x = layer("cat", C.MERGE, size, crop, x)
    b.output(x)
    where = place(FoldUShape().apply(b.build()))
    assert [where[crop] for crop in crops] == [(0, "enc"), (1, "enc"), (2, "enc")]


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


def test_the_shortcut_of_a_block_is_no_level():
    """The residual block at the bottom of a diffusion model's U, inside all its skips."""
    g = FoldUShape().apply(simplify(diffusion_unet(3), 2))
    where = place(g)
    assert {level for level, _ in where.values()} == {0, 1, 2, 3}
    assert {where[n.id] for n in g.nodes_under("bottom")} == {(3, "bottom")}


def test_residual_blocks_keep_their_frames_in_the_u():
    """More than a chain of layers: without its frame, nobody could tell what a shortcut
    goes around. Blocks that are a chain show as levels only (U-Net's double convolutions)."""
    g = FoldUShape().apply(simplify(diffusion_unet(3), 2))
    (u,) = [x for x in g.groups if x.type_name == USHAPE]
    blocks = ["down0", "down1", "down2", "bottom", "up2", "up1", "up0"]
    assert [x.id for x in g.groups if x.parent == u.id] == blocks


def test_what_every_level_reads_stays_before_the_u(theme):
    """The time step of a diffusion model and its embedding are no part of the encoder."""
    g = FoldUShape().apply(simplify(diffusion_unet(3), 2))
    where = place(g)
    embedding = [n.id for n in g.nodes if n.module.startswith("time")]
    assert len(embedding) == 2 and not where.keys() & set(embedding)
    scene = layout(g, theme, NO_WRAP)
    boxes = {n.id: n.box for n in scene.nodes}
    assert max(boxes[n].right for n in embedding) < min(boxes[n].x for n in where)


@pytest.mark.parametrize("style", ["default", "origami"])
@pytest.mark.parametrize("direction", list(Direction))
def test_a_u_of_residual_blocks_keeps_the_invariants(style, direction):
    """Two wires into the first block, and one more from outside into every other one."""
    theme = load_theme(style)
    g = FoldUShape().apply(simplify(diffusion_unet(4), 2))
    scene = layout(g, theme, LayoutOptions(direction=direction, wrap_width=None, wrap_height=None))
    check_scene(scene, g, theme)


@pytest.mark.parametrize("direction", list(Direction))
def test_u_layout_keeps_the_invariants(theme, direction):
    g = folded(4)
    check_scene(
        layout(g, theme, LayoutOptions(direction=direction, wrap_width=None, wrap_height=None)),
        g,
        theme,
    )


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


def test_the_u_is_much_narrower_than_the_line(theme):
    g = simplify(unet(4), 2)
    line = layout(g, theme, NO_WRAP)
    u = layout(FoldUShape().apply(g), theme, NO_WRAP)
    assert u.width < 0.6 * line.width


def test_block_view_folds_unless_asked_not_to(theme):
    view = get_view("block")
    shown, _ = view.draw(unet(3), theme, level=2, options=NO_WRAP)
    assert any(g.type_name == USHAPE for g in shown.groups)
    flat = dataclasses.replace(NO_WRAP, u_shape=False)
    shown, _ = view.draw(unet(3), theme, level=2, options=flat)
    assert not any(g.type_name == USHAPE for g in shown.groups)


# --------------------------------------------------------------------------- blocks ×N in the U


def test_a_block_folded_n_times_keeps_its_frame_and_count():
    """The U shows its levels instead of the modules' frames, but a count needs its frame:
    without it, half the layers of this U-Net would be missing from the figure."""
    g = folded(3, blocks=2)
    (u,) = [x for x in g.groups if x.type_name == USHAPE]
    stacks = [x for x in g.groups if x.count > 1]
    assert [(x.id, x.count, x.parent) for x in stacks] == [
        (f"{side}{k}.blocks.0", 2, u.id)
        for side, k in [("down", 0), ("down", 1), ("down", 2), ("up", 2), ("up", 1), ("up", 0)]
    ]
    where = place(g)
    for x in stacks:  # whole, at one place of the U
        assert len({where[n.id] for n in g.nodes_under(x.id)}) == 1
    assert where[g.nodes_under("up1.blocks.0")[0].id] == (1, "dec")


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


@pytest.mark.parametrize("style", ["default", "origami"])
@pytest.mark.parametrize("direction", list(Direction))
def test_counted_frames_stand_in_the_rows_of_the_u(style, direction):
    theme, g = load_theme(style), folded(3, stem=True, blocks=2)
    scene = layout(g, theme, LayoutOptions(direction=direction, wrap_width=None, wrap_height=None))
    check_scene(scene, g, theme)
    assert [f.badge for f in scene.groups] == ["×2"] * 6
    along, across = ("x", "y") if direction is Direction.LEFT_RIGHT else ("y", "x")
    size = {"x": "w", "y": "h"}
    for edge, path in routes(scene, theme):  # wires use a frame's ends, never pass its title
        for a, b in zip(path, path[1:], strict=False):
            if abs(getattr(a, along) - getattr(b, along)) > 0.5:
                continue
            at, (low, high) = getattr(a, along), sorted((getattr(a, across), getattr(b, across)))
            for f in scene.groups:
                start, top = getattr(f.box, along), getattr(f.box, across)
                end, bottom = (
                    start + getattr(f.box, size[along]),
                    top + getattr(f.box, size[across]),
                )
                if start < at < end:
                    assert not low < top < high and not low < bottom < high, (edge.source, f.id)


def test_the_wire_into_a_frame_runs_on_the_line_of_its_row(theme):
    scene = layout(folded(3, blocks=2), theme, NO_WRAP)
    boxes, frames = {n.id: n.box for n in scene.nodes}, {f.id: f.box for f in scene.groups}
    g = folded(3, blocks=2)
    entries = 0
    for edge, path in routes(scene, theme):
        gid = g.node(edge.target).group if isinstance(edge.target, str) else ""
        if gid in frames and g.node(edge.source).group != gid:
            first, turn = path[0], path[1]
            assert first.y == turn.y == boxes[edge.source].cy and turn.x > frames[gid].x
            entries += 1
    assert entries == 2 * 6  # into the convolution and the merge of each block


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


def test_counted_frames_hold_volumes_too(theme):
    shown, scene = get_view("volume").draw(unet(3, blocks=2), theme, level=2, options=NO_WRAP)
    check_scene(scene, shown, theme)
    assert [f.badge for f in scene.groups] == ["×2"] * 6


# --------------------------------------------------------------------------- merge notes


def test_merge_notes_sit_where_no_wire_is(theme):
    b = GraphBuilder("m", root_type="M")
    x = b.input((1, 8))
    a = b.node("Linear", category=C.LINEAR, module="a", outputs=[(1, 8)])
    c = b.node("Linear", category=C.LINEAR, module="c", outputs=[(1, 8)])
    b.edge(x, a)
    b.edge(x, c)
    add = b.node("add", category=C.MERGE, outputs=[(1, 8)])
    b.edge(a, add)
    b.edge(c, add)
    act = b.node("relu", category=C.ACTIVATION, outputs=[(1, 8)])
    b.edge(add, act)
    b.output(act)
    g = simplify(b.build(), 2)
    for direction in Direction:
        scene = layout(
            g, theme, LayoutOptions(direction=direction, wrap_width=None, wrap_height=None)
        )
        (merge,) = [n for n in scene.nodes if n.category is C.MERGE and ":" not in n.id]
        used = {e.entry for e in scene.edges if e.target == merge.id}
        used |= {e.exit for e in scene.edges if e.source == merge.id}
        assert merge.detail == "ReLU" and merge.note_side not in used
        assert merge.note_side in (
            (Side.TOP, Side.BOTTOM) if direction == "LR" else (Side.RIGHT, Side.LEFT)
        )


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


def test_frames_in_a_u_wrap_to_fit_its_rows(theme):
    """Each gets the same part of what the boxes leave free in a row, so equal blocks still
    look alike, but for a wire more or less between two rows."""
    draw, graph = get_view("block").draw, diffusion_unet(3)
    line, flat = draw(graph, theme, level=2, options=NO_WRAP)
    shown, scene = draw(graph, theme, level=2, options=LayoutOptions(wrap_width=1100))
    check_scene(scene, shown, theme)
    assert is_u(line) and is_u(shown)
    assert scene.width < 1.2 * 1100 < flat.width
    heights = [f.box.h for f in scene.groups]
    assert max(heights) - min(heights) <= TRACK


@pytest.mark.parametrize("direction", list(Direction))
def test_a_u_with_very_long_levels_is_drawn_in_rows(theme, direction):
    """A level stays on one line, so the U would be far wider (or taller) than any page."""

    def draw(layers: int, **options) -> tuple[Graph, float]:
        options = LayoutOptions(direction=direction, **options)
        shown, scene = get_view("block").draw(long_unet(layers), theme, level=2, options=options)
        check_scene(scene, shown, theme)
        return shown, scene.width if direction is Direction.LEFT_RIGHT else scene.height

    layers = 6 if direction is Direction.LEFT_RIGHT else 12
    assert is_u(draw(2)[0])
    shown, length = draw(layers)
    assert not is_u(shown) and length < 1.3 * 1100
    for kept in ({"u_levels": 4}, {"wrap_width": None, "wrap_height": None}):  # asked for
        assert is_u(draw(layers, **kept)[0])


# --------------------------------------------------------------------------- u_levels


def test_a_deep_u_can_leave_out_its_middle_levels(theme):
    g = FoldUShape(max_levels=3).apply(simplify(unet(5), 2))
    levels = sorted({lvl for lvl, _ in place(g).values()})
    assert levels == [0, 1, 4, 5]  # the first two, the innermost, the bottleneck
    scene = layout(g, theme, NO_WRAP)
    check_scene(scene, g, theme)
    assert [n.text for n in scene.notes].count("⋮") == 2  # on both sides of the U
    full = layout(FoldUShape().apply(simplify(unet(5), 2)), theme, NO_WRAP)
    assert scene.height < full.height


def test_u_levels_is_checked():
    with pytest.raises(TypeError, match="u_levels: expected a whole number ≥ 2"):
        LayoutOptions(u_levels=1)
    assert LayoutOptions(u_levels=4).u_levels == 4
