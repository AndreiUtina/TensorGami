"""U-shaped encoder–decoders and activations that open a module (step 11b; no torch)."""

from __future__ import annotations

import dataclasses

import pytest
from ir_fixtures import ALL, residual_cnn, unet
from layout_checks import check_scene, routes

from tensorgami.ir import U_LEVEL, U_SIDE, USHAPE, GraphBuilder
from tensorgami.layout import Direction, LayoutOptions, layout
from tensorgami.scene import Side
from tensorgami.style import load_theme
from tensorgami.transforms import FoldIntoPrevious, simplify
from tensorgami.transforms.ushape import FoldUShape
from tensorgami.views import get_view
from tensorgami.vocabulary import OpCategory as C

NO_WRAP = LayoutOptions(wrap_width=None, wrap_height=None)


def folded(levels: int = 3, **options):
    return FoldUShape().apply(simplify(unet(levels, **options), 2))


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
            last = add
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
