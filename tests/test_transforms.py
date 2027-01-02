"""Graph transforms on small hand-built graphs (no torch needed)."""

from __future__ import annotations

import dataclasses

import pytest
from ir_fixtures import convlstm, residual_cnn, transformer, vae

from tensorgami.ir import Edge, Graph, GraphBuilder, RepeatKind, invocation_id, to_json
from tensorgami.transforms import (
    CollapseCells,
    DetectLayerRepeats,
    DetectRecurrence,
    FoldIntoPrevious,
    FoldRepeats,
    JoinIndexedSums,
    Level,
    RemoveConstants,
    RemoveDeadEnds,
    RemoveLayoutOps,
    RemoveZeroSums,
    pipeline_for,
    simplify,
)
from tensorgami.transforms.base import agreed, normalize_edges, ways
from tensorgami.vocabulary import EdgeKind
from tensorgami.vocabulary import OpCategory as C


def no_repeats(graph: Graph) -> Graph:
    return dataclasses.replace(graph, repeats=())


def ops(graph: Graph) -> list[str]:
    return [n.op for n in graph.nodes]


def by_op(graph: Graph, op: str):
    return [n for n in graph.nodes if n.op == op]


# --------------------------------------------------------------------------- composition


def test_a_tensor_read_in_two_ways_is_one_wire():
    """``x @ x.T``: the wire remembers both ways, so that no copy that reads only one is equal."""
    turned = (("t",),)
    (edge,) = normalize_edges([Edge("x", "matmul"), Edge("x", "matmul", through=turned)])
    assert ways(edge) == [(), turned]
    (edge,) = normalize_edges([Edge("x", "add"), Edge("x", "add")])
    assert edge.through == ()


def test_transforms_never_modify_their_input():
    graph = convlstm()
    before = to_json(graph)
    simplify(graph, Level.LAYERS)
    assert to_json(graph) == before


# --------------------------------------------------------------------------- recurrence


# --------------------------------------------------------------------------- layer repeats


def _branches(chained: bool, same_shape: bool = True) -> Graph:
    b = GraphBuilder()
    x = b.input((1, 4))
    prev = x
    for k in range(2):
        g = b.group(f"block{k}", "Block")
        width = 4 if same_shape or k == 0 else 8
        n = b.node("Linear", category=C.LINEAR, group=g, outputs=[(1, width)])
        b.edge(prev if chained else x, n)
        prev = n
    b.output(prev)
    return b.build()


def test_parallel_or_different_layers_are_not_a_stack():
    assert DetectLayerRepeats().apply(_branches(False, True)).repeats == ()


def fold(graph: Graph) -> Graph:
    return FoldRepeats().apply(DetectLayerRepeats().apply(DetectRecurrence().apply(graph)))


def counts(graph: Graph) -> dict[str, int]:
    """What is drawn once for several: group → ×N."""
    return {g.id: g.count for g in graph.groups if g.count > 1}


def stack(*settings: dict, op: str = "Conv2d", category: C = C.CONV) -> Graph:
    """input → blocks.0 → blocks.1 → … → output: one operation each, with these settings."""
    b = GraphBuilder()
    last = b.input((1, 8))
    for k, params in enumerate(settings):
        block = b.group(f"blocks.{k}", "Block")
        node = b.node(op, category=category, group=block, params=params, outputs=[(1, 8)])
        b.edge(last, node)
        last = node
    b.output(last)
    return b.build()


@pytest.mark.parametrize(
    ("op", "category", "first", "second", "copies"),
    [
        ("Conv2d", C.CONV, {"kernel_size": (1, 1)}, {"kernel_size": (3, 3)}, False),
        ("Dropout", C.REGULARIZATION, {"p": 0.1}, {"p": 0.3}, True),
    ],
)
def test_copies_share_their_settings_except_decimals_and_names(op, category, first, second, copies):
    assert counts(fold(stack(first, second, op=op, category=category))) == (
        {"blocks.0": 2} if copies else {}
    )


# --------------------------------------------------------------------------- cleanup


def test_activation_and_dropout_fold_into_the_layer():
    b = GraphBuilder()
    x = b.input((1, 4))
    fc = b.node("Linear", category=C.LINEAR, outputs=[(1, 8)])
    relu = b.node("ReLU", category=C.ACTIVATION, outputs=[(1, 8)])
    drop = b.node("Dropout", category=C.REGULARIZATION, outputs=[(1, 8)])
    head = b.node("Linear", category=C.LINEAR, outputs=[(1, 2)])
    b.chain([x, fc, relu, drop, head])
    b.output(head)
    g = FoldIntoPrevious().apply(b.build())
    assert ops(g) == ["input", "Linear", "Linear", "output"]
    assert g.nodes[1].params["folded"] == ("ReLU", "Dropout")
    assert g.predecessors(g.nodes[2].id) == (g.nodes[1],)


def test_constants_removed_but_noise_and_buffers_kept():
    g = RemoveConstants().apply(convlstm())
    assert not by_op(g, "new_zeros") and not by_op(g, "zeros_like")
    assert by_op(RemoveConstants().apply(vae()), "randn_like")


def test_a_part_of_a_constant_does_not_go_by_its_name():
    """An index that PyTorch does not report (``recovered``) is told by the sizes."""
    b = GraphBuilder()
    eye = b.node("eye", category=C.TENSOR, outputs=[(9, 9)])
    part = b.node("getitem", category=C.RESHAPE, params={"recovered": True}, outputs=[(1, 9, 9)])
    b.edge(eye, part)
    b.output(part)
    assert bool(by_op(RemoveLayoutOps().apply(b.build()), "getitem")) is False


def _running_total(read_before: bool) -> Graph:
    """Two blocks that add to a total, which is 0 before the first."""
    b = GraphBuilder()
    x, total = b.input((1, 8)), None
    blocks = []
    for k in range(2):
        blocks.append(b.group(f"blocks.{k}", "Block"))
        fc = b.node("Linear", category=C.LINEAR, group=blocks[-1], outputs=[(1, 8)])
        params = {} if total and read_before else {"args": (0,)}
        add = b.node("add", category=C.OTHER, group=blocks[-1], params=params, outputs=[(1, 8)])
        b.chain([x, fc, add])
        if total and read_before:
            b.edge(total, add)
        total = add
    b.output(total)
    b.repeat(blocks, RepeatKind.TIME, repeat_id="r")
    return b.build()


def test_the_first_copy_keeps_the_sum_that_the_next_one_needs():
    """Folded, it is where the total of the step before comes in."""
    for read_before, sums in ((True, 2), (False, 0)):
        g = RemoveZeroSums().apply(RemoveConstants().apply(_running_total(read_before)))
        assert len(by_op(g, "add")) == sums


@pytest.mark.parametrize(
    ("change", "joined"),
    [
        ({"swapped": True}, True),  # out[rows] = x + out[rows]
        ({"watched": "taken"}, False),  # something else reads the old rows, or the new ones
    ],
)
def test_a_sum_into_some_rows_is_one_box(change, joined):
    """``out[rows] += x``: take the rows, add, put them back."""
    b = GraphBuilder()
    out, x = b.input((8, 4), label="out"), b.input((3, 4), label="x")
    rows = {"args": (":3",)}
    taken = b.node("getitem", category=C.RESHAPE, params=rows, outputs=[(3, 4)])
    summed = b.node(change.get("op", "add"), category=C.MERGE, outputs=[(3, 4)])
    back = {"args": change.get("put", rows["args"])}
    put = b.node("setitem", category=C.OTHER, params=back, outputs=[(8, 4)])
    b.edge(out, taken)
    for source in (x, taken) if change.get("swapped") else (taken, x):
        b.edge(source, summed)
    b.edge(out, put)
    b.edge(summed, put)
    b.output(put)
    if "watched" in change:
        b.output({"taken": taken, "summed": summed}[change["watched"]])
    g = JoinIndexedSums().apply(b.build())
    assert ("index_add" in ops(g)) is joined and ("setitem" in ops(g)) is not joined
    if joined:
        assert [n.label for n in g.predecessors(by_op(g, "index_add")[0].id)] == ["out", "x"]


def test_what_nothing_needs_is_left_out():
    """The check whether an expert got any tokens. But not a layer whose result the model does
    not return, nor a loss."""
    b = GraphBuilder()
    x = b.input((8, 4))
    fc = b.node("Linear", category=C.LINEAR, module="fc", outputs=[(8, 4)])
    asked = b.node("eq", category=C.OTHER, outputs=[(8,)])
    answer = b.node("any", category=C.OTHER, outputs=[()])
    head = b.node("Linear", category=C.LINEAR, module="unused_head", outputs=[(8, 2)])
    table = b.node("einsum", category=C.OTHER, params={"weights": ("w",)}, outputs=[(8, 2)])
    loss = b.node("mse_loss", category=C.LOSS, outputs=[()])
    b.chain([x, fc, asked, answer])
    for end in (head, table, loss):
        b.edge(fc, end)
    left = b.build()  # without outputs: the model returned something unknown
    assert RemoveDeadEnds().apply(left) == left
    b.output(fc)
    g = RemoveDeadEnds().apply(b.build())
    assert ops(g) == ["input", "Linear", "Linear", "einsum", "mse_loss", "output"]


# --------------------------------------------------------------------------- collapse


def test_equal_blocks_number_their_outputs_alike():
    """Only the last of three equal blocks hands out its first layer, too. As one box, each has
    both outputs, so the box that stands for all three has the one that is read."""
    b = GraphBuilder("m", root_type="M")
    last = b.input((1, 8))
    for k in range(3):
        group = b.group(f"blocks.{k}", "Block", module=f"blocks.{k}")
        first, second = (
            b.node("Linear", category=C.LINEAR, group=group, outputs=[(1, 8)]) for _ in range(2)
        )
        b.chain([last, first, second])
        last = second
    merge = b.node("add", category=C.MERGE, outputs=[(1, 8)])
    b.edge(last, merge)
    b.edge(first, merge)
    b.output(merge)
    g = simplify(b.build(), Level.STAGES)
    assert ops(g) == ["input", "Block", "add", "output"]
    (block,) = by_op(g, "Block")
    assert len(block.output_shapes) == 2 and g.group(block.group).count == 3
    assert {e.source_port for e in g.out_edges(block.id)} == {0, 1}


# --------------------------------------------------------------------------- folding repeats


def test_layer_stack_folds_into_one_counted_copy():
    g = FoldRepeats([RepeatKind.LAYERS]).apply(transformer(layers=3))
    assert [grp.id for grp in g.groups] == ["", "layers.0"]
    assert g.group("layers.0").count == 3 and g.repeats == ()
    out = g.outputs[0]
    assert g.predecessors(out.id)[0].group == "layers.0"  # re-attached to the kept copy


def test_time_steps_fold_into_a_state_loop():
    g = simplify(convlstm(steps=4), Level.LAYERS)
    assert ops(g) == ["input", "ConvLSTMCell", "Conv2d", "output"]
    cell = by_op(g, "ConvLSTMCell")[0]
    assert g.group(cell.group).count == 4
    loops = [e for e in g.out_edges(cell.id) if e.target == cell.id]
    assert len(loops) == 2 and all(e.kind is EdgeKind.STATE for e in loops)


def test_leaf_cells_fold_too():
    b = GraphBuilder()
    x = b.input((1, 3, 4))
    prev = None
    for t in range(3):
        cell = b.node(
            "GRUCell", category=C.RECURRENT, module="cell", call_index=t, outputs=[(1, 4)]
        )
        b.edge(x, cell)
        if prev:
            b.edge(prev, cell)
        prev = cell
    b.output(prev)
    g = FoldRepeats().apply(DetectRecurrence().apply(b.build()))
    (cell,) = by_op(g, "GRUCell")
    assert cell.count == 3
    assert any(e.target == cell.id and e.kind is EdgeKind.STATE for e in g.out_edges(cell.id))


def nested(*layers: int) -> Graph:
    """Stages one after another, of so many equal layers each, with a skip around every layer."""
    b = GraphBuilder()
    last = b.input((1, 8))
    for i, n in enumerate(layers):
        stage = b.group(f"stages.{i}", "Stage")
        for k in range(n):
            layer = b.group(f"{stage}.{k}", "Layer", parent=stage)
            fc = b.node("Linear", category=C.LINEAR, group=layer, outputs=[(1, 8)])
            add = b.node("add", category=C.MERGE, group=layer, outputs=[(1, 8)])
            b.chain([last, fc, add])
            b.edge(last, add)
            last = add
    b.output(last)
    return b.build()


def test_repeats_inside_repeats_fold_too():
    g = fold(nested(2, 2, 2))
    assert counts(g) == {"stages.0": 3, "stages.0.0": 2}
    assert ops(g) == ["input", "Linear", "add", "output"]
    assert [n.op for n in g.predecessors(g.outputs[0].id)] == ["add"]
    # a stage of another length is no copy, but its own layers still fold
    assert counts(fold(nested(2, 3, 3))) == {"stages.0.0": 2, "stages.1": 2, "stages.1.0": 3}


def test_a_cell_keeps_its_name_when_its_last_step_does_less():
    """What the last step computes and nobody reads is not in the trace."""
    g = CollapseCells().apply(DetectRecurrence().apply(no_repeats(convlstm(steps=3))))
    last = by_op(g, "ConvLSTMCell")[-1]
    shorter = dataclasses.replace(last, params={**last.params, "collapsed": 11})
    g = dataclasses.replace(g, nodes=tuple(shorter if n is last else n for n in g.nodes))
    (cell,) = by_op(FoldRepeats([RepeatKind.TIME]).apply(g), "ConvLSTMCell")
    assert "collapsed" in cell.params  # the mark of a module drawn as one box, by its name


@pytest.mark.parametrize(
    "change",
    [
        {"output_shapes": ((1, 8), (1, 8))},
        {"count": 2},
        {"params": {"folded": ("ReLU",)}},
    ],
    ids=["another output", "called twice", "another step"],
)
def test_a_copy_that_was_changed_since_is_not_folded(change):
    """Copies are found first. The steps that follow may leave a part out, or fold a loop."""
    g = DetectLayerRepeats().apply(stack({}, {}, {}))
    last = dataclasses.replace(g.nodes[-2], **change)
    g = dataclasses.replace(g, nodes=(*g.nodes[:-2], last, g.nodes[-1]))
    assert counts(FoldRepeats().apply(g)) == {"blocks.0": 2}


def test_copies_with_loops_of_different_length_are_not_folded():
    g = DetectLayerRepeats().apply(nested(1, 1, 1))
    groups = [dataclasses.replace(x, count=4) if x.id == "stages.2.0" else x for x in g.groups]
    g = FoldRepeats().apply(dataclasses.replace(g, groups=tuple(groups)))
    assert counts(g) == {"stages.0": 2, "stages.2.0": 4}


# one frame ×N stands for its copies only if it can show what each is wired to


def blocks(b: GraphBuilder, source: str, n: int, name: str = "blocks") -> str:
    """n equal blocks (fc → norm) after ``source``, each feeding the next."""
    for k in range(n):
        block = b.group(f"{name}.{k}", "Block")
        fc = b.node(
            "Linear", node_id=f"{block}.fc", category=C.LINEAR, group=block, outputs=[(1, 8)]
        )
        norm = b.node(
            "LayerNorm", node_id=f"{block}.norm", category=C.NORM, group=block, outputs=[(1, 8)]
        )
        b.chain([source, fc, norm])
        source = norm
    return source


def test_copies_whose_results_are_added_one_by_one_stay_apart():
    """``h₁ + h₂ + h₃`` would look like ``h + h + h``."""
    b = GraphBuilder()
    blocks(b, b.input((1, 8)), 3)
    total = "blocks.0.norm"
    for k in (1, 2):
        add = b.node("add", category=C.MERGE, outputs=[(1, 8)])
        b.edge(total, add)
        b.edge(f"blocks.{k}.norm", add)
        total = add
    b.output(total)
    assert counts(fold(b.build())) == {}


def test_copies_read_the_same_from_outside():
    """A conditioning layer for each of them would look shared."""
    b = GraphBuilder()
    x = b.input((1, 8))
    extra = [b.node("Linear", category=C.LINEAR, outputs=[(1, 8)]) for _ in range(3)]
    for node in extra:
        b.edge(x, node)
    b.output(blocks(b, x, 3))
    for k in range(3):
        b.edge(extra[k], f"blocks.{k}.norm")
    assert counts(fold(b.build())) == {}


def test_every_copy_has_the_inputs_that_are_drawn():
    b = GraphBuilder()
    x, _ = b.input((1, 8)), b.input((1, 8), node_id="mask")
    b.output(blocks(b, x, 3))
    for source, target in [("mask", "blocks.0.norm")]:
        b.edge(source, target)
    assert counts(fold(b.build())) == {"blocks.1": 2}


def test_two_tensors_go_in_where_they_were_made_from():
    """In ``h, g = a(g), b(h)`` they change places in each block, and a frame ×3 would hide it."""
    b = GraphBuilder()
    h, g = b.input((1, 8)), b.input((1, 8))
    for k in range(3):
        block = b.group(f"blocks.{k}", "Block")
        one, two = (
            b.node("Linear", node_id=f"{block}.{name}", category=C.LINEAR, group=block)
            for name in "ab"
        )
        b.edge(h, one)
        b.edge(g, two)
        h, g = two, one
    b.output(h)
    b.output(g)
    assert counts(fold(b.build())) == {}


@pytest.mark.parametrize(("into_b", "expected"), [("h", {"blocks.1": 2}), ("y", {"blocks.1": 2})])
def test_each_tensor_that_goes_on_begins_with_one_of_its_own(into_b, expected):
    """In ``h, g = a(h), b(g)``, both may begin with x. And in ``h = a(h) + b(h)``, the first b may
    read y instead. One frame would show other tensors going on than there are."""
    b = GraphBuilder()
    x, y = b.input((1, 8)), b.input((1, 8))
    h, g = x, {"h": x, "y": y, "g": y}[into_b]
    for k in range(3):
        block = b.group(f"blocks.{k}", "Block")
        one, two = (
            b.node("Linear", node_id=f"{block}.{name}", category=C.LINEAR, group=block)
            for name in "ab"
        )
        b.edge(h, one)
        b.edge(g, two)
        h, g = one, two
        if into_b == "y":
            h = g = b.node("add", node_id=f"{block}.add", category=C.MERGE, group=block)
            b.edge(one, h)
            b.edge(two, h)
    b.output(h)
    if into_b != "y":
        b.output(g)
    assert counts(fold(b.build())) == expected


def test_a_stack_in_a_time_step_is_cut_alike_in_every_step():
    """Three cells stacked in each of three steps. Where the last state of the first cell is
    also an output, the last step cannot fold it, so no step does: the steps stay copies."""
    b = GraphBuilder()
    x = b.input((1, 3, 8))
    states: dict[int, str] = {}
    for t in range(3):
        step = b.group(invocation_id("step", t), "Step", call_index=t)
        below = x
        for k in range(3):
            cell = b.group(invocation_id(f"step.cells.{k}", t), "Cell", parent=step, call_index=t)
            node = b.node("Linear", category=C.LINEAR, group=cell, call_index=t, outputs=[(1, 8)])
            b.edge(below, node)
            if k in states:
                b.edge(states[k], node)
            states[k] = below = node
    for k in (2,):
        b.output(states[k])
    g = fold(b.build())
    assert counts(g) == {"step": 3, "step.cells.0": 3}
    assert sum(e.kind is EdgeKind.STATE for e in g.edges) == len(by_op(g, "Linear"))


# --------------------------------------------------------------------------- levels


def test_level_presets_are_deterministic_and_inspectable():
    assert to_json(simplify(convlstm(), 2)) == to_json(simplify(convlstm(), 2))
    assert "fold-repeats" in repr(pipeline_for(Level.LAYERS))
    assert repr(pipeline_for(Level.SYSTEM)) == "Pipeline([collapse-to-system])"
    assert "fold-repeats" not in repr(pipeline_for(2, fold_layers=False, fold_time=False))


@pytest.mark.parametrize(
    ("value", "level"),
    [
        ("stages", Level.STAGES),
        ("depth 1", Level.STAGES),  # the same thing
    ],
)
def test_levels_by_number_or_name(value, level):
    parsed = Level.parse(value)
    assert parsed == level and type(parsed) is type(level)
    assert Level.parse(parsed.name.lower()) == parsed  # as ``fig.level`` gives it


def test_unknown_levels_are_explained():
    with pytest.raises(ValueError, match="level must be one of 0 system, 1 stages, 2 layers"):
        simplify(residual_cnn(), "deep")


def staged(name: str = "net") -> Graph:
    """input → two stages of two different blocks, each with a module of two layers and one
    more layer → a single layer → output."""
    b = GraphBuilder(name, root_type="Net")
    last = b.input((1, 8))
    for i in range(2):
        stage = b.group(f"stage{i}", "Stage")
        for j in range(2):
            block = b.group(f"stage{i}.{j}", "Block", parent=stage)
            mlp = b.group(f"stage{i}.{j}.mlp", "Mlp", parent=block)
            size = 16 * (2 * i + j + 1)
            for group, op, category in (
                (mlp, "Linear", C.LINEAR),
                (mlp, "Linear", C.LINEAR),
                (block, "LayerNorm", C.NORM),
            ):
                node = b.node(op, category=category, group=group, outputs=[(1, size)])
                b.edge(last, node)
                last = node
    head = b.node("Linear", category=C.LINEAR, outputs=[(1, 4)])
    b.edge(last, head)
    b.output(head)
    return b.build()


def test_a_depth_closes_the_modules_that_deep():
    graph = staged()
    assert [n.op for n in simplify(graph, "depth 3").nodes] == [
        *("input", *("Mlp", "LayerNorm") * 4, "Linear", "output"),
    ]
    blocks = simplify(graph, "depth 2")
    assert [n.op for n in blocks.nodes] == ["input", *["Block"] * 4, "Linear", "output"]
    assert {g.id for g in blocks.groups} >= {"stage0", "stage1"}  # still framed
    assert simplify(graph, "depth 1") == simplify(graph, Level.STAGES)
    assert ops(simplify(graph, "depth 4")) == ops(simplify(graph, Level.LAYERS))  # not so deep


def test_twins_agree_over_several_sets_of_them():
    """``d`` is not chosen, so ``c`` is not, and then neither are ``b`` and ``a``."""
    twins = [("a", "b"), ("b", "c"), ("c", "d"), ("x", "y")]
    assert agreed({"a", "b", "c", "x", "y"}, twins) == {"x", "y"}
