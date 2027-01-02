"""Graph transforms on small hand-built graphs (no torch needed)."""

from __future__ import annotations

import dataclasses

import pytest
from ir_fixtures import ALL, convlstm, residual_cnn, transformer, vae

from tensorgami.ir import ROOT, Edge, Graph, GraphBuilder, RepeatKind, invocation_id, to_json
from tensorgami.transforms import (
    CollapseCells,
    CollapseGroups,
    CollapseToSystem,
    Depth,
    DetectLayerRepeats,
    DetectRecurrence,
    FoldIntoPrevious,
    FoldRepeats,
    JoinIndexedSums,
    Level,
    Pipeline,
    PruneEmptyGroups,
    RemoveConstants,
    RemoveDeadEnds,
    RemoveLayoutOps,
    RemoveZeroSums,
    details,
    pipeline_for,
    simplify,
)
from tensorgami.transforms.annotate import compose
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


def test_pipeline_applies_in_order_and_nests():
    calls = []

    class Mark:
        def __init__(self, tag):
            self.name = tag

        def apply(self, graph):
            calls.append(self.name)
            return graph

    inner = Pipeline([Mark("b"), Mark("c")])
    Pipeline([Mark("a"), inner, Mark("d")]).apply(residual_cnn())
    assert calls == ["a", "b", "c", "d"]
    assert "Pipeline([a, pipeline, d])" == repr(Pipeline([Mark("a"), inner, Mark("d")]))


def test_normalize_edges_dedupes_and_renumbers_ports():
    edges = [Edge("a", "c", target_port=4), Edge("b", "c", target_port=7), Edge("a", "c")]
    out = normalize_edges(edges)
    assert [(e.source, e.target_port) for e in out] == [("a", 0), ("b", 1)]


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


def test_state_edges_and_time_repeat_are_detected():
    g = DetectRecurrence().apply(no_repeats(convlstm(steps=3)))
    (rep,) = g.repeats
    assert rep.kind is RepeatKind.TIME and rep.groups == ("cell", "cell#1", "cell#2")
    state = [e for e in g.edges if e.kind is EdgeKind.STATE]
    assert state and all(g.node(e.source).group != g.node(e.target).group for e in state)
    assert len(state) == 2 * 2  # h and c, between 3 steps


def test_module_called_twice_without_state_is_not_recurrent():
    b = GraphBuilder()
    x, y = b.input((1, 4)), b.input((1, 4))
    outs = []
    for call, source in enumerate((x, y)):  # a shared encoder applied to two inputs (Siamese)
        g = b.group(invocation_id("encoder", call), "Encoder", module="encoder", call_index=call)
        n = b.node("Linear", category=C.LINEAR, group=g, call_index=call, outputs=[(1, 4)])
        b.edge(source, n)
        outs.append(n)
    merge = b.node("sub", category=C.MERGE, outputs=[(1, 4)])
    b.edge(outs[0], merge)
    b.edge(outs[1], merge)
    b.output(merge)
    g = DetectRecurrence().apply(b.build())
    assert g.repeats == () and all(e.kind is EdgeKind.DATA for e in g.edges)


# --------------------------------------------------------------------------- layer repeats


def test_identical_chained_layers_are_detected():
    g = DetectLayerRepeats().apply(no_repeats(transformer(layers=3)))
    (rep,) = g.repeats
    assert rep.kind is RepeatKind.LAYERS
    assert rep.groups == ("layers.0", "layers.1", "layers.2")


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


@pytest.mark.parametrize(("chained", "same_shape"), [(False, True), (True, False)])
def test_parallel_or_different_layers_are_not_a_stack(chained, same_shape):
    assert DetectLayerRepeats().apply(_branches(chained, same_shape)).repeats == ()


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
        ("Conv2d", C.CONV, {"dilation": (1, 1)}, {"dilation": (2, 2)}, False),
        ("getitem", C.RESHAPE, {"args": ((":", ":4"),)}, {"args": ((":", "4:"),)}, False),
        ("norm", C.OTHER, {"p": 1}, {"p": 2}, False),  # L1, then L2: not a dropout rate
        ("Dropout", C.REGULARIZATION, {"p": 0.1}, {"p": 0.3}, True),
        ("mul", C.OTHER, {"args": (0.5,)}, {"args": (0.25,)}, True),  # a scale follows the depth
        ("mul", C.OTHER, {"weights": ("blocks.0.g",)}, {"weights": ("blocks.1.g",)}, True),
    ],
)
def test_copies_share_their_settings_except_decimals_and_names(op, category, first, second, copies):
    assert counts(fold(stack(first, second, op=op, category=category))) == (
        {"blocks.0": 2} if copies else {}
    )


def test_a_block_named_by_the_user_stays_apart():
    g = stack({}, {}, {})
    groups = [
        dataclasses.replace(x, label="Adapter") if x.id == "blocks.1" else x for x in g.groups
    ]
    assert counts(fold(g)) == {"blocks.0": 3}
    assert counts(fold(dataclasses.replace(g, groups=tuple(groups)))) == {}


def test_a_minus_b_is_not_b_minus_a():
    def differences(*orders: tuple[int, int]) -> Graph:
        b = GraphBuilder()
        last = b.input((1, 8))
        for k, order in enumerate(orders):
            block = b.group(f"blocks.{k}", "Block")
            pair = [
                b.node("Linear", category=C.LINEAR, group=block, outputs=[(1, 8)]) for _ in "ab"
            ]
            sub = b.node("sub", category=C.MERGE, group=block, outputs=[(1, 8)])
            b.chain([last, *pair])
            for i in order:
                b.edge(pair[i], sub)
            last = sub
        b.output(last)
        return b.build()

    assert counts(fold(differences((0, 1), (0, 1)))) == {"blocks.0": 2}
    assert counts(fold(differences((0, 1), (1, 0)))) == {}


# --------------------------------------------------------------------------- cleanup


def test_layout_chains_are_bypassed_with_source_shapes():
    b = GraphBuilder()
    x = b.input((1, 8, 4))
    view = b.node("view", category=C.RESHAPE, outputs=[(1, 32)])
    cont = b.node("contiguous", category=C.RESHAPE, outputs=[(1, 32)])
    fc = b.node("Linear", category=C.LINEAR, outputs=[(1, 2)])
    b.chain([x, view, cont, fc])
    b.output(fc)
    g = RemoveLayoutOps().apply(b.build())
    assert ops(g) == ["input", "Linear", "output"]
    (edge,) = g.in_edges(by_op(g, "Linear")[0].id)
    assert edge.source == "n0" and edge.shape == (1, 8, 4)


def test_multi_output_layout_ops_and_buffer_sources():
    b = GraphBuilder()
    x = b.input((1, 8))
    split = b.node("split", category=C.RESHAPE, outputs=[(1, 4), (1, 4)])
    pe = b.node("getitem", category=C.RESHAPE, params={"weights": ("pe",)}, outputs=[(1, 4)])
    add = b.node("add", category=C.MERGE, outputs=[(1, 4)])
    b.edge(x, split)
    b.edge(split, add)
    b.edge(pe, add)
    b.output(add)
    g = RemoveLayoutOps().apply(b.build())
    assert "split" in ops(g)  # several outputs: structural, kept
    (buffer,) = by_op(g, "getitem")
    assert buffer.category is C.TENSOR and buffer.display_label == "pe"


@pytest.mark.parametrize(
    ("after", "kept"),
    [
        ((1, 64, 392, 392), True),  # U-Net's "copy and crop": only height and width shrink
        ((1, 64, 568), False),  # an index (x[..., 0]): fewer dimensions
        ((1, 32, 568, 568), False),  # a slice of the channels
        ((1, 64, 568, 568), False),  # everything: nothing changes
    ],
)
def test_a_crop_stays_other_indexing_is_bypassed(after, kept):
    b = GraphBuilder()
    x = b.input((1, 1, 572, 572))
    conv = b.node("Conv2d", category=C.CONV, outputs=[(1, 64, 568, 568)])
    item = b.node("getitem", category=C.RESHAPE, outputs=[after])
    b.chain([x, conv, item])
    b.output(item)
    g = RemoveLayoutOps().apply(b.build())
    assert ("getitem" in ops(g)) is kept
    if kept:
        (crop,) = by_op(g, "getitem")
        assert crop.label == "Crop" and crop.params["caption"] == "→ 392×392"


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


def test_folding_respects_branches_groups_and_inputs():
    g = FoldIntoPrevious().apply(vae())
    logvar = next(n for n in g.nodes if n.op == "Linear" and n.id == "n4")
    assert "folded" not in logvar.params  # logvar also feeds an output: not folded into it
    g = FoldIntoPrevious().apply(residual_cnn())
    bn = by_op(g, "BatchNorm2d")[0]
    assert bn.params["folded"] == ("relu",)
    (add,) = by_op(g, "add")
    assert bn in g.predecessors(add.id)  # the skip path now starts at the folded node

    b = GraphBuilder()
    x = b.input((1, 4))
    relu = b.node("relu", category=C.ACTIVATION, outputs=[(1, 4)])
    b.chain([x, relu])
    b.output(relu)
    assert "relu" in ops(FoldIntoPrevious().apply(b.build()))  # never into an input


def test_constants_removed_but_noise_and_buffers_kept():
    g = RemoveConstants().apply(convlstm())
    assert not by_op(g, "new_zeros") and not by_op(g, "zeros_like")
    assert by_op(RemoveConstants().apply(vae()), "randn_like")


def test_what_a_wire_passes_on_its_way_is_not_forgotten():
    b = GraphBuilder()
    turn = b.node("transpose", category=C.RESHAPE, params={"args": (1, 2)}, outputs=[(1, 4, 8)])
    act = b.node("relu", category=C.ACTIVATION, outputs=[(1, 4, 8)])
    fc = b.node("Linear", category=C.LINEAR, outputs=[(1, 4, 8)])
    b.chain([b.input((1, 8, 4)), turn, act, fc])
    b.output(fc)
    g = FoldIntoPrevious().apply(RemoveLayoutOps().apply(b.build()))
    (edge,) = [e for e in g.edges if g.node(e.target).op == "relu"]
    assert edge.through == (("transpose", ("args", (1, 2))),)


@pytest.mark.parametrize(("shape", "kept"), [((1, 9, 9), False), ((9, 8), True)])
def test_a_part_of_a_constant_does_not_go_by_its_name(shape, kept):
    """An index that PyTorch does not report (``recovered``) is told by the sizes."""
    b = GraphBuilder()
    eye = b.node("eye", category=C.TENSOR, outputs=[(9, 9)])
    part = b.node("getitem", category=C.RESHAPE, params={"recovered": True}, outputs=[shape])
    b.edge(eye, part)
    b.output(part)
    assert bool(by_op(RemoveLayoutOps().apply(b.build()), "getitem")) is kept


def test_a_running_total_starts_at_its_first_term():
    """``total = 0``, or zeros, then ``total = total + x``: the first ``+`` adds nothing. A sum
    with any other constant does."""
    from_zeros, from_ones, scalar, half = [], [], {"args": (0,)}, {"args": (0.5,)}
    for op, params, kept in (
        ("zeros", {}, from_zeros),
        ("ones", {}, from_ones),
        ("", scalar, from_zeros),
        ("", half, from_ones),
    ):
        b = GraphBuilder()
        x = b.input((1, 8))
        add = b.node("add", category=C.OTHER, params=params, outputs=[(1, 8)])
        if op:
            b.edge(b.node(op, category=C.TENSOR, outputs=[(1, 8)]), add)
        b.edge(x, add)
        b.output(add)
        kept.append("add" in ops(RemoveZeroSums().apply(RemoveConstants().apply(b.build()))))
    assert (from_zeros, from_ones) == ([False, False], [True, True])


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


@pytest.mark.parametrize("read_before", [True, False])
def test_the_first_copy_keeps_the_sum_that_the_next_one_needs(read_before):
    """Folded, it is where the total of the step before comes in."""
    g = RemoveZeroSums().apply(RemoveConstants().apply(_running_total(read_before)))
    assert len(by_op(g, "add")) == (2 if read_before else 0)


@pytest.mark.parametrize(
    ("change", "joined"),
    [
        ({}, True),
        ({"swapped": True}, True),  # out[rows] = x + out[rows]
        ({"put": ("1:",)}, False),  # back into other rows
        ({"op": "sub"}, False),
        ({"watched": "taken"}, False),  # something else reads the old rows, or the new ones
        ({"watched": "summed"}, False),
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


def test_prune_empty_groups():
    b = GraphBuilder()
    b.group("empty", "Block")
    b.group("outer", "Block")
    b.group("outer.inner", "Block", parent="outer")
    x = b.input((1,))
    n = b.node("relu", group="outer.inner", outputs=[(1,)])
    b.edge(x, n)
    g = PruneEmptyGroups().apply(b.build())
    assert [grp.id for grp in g.groups] == ["", "outer", "outer.inner"]


# --------------------------------------------------------------------------- collapse


def test_recurrent_cells_collapse_to_one_node_per_step():
    g = CollapseCells().apply(DetectRecurrence().apply(no_repeats(convlstm(steps=3))))
    cells = by_op(g, "ConvLSTMCell")
    assert [c.group for c in cells] == ["cell", "cell#1", "cell#2"]
    assert all(c.category is C.RECURRENT for c in cells)
    assert cells[0].output_shapes == ((1, 8, 16, 16), (1, 8, 16, 16))  # h and c leave the cell
    assert cells[0].params["collapsed"] == 12
    links = [e for e in g.edges if e.source == cells[0].id and e.target == cells[1].id]
    assert {e.kind for e in links} == {EdgeKind.STATE} and len(links) == 2


def test_collapse_groups_at_depth_one():
    g = CollapseGroups(depth=1).apply(transformer(layers=2))
    assert ops(g) == ["input", "TransformerEncoderLayer", "TransformerEncoderLayer", "output"]
    with pytest.raises(ValueError):
        CollapseGroups(depth=0)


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


def test_collapse_to_system_keeps_inputs_and_outputs():
    g = CollapseToSystem().apply(vae())
    assert ops(g) == ["input", "VAE", "output", "output", "output"]
    model = by_op(g, "VAE")[0]
    assert len(model.output_shapes) == 3 and [grp.id for grp in g.groups] == [""]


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


def test_unrolled_time_keeps_every_step():
    g = simplify(convlstm(steps=4), Level.LAYERS, fold_time=False)
    assert len(by_op(g, "ConvLSTMCell")) == 4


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


def _found(*rows: int, op: str = "nonzero") -> Graph:
    """Layers that each work on some rows of their own."""
    b = GraphBuilder()
    last = b.input((8, 4))
    for k, n in enumerate(rows):
        layer = b.group(f"layers.{k}", "Layer")
        found = b.node(op, category=C.OTHER, group=layer, outputs=[(n,)])
        fc = b.node("Linear", category=C.LINEAR, group=layer, outputs=[(n, 4)])
        put = b.node("index_add", category=C.OTHER, group=layer, outputs=[(8, 4)])
        b.chain([last, found, fc, put])
        b.edge(last, put)
        last = put
    b.output(last)
    return b.build()


def test_a_size_that_depends_on_the_input_may_differ():
    g = fold(_found(3, 5, 0))
    assert counts(g) == {"layers.0": 3}
    assert by_op(g, "Linear")[0].output_shapes == ((None, 4),)  # each has its own
    assert by_op(g, "index_add")[0].output_shapes == ((8, 4),)
    assert {e.shape for e in g.edges if g.node(e.source).op == "Linear"} == {(None, 4)}
    assert by_op(fold(_found(3, 3)), "Linear")[0].output_shapes == ((3, 4),)
    assert counts(fold(_found(3, 5, op="topk"))) == {}  # a number that someone chose


@pytest.mark.parametrize(
    ("modules", "name"),
    [
        (("net.layers.0", "net.layers.1"), "layers"),
        (("critic1", "critic2"), "critic"),
        (("stages.0.1", "stages.0.2"), "stages"),
        (("a.body", "b.body"), ""),  # the same last part: that is the name already
    ],
)
def test_a_container_has_a_name_that_holds_for_every_copy(modules, name):
    b = GraphBuilder()
    last = b.input((1, 8))
    for k, module in enumerate(modules):
        block = b.group(f"g{k}", "Sequential", module=module)
        layers = [b.node("Linear", category=C.LINEAR, group=block, outputs=[(1, 8)])] * 1
        layers.append(b.node("LayerNorm", category=C.NORM, group=block, outputs=[(1, 8)]))
        b.chain([last, *layers])
        last = layers[-1]
    b.output(last)
    g = fold(b.build())
    assert (g.group("g0").count, g.group("g0").label) == (2, name)


def test_a_cell_that_other_layers_depend_on_step_by_step_stays_as_it_is():
    """Folded, the cell would feed the layers between its steps, and they would feed it."""
    b = GraphBuilder()
    last = b.input((1, 4))
    for t, between in enumerate(("Linear", "Conv1d", "")):
        cell = b.node(
            "GRUCell", category=C.RECURRENT, module="cell", call_index=t, outputs=[(1, 4)]
        )
        b.edge(last, cell)
        last = cell
        if between:
            last = b.node(between, category=C.LINEAR, module=f"m{t}", outputs=[(1, 4)])
            b.edge(cell, last)
    b.output(last)
    graph = b.build()
    edges = tuple(
        dataclasses.replace(e, kind=EdgeKind.STATE) if graph.node(e.target).op == "GRUCell" else e
        for e in graph.edges
    )
    cells = by_op(FoldRepeats().apply(dataclasses.replace(graph, edges=edges)), "GRUCell")
    assert [c.count for c in cells] == [1, 1, 1]


def test_a_folded_box_says_only_what_holds_for_every_copy():
    rates = [{"p": p, "inplace": False} for p in (0.1, 0.2, 0.3)]
    (drop,) = by_op(fold(stack(*rates, op="Dropout", category=C.REGULARIZATION)), "Dropout")
    assert dict(drop.params) == {"inplace": False}


def test_a_table_of_each_copy_keeps_the_name_they_share():
    b = GraphBuilder()
    last = b.input((1, 8))
    for k in range(2):
        block = b.group(f"blocks.{k}", "Block")
        weights = {"weights": (f"{block}.pos",)}
        table = b.node("getitem", category=C.RESHAPE, group=block, params=weights, outputs=[(1, 8)])
        add = b.node("add", category=C.MERGE, group=block, outputs=[(1, 8)])
        b.edge(last, add)
        b.edge(table, add)
        last = add
    b.output(last)
    g = simplify(b.build(), Level.LAYERS)
    assert counts(g) == {"blocks.0": 2}
    (table,) = [n for n in g.nodes if n.category is C.TENSOR]
    assert table.label == "pos" and table.params["weights"] == ("blocks.pos",)  # not "blocks.0.pos"


def test_a_cell_keeps_its_name_when_its_last_step_does_less():
    """What the last step computes and nobody reads is not in the trace."""
    g = CollapseCells().apply(DetectRecurrence().apply(no_repeats(convlstm(steps=3))))
    last = by_op(g, "ConvLSTMCell")[-1]
    shorter = dataclasses.replace(last, params={**last.params, "collapsed": 11})
    g = dataclasses.replace(g, nodes=tuple(shorter if n is last else n for n in g.nodes))
    (cell,) = by_op(FoldRepeats([RepeatKind.TIME]).apply(g), "ConvLSTMCell")
    assert "collapsed" in cell.params  # the mark of a module drawn as one box, by its name


def test_copies_with_different_structure_are_not_folded():
    g = transformer(layers=2)
    extra = dataclasses.replace(g.nodes[-2], id="extra", group="layers.1")
    changed = dataclasses.replace(g, nodes=(*g.nodes, extra))
    assert FoldRepeats().apply(changed).group("layers.1")  # left alone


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


def sources(graph: Graph, node_id: str) -> list[str]:
    return [n.id for n in graph.predecessors(node_id)]


@pytest.mark.parametrize(
    ("n", "heads", "expected"),
    [
        (4, [1], {"blocks.0": 2, "blocks.2": 2}),  # ×4 would say it reads the last block
        (2, [0], {}),
        (3, [0, 1, 2], {"blocks.0": 3}),  # a head for each copy: three wires leave the frame
    ],
)
def test_a_frame_ends_at_the_copy_that_feeds_another_part(n, heads, expected):
    b = GraphBuilder()
    b.output(blocks(b, b.input((1, 8)), n))
    for k in heads:
        head = b.node("Linear", node_id=f"head{k}", category=C.LINEAR, outputs=[(1, 2)])
        b.edge(f"blocks.{k}.norm", head)
        b.output(head)
    g = fold(b.build())
    assert counts(g) == expected
    assert all(sources(g, f"head{k}") == ["blocks.0.norm"] for k in heads)


def test_copies_that_all_feed_one_box_stay_apart():
    """Folded, a concatenation of three layers would show a single input."""
    b = GraphBuilder()
    blocks(b, b.input((1, 8)), 3)
    cat = b.node("cat", category=C.MERGE, outputs=[(1, 24)])
    for k in range(3):
        b.edge(f"blocks.{k}.norm", cat)
    b.output(cat)
    g = fold(b.build())
    assert counts(g) == {} and len(sources(g, cat)) == 3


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


@pytest.mark.parametrize(("own", "expected"), [(False, {"blocks.0": 3}), (True, {})])
def test_copies_read_the_same_from_outside(own, expected):
    """A mask goes to every layer. A conditioning layer for each would look shared."""
    b = GraphBuilder()
    x = b.input((1, 8))
    extra = [b.node("Linear", category=C.LINEAR, outputs=[(1, 8)]) for _ in range(3 if own else 1)]
    for node in extra:
        b.edge(x, node)
    b.output(blocks(b, x, 3))
    for k in range(3):
        b.edge(extra[k if own else 0], f"blocks.{k}.norm")
    assert counts(fold(b.build())) == expected


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ([("mask", "blocks.0.norm")], {"blocks.1": 2}),  # ×3 would give every block the mask
        # a second tensor handed from block to block: the first one receives none
        ([(f"blocks.{k}.fc", f"blocks.{k + 1}.norm") for k in (0, 1)], {"blocks.1": 2}),
        ([("blocks.0.norm", "blocks.2.norm")], {}),  # the last one also reads two blocks back
    ],
    ids=["first-only", "handed-on", "two-back"],
)
def test_every_copy_has_the_inputs_that_are_drawn(extra, expected):
    b = GraphBuilder()
    x, _ = b.input((1, 8)), b.input((1, 8), node_id="mask")
    b.output(blocks(b, x, 3))
    for source, target in extra:
        b.edge(source, target)
    assert counts(fold(b.build())) == expected


@pytest.mark.parametrize(("slices", "count"), [((0, 1, 2), 3), ((0, 1, 1), 2)])
def test_each_copy_may_read_a_slice_of_its_own(slices, count):
    """The initial states of a stack of cells: one wire from the box that takes them apart."""
    b = GraphBuilder()
    x = b.input((1, 8))
    states = b.node("unbind", category=C.RESHAPE, outputs=[(1, 8)] * 3)
    b.edge(b.input((1, 3, 8)), states)
    b.output(blocks(b, x, 3))
    for k, own in enumerate(slices):
        for op in ("fc", "norm"):  # read twice, as the gates of a cell do
            b.edge(states, f"blocks.{k}.{op}", source_port=own)
    assert counts(fold(b.build())) == {"blocks.0": count}


@pytest.mark.parametrize("crossed", [False, True])
def test_two_tensors_go_in_where_they_were_made_from(crossed):
    """``h, g = a(h), b(g)`` in each block: a frame ×3. In ``h, g = a(g), b(h)`` they change places,
    and the same frame would hide it."""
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
        h, g = (two, one) if crossed else (one, two)
    b.output(h)
    b.output(g)
    assert counts(fold(b.build())) == ({} if crossed else {"blocks.0": 3})


@pytest.mark.parametrize(
    ("into_b", "expected"), [("h", {"blocks.1": 2}), ("y", {"blocks.1": 2}), ("g", {"blocks.0": 3})]
)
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


def test_two_stacks_joined_copy_by_copy_fold_together():
    """The long skips of a U-ViT: the last layer down feeds the first layer up, and so on."""
    b = GraphBuilder()
    down = blocks(b, b.input((1, 8)), 3, "down")
    middle = b.node("Linear", node_id="middle", category=C.LINEAR, outputs=[(1, 8)])
    b.edge(down, middle)
    b.output(blocks(b, middle, 3, "up"))
    for k in range(3):
        b.edge(f"down.{2 - k}.norm", f"up.{k}.norm")
    g = fold(b.build())
    assert counts(g) == {"down.0": 3, "up.0": 3}
    assert sources(g, "up.0.norm") == ["up.0.fc", "down.0.norm"]


@pytest.mark.parametrize(
    ("read", "expected"),
    [((2,), {"step": 3, "step.cells.0": 3}), ((0, 2), {"step": 3, "step.cells.1": 2})],
)
def test_a_stack_in_a_time_step_is_cut_alike_in_every_step(read, expected):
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
    for k in read:
        b.output(states[k])
    g = fold(b.build())
    assert counts(g) == expected
    assert sum(e.kind is EdgeKind.STATE for e in g.edges) == len(by_op(g, "Linear"))


# --------------------------------------------------------------------------- levels


@pytest.mark.parametrize("n", [1, 2, 6])
def test_a_stage_counts_every_layer_it_holds(n):
    """Six equal blocks of two layers are 12 layers, though level 2 draws one block ×6."""
    b = GraphBuilder()
    body = b.group("body", "Sequential")
    last = b.input((1, 8))
    for k in range(n):
        block = b.group(f"body.{k}", "Block", parent=body)
        fc = b.node("Linear", category=C.LINEAR, group=block, outputs=[(1, 8)])
        norm = b.node("LayerNorm", category=C.NORM, group=block, outputs=[(1, 8)])
        b.chain([last, fc, norm])
        last = norm
    b.output(last)
    (stage,) = by_op(simplify(b.build(), Level.STAGES), "Sequential")
    assert stage.params["collapsed"] == 2 * n


@pytest.mark.parametrize("make", ALL.values(), ids=ALL.keys())
def test_every_level_gives_a_valid_smaller_graph(make):
    graph = make()
    sizes = [len(simplify(graph, level).nodes) for level in (3, 2, 1, 0)]
    assert sizes == sorted(sizes, reverse=True)
    assert all(len(simplify(graph, lv).inputs) == len(graph.inputs) for lv in range(4))
    assert all(len(simplify(graph, lv).outputs) == len(graph.outputs) for lv in range(4))


def test_level_presets_are_deterministic_and_inspectable():
    assert to_json(simplify(convlstm(), 2)) == to_json(simplify(convlstm(), 2))
    assert "fold-repeats" in repr(pipeline_for(Level.LAYERS))
    assert repr(pipeline_for(Level.SYSTEM)) == "Pipeline([collapse-to-system])"
    assert "fold-repeats" not in repr(pipeline_for(2, fold_layers=False, fold_time=False))


def test_collapsed_blocks_take_the_colour_of_their_contents():
    from tensorgami.transforms.collapse import content_category

    b = GraphBuilder()
    x = b.input((1, 3, 8, 8))
    feats = b.group("features", "Sequential")
    head = b.group("head", "Sequential")
    mixed = b.group("mixed", "Block")
    prev = x
    for op, cat, grp in [
        ("Conv2d", C.CONV, feats),
        ("MaxPool2d", C.RESAMPLE, feats),
        ("Conv2d", C.CONV, feats),
        ("Linear", C.LINEAR, head),
        ("Conv2d", C.CONV, mixed),
        ("Linear", C.LINEAR, mixed),
    ]:
        n = b.node(op, category=cat, group=grp, outputs=[(1, 4)])
        b.edge(prev, n)
        prev = n
    b.output(prev)
    g = b.build()
    assert content_category(g, "features") is C.CONV  # 2 of 3 compute ops
    assert content_category(g, "head") is C.LINEAR
    assert content_category(g, "mixed") is C.MODULE  # no majority
    stages = CollapseGroups(depth=1).apply(g)
    assert [n.category for n in stages.nodes if n.op != "input" and n.op != "output"] == [
        C.CONV,
        C.LINEAR,
        C.MODULE,
    ]


@pytest.mark.parametrize(
    ("value", "level"),
    [
        (2, Level.LAYERS),
        ("2", Level.LAYERS),
        ("stages", Level.STAGES),
        ("System", Level.SYSTEM),
        ("depth 3", Depth(3)),
        (Depth(2), Depth(2)),
        ("depth 1", Level.STAGES),  # the same thing
        ("Depth 0", Level.SYSTEM),
    ],
)
def test_levels_by_number_or_name(value, level):
    parsed = Level.parse(value)
    assert parsed == level and type(parsed) is type(level)
    assert Level.parse(parsed.name.lower()) == parsed  # as ``fig.level`` gives it


@pytest.mark.parametrize("value", [5, -1, 2.5, True, "deep", "depth", "depth -1", "auto"])
def test_unknown_levels_are_explained(value):
    with pytest.raises(ValueError, match="level must be one of 0 system, 1 stages, 2 layers"):
        simplify(residual_cnn(), value)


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


def test_details_close_the_modules_innermost_first():
    graph = staged()
    levels = details(graph)
    assert levels == [Level.LAYERS, Depth(3), Depth(2), Level.STAGES]
    sizes = [len(simplify(graph, level).nodes) for level in levels]
    assert sizes == sorted(sizes, reverse=True) and len(set(sizes)) == len(sizes)


def test_details_leave_out_what_shows_no_less():
    def network(*modules: str) -> Graph:
        """Three layers in modules inside each other."""
        b = GraphBuilder()
        around = ROOT
        for name in modules:
            around = b.group(name, "Module", parent=around)
        layers = [
            b.node("Linear", category=C.LINEAR, group=around, outputs=[(1, 8)]) for _ in range(3)
        ]
        b.chain([b.input((1, 8)), *layers])
        b.output(layers[-1])
        return b.build()

    assert details(network("body", "body.wrapped")) == [Level.LAYERS, Depth(2)]
    assert details(network("body")) == [Level.LAYERS, Level.STAGES]
    assert details(network()) == [Level.LAYERS]  # nothing to close


def test_details_of_several_models_end_with_one_box_each():
    """That still says how the models are linked; a single model as one box says nothing."""
    graph = compose({"a": staged("a"), "b": staged("b")})
    assert details(graph) == [Level.LAYERS, Depth(3), Depth(2), Level.STAGES, Level.SYSTEM]


def test_twins_agree_over_several_sets_of_them():
    """``d`` is not chosen, so ``c`` is not, and then neither are ``b`` and ``a``."""
    twins = [("a", "b"), ("b", "c"), ("c", "d"), ("x", "y")]
    assert agreed({"a", "b", "c", "x", "y"}, twins) == {"x", "y"}
