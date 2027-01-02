"""Several models in one figure, links, inputs, losses and notes (step 11e; no torch)."""

from __future__ import annotations

import pytest
from layout_checks import check_scene, overlap

from tensorgami.ir import TRAINS, GraphBuilder
from tensorgami.layout import LayoutOptions, layout
from tensorgami.render.text import HeuristicTextMeasurer
from tensorgami.scene import Box
from tensorgami.style import TextRole
from tensorgami.transforms import simplify
from tensorgami.transforms.annotate import (
    UnknownReference,
    add_input,
    add_loss,
    compose,
    link,
    resolve,
)
from tensorgami.vocabulary import EdgeKind
from tensorgami.vocabulary import OpCategory as C


def generator():
    b = GraphBuilder("G", root_type="Generator")
    z = b.input((1, 16), label="z")
    fc = b.group("fc", "Sequential", module="fc")
    lin = b.node("Linear", category=C.LINEAR, module="fc.0", group=fc, outputs=[(1, 64)])
    b.edge(z, lin)
    out = b.node("Linear", category=C.LINEAR, module="out", outputs=[(1, 64)])
    b.edge(lin, out)
    b.output(out)
    return b.build()


def discriminator():
    b = GraphBuilder("D", root_type="Discriminator")
    image = b.input((1, 64), label="image")
    lin = b.node("Linear", category=C.LINEAR, module="score", outputs=[(1, 1)])
    b.edge(image, lin)
    b.output(lin)
    return b.build()


def gan():
    g = compose({"generator": generator(), "discriminator": discriminator()})
    g = add_input(g, "real image", to="discriminator.image")
    g = link(g, "generator", "discriminator.image", "fake image")
    return add_loss(g, "adversarial", ["discriminator"], trains=["generator", "discriminator"])


def test_references_name_inputs_outputs_modules_and_models():
    g = compose({"generator": generator(), "discriminator": discriminator()})
    assert g.node(resolve(g, "generator.z")).label == "z"
    assert g.node(resolve(g, "generator")).is_output  # a model's name: its output
    assert g.node(resolve(g, "generator.fc")).module == "generator.fc.0"  # a module: its last node
    assert g.node(resolve(g, "discriminator.score")).module == "discriminator.score"
    with pytest.raises(UnknownReference, match="nothing called 'generator.nope'; try one of: z"):
        resolve(g, "generator.nope")


def test_a_loss_compares_tensors_and_trains_models():
    g = gan()
    loss = next(n for n in g.nodes if n.category is C.LOSS)
    assert loss.label == "adversarial" and loss.params[TRAINS] == ("generator", "discriminator")
    (into,) = g.in_edges(loss.id)
    assert g.node(into.source).module == "discriminator.score"  # behind the output pill
    assert any(n.is_output for n in g.nodes)  # which stays an output
    single = add_loss(generator(), "l2", ["output"], trains=["out"])  # a layer, not a frame
    edge = next(e for e in single.edges if e.kind is EdgeKind.TRAINING)
    assert single.node(edge.target).module == "out"


def _two_critics():
    """Two losses on one critic, which stand one below the other, and one on both models."""
    g = gan()
    g = add_loss(g, "gradient penalty", ["discriminator"], trains=["discriminator"])
    return add_loss(g, "l1", ["generator", "discriminator"], trains=["generator", "discriminator"])


@pytest.mark.parametrize(("make", "level", "direction"), [(_two_critics, 0, "LR"), (gan, 2, "TB")])
def test_training_arrows_keep_clear_of_boxes_wires_and_names(theme, make, level, direction):
    """Also where the straight way down from a loss is taken by another box."""
    g = simplify(make(), level)
    scene = layout(g, theme, LayoutOptions(direction=direction, wrap_width=None, wrap_height=None))
    check_scene(scene, g, theme)
    boxes = [n.box for n in scene.nodes]
    arrows = [e for e in scene.edges if e.kind is EdgeKind.TRAINING and isinstance(e.source, str)]
    arrows = [e for e in arrows if not e.source.startswith("legend:")]
    assert len(arrows) == sum(len(n.params.get(TRAINS, ())) for n in g.nodes)
    font = theme.font(TextRole.ANNOTATION)
    for arrow in arrows:
        if arrow.label:
            width = HeuristicTextMeasurer().width(arrow.label, font)
            name = Box.centered(arrow.label_at.x, arrow.label_at.y, width, font.size * 1.2)
            assert not any(overlap(name, box, pad=1) for box in boxes), arrow.label


def test_the_loss_loops_back_over_the_top_into_the_model_beside_it(theme):
    """GAN loss → discriminator: out of the loss's right side, up past the output, left
    above the discriminator and down into it (counterclockwise); the generator, beyond the
    discriminator, is reached from underneath."""
    g = simplify(gan(), 2)
    scene = layout(g, theme, LayoutOptions(wrap_width=None, wrap_height=None))
    loss = next(n.box for n in scene.nodes if n.id.startswith("loss:"))
    arrows = {
        e.via[-1].x: e
        for e in scene.edges
        if e.kind is EdgeKind.TRAINING and e.source == "loss:adversarial"
    }
    into = {}
    for e in arrows.values():
        frame = next((f for f in scene.groups if f.box.x <= e.target.x <= f.box.right), None)
        into[frame.id if frame else "discriminator"] = e
    over = into["discriminator"]
    assert over.exit.value == "right" and over.via[0].x > loss.right  # out of its side
    assert all(p.y < loss.y for p in over.via[1:])  # up and over
    assert over.target.y > over.via[-1].y  # then down into the discriminator's top
    under = into["generator"]
    assert under.exit.value == "bottom" and under.via[0].y > loss.bottom
