"""``fig.animate()``: the figure lighting up as the model runs, the data travelling between its
steps, and its playback as an animated SVG and a player (roadmap steps 14a, 14b, 14c)."""

from __future__ import annotations

import dataclasses
import xml.etree.ElementTree as ET

import pytest

from tensorgami.api.animation import Animation
from tensorgami.api.figure import Figure
from tensorgami.ir import LOOP, GraphBuilder, RepeatKind
from tensorgami.layout import layout
from tensorgami.render import Emphasis, render_svg
from tensorgami.vocabulary import EdgeKind
from tensorgami.vocabulary import OpCategory as C


def branches():
    """input → a → (b1 → b2 | c) → add → output, a buffer into add, a training loss on it."""
    b = GraphBuilder("branches")
    x = b.input((1, 8))
    a = b.node("Linear", category=C.LINEAR, module="a", outputs=[(1, 8)])
    b1 = b.node("Linear", category=C.LINEAR, module="b1", outputs=[(1, 8)])
    b2 = b.node("Linear", category=C.LINEAR, module="b2", outputs=[(1, 8)])
    c = b.node("Linear", category=C.LINEAR, module="c", outputs=[(1, 8)])
    buf = b.node("constant", category=C.TENSOR, label="bias", outputs=[(1, 8)])
    add = b.node("add", category=C.MERGE, outputs=[(1, 8)])
    b.chain([x, a, b1, b2, add])
    b.edge(a, c)
    b.edge(c, add)
    b.edge(buf, add)
    out = b.output(add)
    b.edge(add, a, EdgeKind.TRAINING)  # flows back: not something `a` waits for
    return b.build(), dict(x=x, a=a, b1=b1, b2=b2, c=c, buf=buf, add=add, out=out)


def figure(graph, theme):
    return Figure(layout(graph, theme), theme, graph)


def loop(kind: RepeatKind):
    """x → [a → b] ×3 → out, in a frame around no module; over time, b's result goes back to a."""
    b = GraphBuilder("loop")
    x = b.input((1, 8))
    frame = b.group("loop:n1", LOOP, module="")
    first, last = (b.node("Linear", category=C.LINEAR, group=frame, outputs=[(1, 8)]) for _ in "ab")
    b.chain([x, first, last])
    if kind is RepeatKind.TIME:
        b.edge(last, first, EdgeKind.STATE)
    b.output(last)
    graph = b.build()
    groups = (dataclasses.replace(g, count=3, repeat=kind) if g.id else g for g in graph.groups)
    return dataclasses.replace(graph, groups=tuple(groups)), first, last


def shown(svg: str, at: float | None) -> list[str]:
    """The elements an animated SVG shows at ``at`` (a fraction of its loop), the pulses
    aside; ``None``: what a viewer that does not animate shows."""
    out: list[str] = []

    def visible(element: ET.Element, inherited: bool) -> bool:
        if element.get("visibility"):
            inherited = element.get("visibility") == "visible"
        for animation in element.findall(f"{SVG}animate"):
            if at is not None and animation.get("attributeName") == "visibility":
                times = [float(t) for t in animation.get("keyTimes").split(";")]
                values = animation.get("values").split(";")
                inherited = values[max(i for i, t in enumerate(times) if t <= at)] == "visible"
        return inherited

    def walk(element: ET.Element, seen: bool) -> None:
        for child in element:
            tag = child.tag.removeprefix(SVG)
            if tag in ("animate", "animateMotion", "title", "desc"):
                continue
            if tag == "g":
                if child.get("class") != "tg-pulses":
                    walk(child, visible(child, seen))
            elif seen:
                child.tail = None
                out.append(ET.tostring(child, encoding="unicode"))

    walk(ET.fromstring(svg), True)
    return out


@pytest.mark.parametrize("kind", [RepeatKind.PARALLEL, RepeatKind.TIME])
def test_copies_side_by_side_run_once_all_others_pass_by_pass(theme, kind):
    graph, first, last = loop(kind)
    anim = figure(graph, theme).animate()
    order = [(step.active, *step.badges.values()) for step in anim.steps]
    if kind is RepeatKind.PARALLEL:
        assert [run for run in order if first in run[0] or last in run[0]] == [
            ({first},),
            ({last},),
        ]
        return
    passes = [({node}, f"{k}/3") for k in (1, 2, 3) for node in (first, last)]
    assert [run for run in order if first in run[0] or last in run[0]] == passes
    # into each later pass: over time from the state, in a stack from where the frame begins
    edges = anim.figure.scene.edges
    into = [f for f in anim if any(edges[e].target == first for e in f.pulses)]
    back = [f for f in anim if any(edges[e].kind is EdgeKind.STATE for e in f.pulses)]
    halfway = [any(start > 0 for start in f.starts.values()) for f in into]
    if kind is RepeatKind.TIME:
        assert {anim.steps[f.step + 1].badges["loop:n1"] for f in back} == {"2/3", "3/3"}
        assert not any(halfway)
    else:
        assert not back and any(halfway) and not halfway[0]


def test_steps_build_up_and_end_with_the_still_figure(theme):
    graph, n = branches()
    fig = figure(graph, theme)
    anim = fig.animate(step=0.5, hold=2.0, flow=False)  # one frame per step, as in 14a
    steps = anim.steps
    assert len(anim) == len(steps) == 7 and anim.durations == [0.5] * 6 + [2.0]
    assert [f.step for f in anim] == list(range(7)) and not any(f.pulses for f in anim)
    assert steps[0].active == {n["x"]} and not steps[0].done
    assert steps[3].done == {n["x"], n["a"], n["b1"], n["c"]}
    assert steps[3].of(n["add"]) is Emphasis.PENDING and steps[3].of(n["b2"]) is Emphasis.ACTIVE
    still = render_svg(fig.scene, fig.style)
    assert anim.to_svg(len(steps) - 1) == still  # the last step is the still figure
    assert anim.to_svg(2) != still


def carried(anim, frame):
    """(source, target) of the wires a frame's pulses travel along."""
    edges = anim.figure.scene.edges
    return {(edges[e].source, edges[e].target) for e in frame.pulses}


def test_data_travels_along_the_wires_into_the_next_step(theme):
    graph, n = branches()
    anim = figure(graph, theme).animate(step=0.5, hold=2.0, travel=0.4, fps=10)
    assert len(anim) == 7 + 5 * 4  # four frames of travel before each step of the model's
    # but the first
    assert anim.durations[:6] == [0.5, 0.1, 0.1, 0.1, 0.1, 0.5]
    travel = [f for f in anim if f.pulses]
    assert [f.step for f in travel] == [k for k in range(5) for _ in range(4)]
    assert carried(anim, travel[0]) == {(n["x"], n["a"])}
    assert carried(anim, travel[4]) == {(n["a"], n["b1"]), (n["a"], n["c"])}  # both branches
    into_add = carried(anim, travel[12])  # every input of the merge, the skip from c too
    assert into_add == {(n["b2"], n["add"]), (n["c"], n["add"]), (n["buf"], n["add"])}
    alongs = [f.pulses[next(iter(f.pulses))] for f in travel[:4]]
    assert alongs == sorted(alongs) and 0 < alongs[0] and alongs[-1] < 1
    edges = anim.figure.scene.edges
    assert not any(edges[e].kind is EdgeKind.TRAINING for f in travel for e in f.pulses)


def test_an_animation_is_saved_as_a_gif_and_as_frames(theme, tmp_path):
    from PIL import Image

    graph, _ = branches()
    anim = figure(graph, theme).animate(step=0.4, hold=1.2)
    gif = anim.save(tmp_path / "model.gif", dpi=40)
    with Image.open(gif) as image:
        assert image.n_frames == len(anim)
        durations = []
        for i in range(image.n_frames):
            image.seek(i)
            durations.append(image.info["duration"])
    assert durations == [round(d * 1000) for d in anim.durations]
    assert durations[-1] == 1200 and durations.count(400) == len(anim.steps) - 1
    for fmt in ("png", "svg", "pdf"):
        paths = anim.save_frames(tmp_path / fmt, format=fmt, dpi=40)
        assert [p.name for p in paths][:2] == [f"step-1.{fmt}", f"step-2.{fmt}"]
        assert len(paths) == len(anim.steps) and all(p.stat().st_size > 0 for p in paths)


def test_animation_errors(theme, tmp_path):
    graph, _ = branches()
    fig = figure(graph, theme)
    with pytest.raises(ValueError, match="saved as .gif, .svg, .html or .mp4"):
        fig.animate().save(tmp_path / "model.avi")
    with pytest.raises(ValueError, match="greater than 0"):
        fig.animate(step=0)
    with pytest.raises(ValueError, match="greater than 0"):
        fig.animate(fps=0)
    with pytest.raises(ValueError, match="at most 50"):
        fig.animate(fps=60)
    with pytest.raises(ValueError, match="draw it with tg.draw"):
        Animation(Figure(fig.scene, fig.style))
    with pytest.raises(ValueError, match="format"):
        fig.animate().save_frames(tmp_path, format="jpg")


SVG = "{http://www.w3.org/2000/svg}"


def test_the_player_drives_the_animated_svg(theme, tmp_path):
    graph, _ = branches()
    anim = figure(graph, theme).animate()
    html = anim._repr_html_()
    assert '<svg class="tg-animation"' in html and "<animateMotion" in html
    assert html.count("<script>") == 1 and "pauseAnimations" in html
    for control in ("previous", "play", "next", "time", "step", "speed"):
        assert f'data-tg="{control}"' in html
    assert f"step 1 / {len(anim.steps)}" in html
    _, _, starts = anim._timed()
    assert str([round(s, 3) for s in starts]).replace(" ", "") in html.replace(" ", "")
    ids = {anim.to_html().split('"')[1] for _ in range(2)}
    assert len(ids) == 2  # two players of one animation on a page stay apart
    page = anim.save(tmp_path / "model.html").read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>") and "<title>branches</title>" in page
    svg = anim.save(tmp_path / "model.svg").read_text(encoding="utf-8")
    assert svg == anim.to_svg() and ET.fromstring(svg) is not None
