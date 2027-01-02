"""Style variants (roadmap step 13): ``dark`` and ``greyscale``, for any style."""

from __future__ import annotations

from ir_fixtures import residual_cnn
from layout_checks import check_scene

from tensorgami.layout import layout
from tensorgami.render import render_svg
from tensorgami.style import (
    TextRole,
    load_style,
)
from tensorgami.style.variants import DARK_BACKGROUND
from tensorgami.transforms import simplify


def test_dark_keeps_the_cards_and_darkens_the_board():
    light, dark = load_style(), load_style(variant="dark")
    assert dark.background == DARK_BACKGROUND
    for category, card in dark.nodes.items():
        assert card.fill == light.nodes[category].fill  # the pastels stay
        assert card.text == light.nodes[category].text  # and so does their dark text
        assert card.opacity == 1.0
        assert card.stroke.contrast_ratio(dark.background) >= 3.0
    for style_ in dark.edges.values():
        assert style_.color.contrast_ratio(dark.background) >= 4.5
    for role in (TextRole.ANNOTATION, TextRole.LEGEND, TextRole.GROUP_TITLE, TextRole.LABEL):
        assert dark.font(role).color.contrast_ratio(dark.background) >= 4.5


def test_greyscale_has_no_colour_and_keeps_wires_apart():
    grey = load_style("origami", "greyscale")
    colours = [grey.background, grey.group.fill, grey.group.stroke]
    colours += [c for s in grey.nodes.values() for c in (s.fill, s.stroke, s.text)]
    colours += [s.color for s in grey.edges.values()] + [f.color for f in grey.fonts.values()]
    assert all(c.r == c.g == c.b for c in colours)
    signatures = {(s.color, s.dash, s.arrow) for s in grey.edges.values()}
    assert len(signatures) == len(grey.edges)


def test_variants_only_recolour(theme):
    """Same layout, other colours: a variant never moves anything."""
    graph = simplify(residual_cnn(), 2)
    plain = layout(graph, theme)
    dark_theme = load_style("default", "dark")
    dark = layout(graph, dark_theme)
    assert [n.box for n in plain.nodes] == [n.box for n in dark.nodes]
    check_scene(dark, graph, dark_theme)
    assert DARK_BACKGROUND.hex in render_svg(dark, dark_theme)
