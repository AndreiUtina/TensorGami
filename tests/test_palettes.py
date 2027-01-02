"""Colour palettes (roadmap step 13): the operations recoloured, for any style."""

from __future__ import annotations

from itertools import product

import pytest

from tensorgami.style import (
    TextRole,
    ThemeValidator,
    apply_palette,
    available_palettes,
    available_styles,
    load_style,
)
from tensorgami.style.palettes import PALETTES
from tensorgami.vocabulary import FOURIER, EdgeKind, OpCategory

VARIANTS = [None, "dark", "greyscale", ["dark", "greyscale"]]


def test_every_look_passes_the_style_checks():
    """Every style, in every variant and palette. Each is validated when it is loaded."""
    for style, variant, palette in product(
        available_styles(), VARIANTS, [None, *available_palettes()]
    ):
        assert ThemeValidator().validate(load_style(style, variant, palette)) == []


def test_a_palette_recolours_the_operations_only():
    base, coloured = load_style("etching"), load_style("etching", palette="mono")
    for category, card in coloured.nodes.items():
        before = base.nodes[category]
        assert (card.shape, card.dash, card.opacity, card.text) == (
            before.shape,
            before.dash,
            before.opacity,
            before.text,
        )
        if category not in (*PALETTES["mono"].colors, FOURIER):  # inputs, merges, reshapes …
            assert card == before
        else:  # opaque or seen through a translucent card, the text stays readable
            detail = coloured.font(TextRole.DETAIL).color
            for text in (card.text, detail):
                assert text.contrast_ratio(card.fill) >= 4.5
            assert card.stroke.contrast_ratio(coloured.background) >= 3.0
    assert coloured.fonts == base.fonts and coloured.boxes == base.boxes


def test_coloured_wires_follow_their_category():
    theme = load_style(palette="vivid")
    assert theme.edge_style(EdgeKind.DATA) == load_style().edge_style(EdgeKind.DATA)
    for kind, category in [
        (EdgeKind.STATE, OpCategory.RECURRENT),
        (EdgeKind.STOCHASTIC, OpCategory.STOCHASTIC),
        (EdgeKind.TRAINING, OpCategory.LOSS),
    ]:
        assert theme.edge_style(kind).color == theme.node_style(category).stroke


def test_unknown_palettes_are_named():
    with pytest.raises(ValueError, match="unknown palette 'pastel'; available: colorblind"):
        apply_palette(load_style(), "pastel")
