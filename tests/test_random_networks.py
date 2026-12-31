"""Every network gets a sound figure, also one that looks like no other (no torch needed).

If one fails, its name says which it is: ``any_network(17)``, say. To look at it, draw the graph
with ``get_view("block").draw(...)`` as below."""

from __future__ import annotations

from itertools import product

import pytest
from layout_checks import check_scene
from random_networks import any_network, encoder_decoder, recurrent_network

from tensorgami.layout import Direction, LayoutOptions
from tensorgami.style import load_theme
from tensorgami.views import get_view


@pytest.mark.parametrize("seed", range(16))
@pytest.mark.parametrize(
    "make", [any_network, encoder_decoder, recurrent_network], ids=lambda make: make.__name__
)
def test_random_networks_keep_the_invariants(make, seed):
    """No overlaps, no wire through a box, no two tensors on one line, no endless rows…: in
    both directions, in level boxes and upright ones, folded as far as each level goes."""
    graph = make(seed)
    for style, direction, level in product(("default", "origami"), Direction, (1, 2, 3)):
        theme = load_theme(style)
        options = LayoutOptions(direction=direction, wrap_width=900, wrap_height=900)
        shown, scene = get_view("block").draw(graph, theme, level=level, options=options)
        try:
            check_scene(scene, shown, theme)
            length = scene.width if direction is Direction.LEFT_RIGHT else scene.height
            assert length <= 2000, f"{length:.0f} px long"
        except AssertionError as error:
            raise AssertionError(f"{style}, {direction}, level {level}: {error}") from error
