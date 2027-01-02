"""The volume view: CNN layers as tensor volumes (step 11c; no torch needed)."""

from __future__ import annotations

from ir_fixtures import residual_cnn
from layout_checks import check_scene

from tensorgami.ir import VOLUME
from tensorgami.layout import LayoutOptions
from tensorgami.transforms import simplify
from tensorgami.transforms.volume import MarkVolumes
from tensorgami.views import get_view


def test_image_tensors_become_volumes_and_vectors_bars():
    g = MarkVolumes().apply(simplify(residual_cnn(), 2))
    marked = {n.op: n.params.get(VOLUME) for n in g.nodes}
    assert marked["input"] == (3, 32, 32)  # the input image is a volume too
    assert marked["Conv2d"] == (16, 32, 32)
    assert marked["Linear"] == (10,)  # a flat vector
    assert marked["add"] is None and marked["output"] is None  # merges and outputs stay


def draw(graph, theme, **options):
    return get_view("volume").draw(
        graph, theme, level=2, options=LayoutOptions(wrap_width=None, wrap_height=None, **options)
    )


def test_volume_view_keeps_the_invariants(theme):
    shown, scene = draw(residual_cnn(), theme)
    check_scene(scene, shown, theme)
