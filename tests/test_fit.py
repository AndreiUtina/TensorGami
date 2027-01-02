"""Figures made for where they go: ``fit="slide"`` (roadmap step 13c), ``width="3.5in"`` (13b),
and as much detail as is easy to read there, ``level="auto"``."""

from __future__ import annotations

import io
import warnings

import pytest
from layout_checks import check_scene

from tensorgami.api.figure import Figure
from tensorgami.api.fit import (
    PAGES,
    Drawn,
    document,
    fit_to_page,
    parse_length,
)
from tensorgami.ir import Graph, GraphBuilder
from tensorgami.layout import Direction, LayoutOptions
from tensorgami.render.mpl import PX_PER_INCH
from tensorgami.scene import Scene
from tensorgami.style import TextRole, load_style
from tensorgami.transforms import Depth, Level, details
from tensorgami.views import get_view
from tensorgami.vocabulary import OpCategory as C


def chain(length: int) -> Graph:
    """Layers that differ in what is not written on them: nothing folds."""
    b = GraphBuilder("chain")
    layers = [
        b.node("Conv2d", category=C.CONV, params={"padding": k}, outputs=[(1, 16, 32, 32)])
        for k in range(length)
    ]
    b.chain([b.input((1, 3, 32, 32)), *layers])
    b.output(layers[-1])
    return b.build()


def fitted(graph, page: str = "slide", **options) -> Drawn:
    theme = load_style()
    return fit_to_page(
        PAGES[page],
        graph,
        theme,
        get_view("block"),
        level=Level.OPERATORS,
        options=LayoutOptions.for_style(theme, **options),
        fixed=set(options),
    )


def test_a_slide_figure_is_saved_at_the_slides_size():
    drawn = fitted(chain(8))
    fig = Figure(drawn.scene, drawn.theme, drawn.graph, fitted=drawn.fitted)
    assert fig.inches == pytest.approx((40 / 3, 7.5))
    buffer = io.BytesIO()
    fig.figure.savefig(buffer, format="png", dpi=144)
    from matplotlib.image import imread

    buffer.seek(0)
    assert imread(buffer).shape[:2] == (1080, 1920)
    assert "slide 16:9, box names" in repr(fig)


# --------------------------------------------------------------------------- a paper's column


def test_lengths_in_any_unit():
    assert parse_length("8.89cm") == pytest.approx(3.5)


def test_lengths_that_are_not_lengths():
    with pytest.raises(ValueError, match="width"):
        parse_length("wide")


def column(graph, width: str = "3.5in", height=None, **options) -> Drawn:
    theme = load_style()
    return fit_to_page(
        document(width, height),
        graph,
        theme,
        get_view("block"),
        level=Level.OPERATORS,
        options=LayoutOptions.for_style(theme, **options),
        fixed=set(options),
    )


def test_a_small_network_fits_a_column_at_true_size_and_exactly_its_width():
    """Box names keep the style's 9 pt, and the canvas is exactly 3.5 in wide, the legend
    stacked to fit it."""
    drawn = column(chain(4))
    scene, theme = drawn.scene, drawn.theme
    size = theme.font(TextRole.LABEL).size * 0.75  # 9 pt
    assert drawn.fitted.label_pt == pytest.approx(size)
    assert scene.width == pytest.approx(3.5 * PX_PER_INCH)  # true size: 1 px = 1/96 in
    legend = [n.box for n in scene.nodes if n.id.startswith("legend:")]
    assert max(b.right for b in legend) <= scene.width
    fig = Figure(scene, theme, drawn.graph, fitted=drawn.fitted)
    assert fig.inches[0] == pytest.approx(3.5)
    assert fig.inches[1] == pytest.approx(scene.height / PX_PER_INCH)
    assert fig.to_svg().startswith('<svg xmlns="http://www.w3.org/2000/svg" width="3.5in"')
    assert "3.5 in wide, box names 9 pt" in repr(fig)
    check_scene(scene, drawn.graph, theme)


def test_a_figure_is_never_taller_than_the_page_and_says_when_its_text_shrinks():
    with pytest.warns(UserWarning, match=r"at 3.5 in wide the box names are [\d.]+ pt"):
        drawn = column(chain(60))
    assert drawn.fitted.label_pt < 7
    assert drawn.scene.height / drawn.scene.width * 3.5 <= 9.0 + 1e-6


@pytest.mark.filterwarnings("ignore:at 0.1 in wide")
def test_a_width_smaller_than_the_margins_is_no_error():
    drawn = readable(chain(3), "0.1in", "auto", strict=False)
    assert drawn.fitted.label_pt < 1


class Sized:
    """A view whose figure has these sizes, by row length (the next longer one given)."""

    name = "sized"

    def __init__(self, sizes: dict[float | None, tuple[float, float]]) -> None:
        self.sizes = {length or float("inf"): size for length, size in sizes.items()}
        self.tried: list[float] = []

    def draw(self, graph, theme, *, level, options):
        length = options.wrap_width or float("inf")
        self.tried.append(length)
        return graph, Scene(*self.sizes[min(k for k in self.sizes if k >= length)])


@pytest.mark.filterwarnings("ignore:at 7 in wide")
def test_which_layout_is_taken():
    """The one with the largest text, if that is easy to read in none of them."""
    view = Sized({None: (2000, 300), 1050: (880, 500), 750: (850, 1000)})
    options = LayoutOptions()
    drawn = fit_to_page(
        document("7in"), chain(1), load_style(), view, level=Level.LAYERS, options=options
    )
    label = drawn.theme.font(TextRole.LABEL).size * 0.75
    assert drawn.fitted.label_pt == pytest.approx(label * 7 * PX_PER_INCH / 850)


# --------------------------------------------------------------------------- level="auto"


def tower(stages: int, blocks: int, layers: int) -> Graph:
    """Stages of blocks of layers, each layer a little wider: nothing repeats."""
    b = GraphBuilder("tower", root_type="Tower")
    last, size = b.input((1, 8)), 8
    for i in range(stages):
        stage = b.group(f"stage{i}", "Stage")
        for j in range(blocks):
            block = b.group(f"stage{i}.{j}", "Block", parent=stage)
            for _ in range(layers):
                size += 8
                n = b.node("Linear", category=C.LINEAR, group=block, outputs=[(1, size)])
                b.edge(last, n)
                last = n
    b.output(last)
    return b.build()


def branches(count: int, length: int) -> Graph:
    """Chains of layers side by side, all different, then a merge."""
    b = GraphBuilder("branches")
    x, ends = b.input((1, 8)), []
    for k in range(count):
        size = [(1, 8 * (k + 1))]
        layers = [
            b.node("Linear", category=C.LINEAR, params={"rank": (k, i)}, outputs=size)
            for i in range(length)
        ]
        b.chain([x, *layers])
        ends.append(layers[-1])
    merge = b.node("cat", category=C.MERGE, outputs=[(1, 64)])
    for end in ends:
        b.edge(end, merge)
    b.output(merge)
    return b.build()


def readable(graph: Graph, page: str, level="auto", strict: bool = True, **options) -> Drawn:
    """``graph`` in as much detail as is easy to read on ``page``, without a warning."""
    theme = load_style()
    with warnings.catch_warnings():
        warnings.simplefilter("error" if level == "auto" and strict else "ignore")
        drawn = fit_to_page(
            PAGES.get(page) or document(page),
            graph,
            theme,
            get_view("block"),
            level=level,
            options=LayoutOptions.for_style(theme, **options),
            fixed=set(options),
        )
    check_scene(drawn.scene, drawn.graph, drawn.theme)
    return drawn


def test_auto_closes_modules_until_the_text_is_easy_to_read():
    graph = tower(4, 4, 5)
    drawn = readable(graph, "7in")
    assert drawn.level == Depth(2) and drawn.fitted.label_pt >= 6.95
    levels = details(graph)
    for more in levels[: levels.index(Depth(2))]:  # with more detail it would not be, either way
        for direction in Direction:
            pt = readable(graph, "7in", more, direction=direction).fitted.label_pt
            assert pt < drawn.fitted.label_pt and pt < 6.95


@pytest.mark.filterwarnings("ignore:at 3.5 in wide")
def test_auto_turns_the_figure_unless_the_direction_is_given():
    graph, theme = branches(3, 12), load_style()

    def text(options: LayoutOptions, *fixed: str) -> float:
        page, view = document("3.5in"), get_view("block")
        drawn = fit_to_page(page, graph, theme, view, level="auto", options=options, fixed=fixed)
        check_scene(drawn.scene, drawn.graph, drawn.theme)
        return drawn.fitted.label_pt

    down = LayoutOptions(direction="TB")
    assert text(LayoutOptions()) == text(down, "direction") >= 6.95
    assert text(LayoutOptions(), "direction") < 6.95
    assert text(LayoutOptions(wrap_width=400), "wrap_width") < 6.95  # says how it is drawn, too


def test_where_nothing_is_easy_to_read_auto_takes_the_largest_text_and_says_so():
    """No module to close here: a larger figure is all that can help."""
    graph = branches(3, 14)
    theme, page = load_style(), document("3.5in")
    with pytest.warns(UserWarning, match=r"[\d.]+ pt, small in print: try a larger figure$"):
        drawn = fit_to_page(
            page, graph, theme, get_view("block"), level="auto", options=LayoutOptions()
        )
    assert drawn.level is Level.LAYERS
    for direction in Direction:
        plain = readable(graph, "3.5in", Level.LAYERS, direction=direction)
        assert drawn.fitted.label_pt >= plain.fitted.label_pt * 0.99
    for wrap_width in range(300, 900, 50):  # nor would a row length chosen by hand do better
        plain = readable(graph, "3.5in", Level.LAYERS, wrap_width=wrap_width)
        assert drawn.fitted.label_pt >= plain.fitted.label_pt * 0.95
