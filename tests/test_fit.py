"""Figures made for where they go: ``fit="slide"`` (roadmap step 13c), ``width="3.5in"`` (13b),
and as much detail as is easy to read there, ``level="auto"``."""

from __future__ import annotations

import io
import warnings

import pytest
from ir_fixtures import unet
from layout_checks import check_scene

from tensorgami.api.figure import Figure
from tensorgami.api.fit import (
    PAGE_HEIGHT_IN,
    PAGES,
    SCREEN,
    Drawn,
    check_fit,
    document,
    fit_to_page,
    fit_to_screen,
    parse_length,
)
from tensorgami.ir import USHAPE, Graph, GraphBuilder
from tensorgami.layout import Direction, LayoutOptions, layout
from tensorgami.render.mpl import PX_PER_INCH
from tensorgami.scene import Box, Edge, Node, Note, Point, Scene, SceneError
from tensorgami.style import TextRole, ThemeValidator, available_styles, load_style
from tensorgami.style.variants import presentation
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


def _rows(scene) -> set[int]:
    """The rows of convolutions (the legend's sample box aside)."""
    return {
        round(n.box.cy)
        for n in scene.nodes
        if n.category is C.CONV and not n.id.startswith("legend:")
    }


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


@pytest.mark.parametrize(("page", "aspect"), [("slide", 16 / 9), ("slide-4:3", 4 / 3)])
def test_a_fitted_figure_has_the_pages_proportions(page, aspect):
    drawn = fitted(chain(8), page)
    assert drawn.scene.width / drawn.scene.height == pytest.approx(aspect)
    assert drawn.fitted.page is PAGES[page]
    check_scene(drawn.scene, drawn.graph, drawn.theme)


def test_the_slide_layout_gives_larger_text_than_the_natural_one():
    """The figure's text, once it fills the slide: a long chain folded into rows beats one
    long row and beats the page-width rows of a document."""
    graph = chain(24)
    drawn = fitted(graph)
    page = PAGES["slide"]
    for options in (LayoutOptions(wrap_width=None), LayoutOptions()):  # one row; 1100 px rows
        natural = layout(graph, presentation(load_style()), options)
        scale = min(
            page.width_in * PX_PER_INCH / natural.width,
            page.height_in * PX_PER_INCH / natural.height,
        )
        label = drawn.theme.font(TextRole.LABEL).size * scale * 0.75
        assert drawn.fitted.label_pt >= label - 0.01
    assert len(_rows(drawn.scene)) >= 3


@pytest.mark.filterwarnings("ignore:on a 16.9 slide")  # one long row: small text, on purpose
def test_a_wrap_length_given_by_the_caller_stays():
    assert len(_rows(fitted(chain(12), wrap_width=None).scene)) == 1


def test_text_too_small_for_a_projector_is_reported():
    with pytest.warns(UserWarning, match=r"box names are [\d.]+ pt.*try level=\"auto\""):
        fitted(chain(150))


def test_the_slide_style_has_larger_text_and_lines_and_still_passes_the_checks():
    for name in available_styles():
        theme = load_style(name)
        slide = presentation(theme)
        assert slide.font(TextRole.LABEL).size == pytest.approx(
            1.35 * theme.font(TextRole.LABEL).size
        )
        assert slide.metrics.node_stroke == pytest.approx(1.5 * theme.metrics.node_stroke)
        assert ThemeValidator().validate(slide) == []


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


def test_unknown_fits_are_named():
    with pytest.raises(ValueError, match="unknown fit 'poster'; available: slide, slide-4:3"):
        check_fit("poster")


def test_a_scene_centred_on_a_larger_canvas():
    scene = Scene(100, 50, title="t")
    scene.add(
        Node("a", Box(10, 10, 20, 10), C.CONV, "A"),
        Node("b", Box(60, 10, 20, 10), C.CONV, "B"),
        Edge("a", "b", via=(Point(40, 15),), label="x", label_at=Point(45, 8)),
        Edge(Point(0, 40), "b"),
        Note(Point(50, 45), "note"),
    )
    centred = scene.centred_in(200, 150)
    assert (centred.width, centred.height, centred.title) == (200, 150, "t")
    assert centred.node("a").box == Box(60, 60, 20, 10)
    first, second = centred.edges
    assert first.via == (Point(90, 65),) and first.label_at == Point(95, 58)
    assert second.source == Point(50, 90) and second.target == "b"
    assert centred.notes[0].at == Point(100, 95)
    with pytest.raises(SceneError):
        scene.centred_in(50, 50)


# --------------------------------------------------------------------------- a paper's column


@pytest.mark.parametrize(
    ("value", "inches"),
    [("3.5in", 3.5), ("8.89cm", 3.5), ("88.9mm", 3.5), ("252pt", 3.5), ("336px", 3.5), (3.5, 3.5)],
)
def test_lengths_in_any_unit(value, inches):
    assert parse_length(value) == pytest.approx(inches)


@pytest.mark.parametrize("value", ["3.5", "wide", "-1in", "0cm", 0, -2, True, None])
def test_lengths_that_are_not_lengths(value):
    with pytest.raises(ValueError, match="width"):
        parse_length(value)


def test_a_document_page_is_at_most_a_page_tall_unless_told():
    assert document("3.5in").height_in == PAGE_HEIGHT_IN == 9.0
    assert document("7in", "4in").height_in == 4.0
    assert document("88mm").name == "3.46 in wide"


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
@pytest.mark.parametrize("level", [Level.LAYERS, "auto"])
def test_a_width_smaller_than_the_margins_is_no_error(level):
    drawn = readable(chain(3), "0.1in", level, strict=False)
    assert drawn.fitted.label_pt < 1


@pytest.mark.filterwarnings("ignore:at 7 in wide")  # 16 boxes in 2 in: small, on purpose
def test_a_height_limit_is_kept():
    scene = column(chain(16), "7in", "2in").scene
    assert scene.height / scene.width * 7 <= 2.0 + 1e-6


def test_text_never_grows_beyond_the_styles_size():
    drawn = column(chain(2), "7in")
    size = drawn.theme.font(TextRole.LABEL).size * 0.75
    assert drawn.fitted.label_pt == pytest.approx(size)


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
@pytest.mark.parametrize(
    ("page", "sizes", "chosen"),
    [
        # 7 in = 672 px. Text 4 % smaller is as good, if the figure takes less of the page…
        ("7in", {None: (2000, 300), 1050: (700, 500), 750: (672, 800)}, (700, 500)),
        # … but not 10 % smaller,
        ("7in", {None: (2000, 300), 1050: (747, 500), 750: (672, 800)}, (672, 800)),
        # nor if it is not easy to read any more (7 of 9 pt: 864 px wide)
        ("7in", {None: (2000, 300), 1050: (880, 500), 750: (850, 1000)}, (850, 1000)),
        ("slide", {None: (3000, 300), 1050: (700, 370), 750: (672, 378)}, (672, 378)),
    ],
)
def test_which_layout_is_taken(page, sizes, chosen):
    page, view, theme = PAGES.get(page) or document(page), Sized(sizes), load_style()
    drawn = fit_to_page(page, chain(1), theme, view, level=Level.LAYERS, options=LayoutOptions())
    width, height = chosen
    scale = min(page.width_in * PX_PER_INCH / width, page.height_in * PX_PER_INCH / height)
    label = drawn.theme.font(TextRole.LABEL).size * 0.75
    assert drawn.fitted.label_pt == pytest.approx(label * (scale if page.slide else min(scale, 1)))


def test_no_layout_is_tried_when_the_text_only_gets_smaller():
    view = Sized({None: (672, 500), 1500: (672, 1500)})
    page, theme = document("7in"), load_style()
    fit_to_page(page, chain(1), theme, view, level=Level.LAYERS, options=LayoutOptions())
    assert view.tried == [float("inf"), 2800, 2200, 1800, 1500]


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


@pytest.mark.parametrize(
    ("page", "graph", "level"),
    [
        ("7in", tower(3, 3, 3), Level.LAYERS),
        ("7in", tower(4, 4, 5), Depth(2)),
        ("3.5in", tower(3, 3, 3), Depth(2)),
        ("3.5in", tower(6, 5, 2), Level.STAGES),
        ("slide", tower(3, 3, 3), Level.LAYERS),
        ("slide", tower(4, 4, 5), Depth(2)),
    ],
)
def test_auto_closes_modules_until_the_text_is_easy_to_read(page, graph, level):
    drawn = readable(graph, page)
    assert drawn.level == level
    assert drawn.fitted.label_pt >= (9.95 if page == "slide" else 6.95)
    levels = details(graph)
    for more in levels[: levels.index(level)]:  # with more detail it would not be, either way
        for direction in Direction:
            pt = readable(graph, page, more, direction=direction).fitted.label_pt
            assert pt < drawn.fitted.label_pt and pt < (9.95 if page == "slide" else 6.95)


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


def test_auto_draws_a_u_in_rows_where_only_these_are_easy_to_read():
    def is_u(drawn: Drawn) -> bool:
        return any(group.type_name == USHAPE for group in drawn.graph.groups)

    drawn = readable(unet(4), "3.5in")
    assert drawn.level is Level.LAYERS and not is_u(drawn)
    assert is_u(readable(unet(4), "7in"))
    kept = readable(unet(4), "3.5in", Level.LAYERS)
    assert is_u(kept) and kept.fitted.label_pt < 6.95


def test_auto_keeps_a_wrap_length_given_by_the_caller():
    """And with it the direction."""
    for wrap_width in (300, 500):
        scene = readable(branches(2, 9), "7in", wrap_width=wrap_width).scene
        boxes = [n.box for n in scene.nodes if n.category is C.LINEAR and n.id[0] == "n"]
        assert 0.7 < (max(b.right for b in boxes) - min(b.x for b in boxes)) / wrap_width < 1.15


@pytest.mark.parametrize("graph", [chain(150), branches(3, 14), branches(3, 18)])
def test_where_nothing_is_easy_to_read_auto_takes_the_largest_text_and_says_so(graph):
    """No module to close here: a larger figure is all that can help."""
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


def test_auto_without_a_page_fits_a_screen():
    """There all text has its natural size, so only the size of the figure counts."""
    theme, view = load_style(), get_view("block")

    def draw(graph: Graph, **options) -> Drawn:
        return fit_to_screen(graph, theme, view, options=LayoutOptions(**options))

    small, large = draw(tower(4, 3, 4)), draw(tower(6, 4, 5))
    assert small.level is Level.LAYERS and large.level == Depth(2)
    assert max(large.scene.width, large.scene.height) <= SCREEN
    assert large.fitted is None
    line = draw(tower(6, 4, 5), wrap_width=None)  # one long row, as the caller wants it
    assert line.level is Level.LAYERS and line.scene.width > 10_000
