"""Figures made for where they go (roadmap step 13): a slide, or a width in a document.

* ``tg.draw(..., fit="slide")`` (13c): a slide is a fixed canvas, so the figure that serves it
  best is the one whose text is largest once it fills the slide. The model is drawn in the
  slide style (larger text and lines, :func:`~tensorgami.style.variants.presentation`), rows
  (or, top → bottom, columns) of several lengths are tried, and the layout that fills the slide
  with the largest text is centred on a canvas of the slide's proportions.
* ``tg.draw(..., width="3.5in")`` (13b): a paper's column. The figure keeps the style's text
  size (box names 9 pt) and is laid out to fit the width, the shortest layout that fits at that
  size; only if none fits does it shrink, as little as it must. A narrower figure is centred on
  a canvas exactly that wide, so ``\\includegraphics{model.pdf}`` places it at true size.
  ``height=`` sets the most it may take (by default a page's text height, 9 in).

``level="auto"`` leaves the detail to the page: every layer if the text is then large enough to
read, otherwise the modules closed, innermost first, until it is.
"""

from __future__ import annotations

import dataclasses
import math
import re
import warnings
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from tensorgami.ir import USHAPE, Graph
from tensorgami.layout import Direction, LayoutOptions
from tensorgami.render.mpl import PT_PER_PX, PX_PER_INCH
from tensorgami.scene import Scene
from tensorgami.style import TextRole, Theme
from tensorgami.style.variants import presentation
from tensorgami.transforms import Depth, Level, details
from tensorgami.views import View

AUTO = "auto"  # level="auto"


@dataclass(frozen=True)
class Page:
    """Where a figure goes. A *slide* is a fixed canvas the figure fills (its text may grow);
    otherwise a width in a document, with the most it may take in height (``None``: as tall as
    it needs), where text keeps the style's size at most."""

    name: str
    width_in: float
    height_in: float | None = None
    slide: bool = False
    aspect: str = ""

    @property
    def readable_pt(self) -> float:
        """The smallest box names that are easy to read there, rounded to 0.1 pt."""
        return (MIN_SLIDE_PT if self.slide else MIN_PAPER_PT) - 0.05


#: PowerPoint, Keynote and Google Slides: 13.33 × 7.5 in widescreen, 10 × 7.5 in standard
PAGES = {
    "slide": Page("slide", 40 / 3, 7.5, slide=True, aspect="16:9"),
    "slide-4:3": Page("slide-4:3", 10.0, 7.5, slide=True, aspect="4:3"),
}

#: row (or column) lengths tried, in px, after everything on one line
LENGTHS = (2800, 2200, 1800, 1500, 1250, 1050, 900, 750, 600, 500, 420, 350, 290)
STEP = 0.92  # from one length to the next, where the detail depends on it too
CLOSE = 0.95  # easy to read and this close to the largest: as good, if the figure is shorter
ENOUGH = 0.6  # with text this much smaller than the largest, still shorter rows are no use

PAGE_HEIGHT_IN = 9.0  # a page's text height (Letter or A4 less margins): the tallest figure
SCREEN = 1400.0  # px: with level="auto", a figure at natural size measures at most so much

MIN_SLIDE_PT = 10.0  # smaller box names are hard to read on a projected slide
MIN_PAPER_PT = 7.0  # smaller box names are hard to read in print

_UNITS = {"in": 1.0, "cm": 1 / 2.54, "mm": 1 / 25.4, "pt": 1 / 72, "px": 1 / PX_PER_INCH}


def parse_length(value: object, what: str = "width") -> float:
    """A length in inches: ``"3.5in"``, ``"8.9cm"``, ``"88mm"``, ``"252pt"``, ``"336px"``, or
    a number of inches."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        inches = float(value)
    elif isinstance(value, str) and (
        match := re.fullmatch(r"\s*(\d*\.?\d+)\s*(in|cm|mm|pt|px)\s*", value)
    ):
        inches = float(match.group(1)) * _UNITS[match.group(2)]
    else:
        raise ValueError(
            f"{what}: a length such as '3.5in', '8.9cm', '88mm' or '252pt' (or a number of "
            f"inches); got {value!r}"
        )
    if not math.isfinite(inches) or inches <= 0:
        raise ValueError(f"{what} must be positive, got {value!r}")
    return inches


def check_fit(fit: str) -> Page:
    if fit not in PAGES:
        raise ValueError(f"unknown fit {fit!r}; available: {', '.join(PAGES)}")
    return PAGES[fit]


def document(width: object, height: object = None) -> Page:
    """A width in a document (``width="3.5in"``), at most ``height`` tall: by default a
    page's text height (9 in), since a figure taller than the page cannot be printed."""
    w = parse_length(width, "width")
    h = parse_length(height, "height") if height is not None else PAGE_HEIGHT_IN
    return Page(f"{w:.3g} in wide", w, h)


@dataclass(frozen=True)
class Fitted:
    """How a figure was fitted: the page, and the size of the box names on it (pt)."""

    page: Page
    label_pt: float


@dataclass(frozen=True)
class Drawn:
    """A figure as it was drawn: what it shows, and in how much detail."""

    graph: Graph
    scene: Scene
    theme: Theme
    level: Level | Depth | None
    fitted: Fitted | None = None


@dataclass(frozen=True)
class _Try:
    """One layout, and how much it is scaled to go on the page."""

    scale: float
    graph: Graph
    scene: Scene
    level: Level | Depth | None

    @property
    def height(self) -> float:
        return self.scene.height * self.scale


def fit_to_page(
    page: Page,
    graph: Graph,
    theme: Theme,
    view: View,
    *,
    level: Level | Depth | str,
    options: LayoutOptions,
    fixed: Collection[str] = (),
) -> Drawn:
    """Draw ``graph`` for ``page``, with the row (or column) length that gives the largest text
    there, on a canvas of the page's width (and, for a slide, its proportions). ``fixed`` names
    the layout options the caller set: those stay. With ``level="auto"``, the most detail that
    is easy to read there."""
    if page.slide:
        theme = presentation(theme)
    fitting = _Fitting(page, graph, theme, view, fixed)
    if level == AUTO:
        best = fitting.most_detail(options)
    else:
        best = fitting.largest_text(level, options)
    scene = best.scene
    if page.slide:  # the slide's proportions
        width, height = scene.width, scene.height
        if width / height > page.width_in / page.height_in:
            height = width * page.height_in / page.width_in
        else:
            width = height * page.width_in / page.height_in
    else:  # exactly the width asked for
        width, height = fitting.width / best.scale, scene.height
    scene = scene.centred_in(max(width, scene.width), height)
    label_pt = fitting.label_pt * fitting.width / scene.width
    _warn_if_small(page, label_pt, auto=level == AUTO)
    return Drawn(best.graph, scene, theme, best.level, Fitted(page, label_pt))


class _Fitting:
    """The search for the best layout on a page."""

    def __init__(
        self, page: Page, graph: Graph, theme: Theme, view: View, fixed: Collection[str]
    ) -> None:
        self.page, self.graph, self.theme, self.view = page, graph, theme, view
        self.fixed = set(fixed)
        self.width = page.width_in * PX_PER_INCH
        self.height = page.height_in * PX_PER_INCH if page.height_in is not None else math.inf
        self.label_pt = theme.font(TextRole.LABEL).size * PT_PER_PX  # at natural size
        self.readable = page.readable_pt / self.label_pt  # the least scale that is easy to read

    def largest_text(self, level: Level | Depth | None, options: LayoutOptions) -> _Try:
        """The layout with the largest text at this level."""
        own = () if self.page.slide else (_inside(self.width, options),)
        return self._best(level, options, [None, *sorted({*LENGTHS, *own}, reverse=True)])

    def _readable(self, level: Level | Depth | None, options: LayoutOptions) -> _Try:
        """The same, looking only where the text can be easy to read: with rows (or columns)
        no longer than the page is wide (or tall) at that size."""
        along = self.width if options.direction is Direction.LEFT_RIGHT else self.height
        longest = _inside(along / self.readable, options)
        most = 2 * self.width * self.height / self.readable**2  # far too much for the page
        return self._best(level, options, [longest * STEP**k for k in range(10)], most)

    def _best(
        self,
        level: Level | Depth | None,
        options: LayoutOptions,
        lengths: Sequence[float | None],
        most: float = math.inf,
    ) -> _Try:
        """The best of the layouts with these row (or column) lengths, from long to short: the
        shortest of those with the largest text or, in a document where that is easy to read,
        with text of about that size. None is tried after one that covers more than ``most``."""
        if not self.page.slide and "legend_width" not in self.fixed:  # it stacks to fit the width
            options = dataclasses.replace(options, legend_width=_inside(self.width, options))
        ways = [dataclasses.replace(options, wrap_width=n, wrap_height=n) for n in lengths]
        if {"wrap_width", "wrap_height"} & self.fixed:  # the caller's own
            ways = [options]
        tries: list[_Try] = []
        for way in ways:
            found = self._draw(level, way)
            tries.append(found)
            largest = max(t.scale for t in tries)
            if found.scale < largest * ENOUGH or found.scene.width * found.scene.height > most:
                break
        least = largest * 0.99
        if largest >= self.readable and not self.page.slide:
            least = max(largest * CLOSE, self.readable)
        return min((t for t in tries if t.scale >= least), key=lambda t: round(t.height))

    def _draw(self, level: Level | Depth | None, options: LayoutOptions) -> _Try:
        shown, scene = self.view.draw(self.graph, self.theme, level=level, options=options)
        scale = min(self.width / scene.width, self.height / scene.height)
        if not self.page.slide:  # a document keeps the style's text size at most
            scale = min(scale, 1.0)
        return _Try(scale, shown, scene, level)

    def most_detail(self, options: LayoutOptions) -> _Try:
        """The first of the levels, from much detail to little, whose text is easy to read on
        the page. If there is none: the last one, with the largest text it can have."""
        for level in details(self.graph):
            tries = [self._readable(level, options)]
            others = self._otherwise(options, tries[0].graph)
            for other in others:
                if tries[-1].scale < self.readable:
                    tries.append(self._readable(level, other))
            if tries[-1].scale >= self.readable:
                return tries[-1]
        tries += [self.largest_text(level, way) for way in (options, *others)]
        largest = max(t.scale for t in tries)
        return next(t for t in tries if t.scale >= largest * 0.99)

    def _otherwise(self, options: LayoutOptions, shown: Graph) -> list[LayoutOptions]:
        """Other ways to draw the same: turned, unless the caller set the direction or how long
        a row is, and with a U drawn in rows."""
        others = []
        if not {"direction", "wrap_width", "wrap_height"} & self.fixed:
            left_right = options.direction is Direction.LEFT_RIGHT
            turned = Direction.TOP_BOTTOM if left_right else Direction.LEFT_RIGHT
            others.append(dataclasses.replace(options, direction=turned))
        if "u_shape" not in self.fixed and any(g.type_name == USHAPE for g in shown.groups):
            others.append(dataclasses.replace(options, u_shape=False))
        return others


def _inside(length: float, options: LayoutOptions) -> float:
    """What the figure's margins leave of a length."""
    return max(length - 2 * options.margin, 0.0)


def fit_to_screen(graph: Graph, theme: Theme, view: View, *, options: LayoutOptions) -> Drawn:
    """``level="auto"`` at natural size, where all text is easy to read: the most detail with
    which the figure still fits a screen, more or less (or the least, if none does)."""
    lengths = (options.wrap_width, options.wrap_height)
    most = max(SCREEN, *(math.inf if length is None else 1.3 * length for length in lengths))
    for level in details(graph):
        shown, scene = view.draw(graph, theme, level=level, options=options)
        if max(scene.width, scene.height) <= most:
            break
    return Drawn(shown, scene, theme, level)


def _warn_if_small(page: Page, label_pt: float, *, auto: bool) -> None:
    if label_pt >= page.readable_pt - 1e-6:
        return
    advice = [] if auto else ['level="auto" (closes modules until they are easy to read)']
    if page.slide:
        where, small = f"on a {page.aspect} slide", "small for a projector"
    else:
        where, small = f"at {page.width_in:.3g} in wide", "small in print"
        advice.append("a larger figure")
    hint = f": try {' or '.join(advice)}" if advice else ""
    warnings.warn(f"{where} the box names are {label_pt:.1f} pt, {small}{hint}", stacklevel=4)
