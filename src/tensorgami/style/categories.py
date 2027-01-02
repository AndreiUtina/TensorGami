"""How an added category looks (ADR-0009): a colour of its own, and all else as the style has it.

A style file describes the categories that Tensorgami brings along. One that somebody adds gets its
look from them: a box of their shape, a fill as light as theirs, an outline that stands out as much.
So one colour does for every style, palette and variant. A style that tells operations apart by
texture (``etching``) gives it a texture that no other has.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from tensorgami.style.color import BLACK, WHITE, Color
from tensorgami.style.glyphs import NodeStyle, Shape, Texture
from tensorgami.style.theme import Theme
from tensorgami.style.validation import DistinctCategoriesRule
from tensorgami.vocabulary import (
    FOURIER,
    OpCategory,
    add_category,
    is_registered,
    registered_categories,
)

C = OpCategory
#: The categories that have a hue of their own in every style
OPERATIONS = (
    *(C.CONV, C.LINEAR, C.RECURRENT, C.ATTENTION, C.NORM),
    *(C.ACTIVATION, C.RESAMPLE, C.EMBEDDING, C.STOCHASTIC, C.LOSS),
)
#: For a category without a colour: what these leave free, the best one first
SPARE = ("#0dcfff", "#0be60b", "#e8ff8c")
SHAPES = {"box": None, "pill": Shape.PILL, "circle": Shape.CIRCLE}
OUTLINE = 3.05  # against the background: WCAG's 3 : 1, with room for rounding
DISTINCT = DistinctCategoriesRule()


@dataclass(frozen=True)
class Look:
    """What was asked for when the category was added."""

    color: Color | None = None  # None: as quiet as "Other operation"
    shape: Shape | None = None  # None: a box, whatever that is in the style
    symbol: str = ""
    legend: str = ""


_LOOKS: dict[OpCategory, Look] = {
    FOURIER: Look(Color.from_hex("#95c91d"), legend="Fourier transform")
}


def register_category(
    name: str, color: str | None = None, *, shape: str = "box", symbol: str = "", legend: str = ""
) -> OpCategory:
    """Add a category of operations, with a look for every style::

        tg.register_category("message passing", color="#0dcfff")
        tg.draw(model, x, overrides={"GraphConv": {"category": "message passing"}})

    Args:
        name: what ``overrides``, ``register_operation`` and style files call it.
        color: a hex colour. The fill is a light tint of it, the outline the colour itself,
            darkened where it would be hard to see. Without one it gets a colour that Tensorgami
            does not use (there are three).
        shape: ``"box"``, ``"pill"`` (round ends, like data) or ``"circle"``, like the merges: it
            shows ``symbol``, and the operation's name stands beside it.
        legend: its name in the legend; ``name`` with a capital letter unless given.

    Returns the category. Adding the same name again changes its look."""
    if shape not in SHAPES:
        raise ValueError(f"shape={shape!r}: one of {', '.join(SHAPES)}")
    if shape == "circle" and not 0 < len(symbol) <= 3:
        raise ValueError(f"a circle shows a symbol of 1 to 3 characters, e.g. '⊕'; got {symbol!r}")
    if symbol and shape != "circle":
        raise ValueError(f"only a circle shows a symbol: add shape='circle' for {symbol!r}")
    try:
        chosen = Color.from_hex(color) if color is not None else None
    except ValueError:
        raise ValueError(f"color={color!r}: give a hex colour, e.g. '#0dcfff'") from None
    category = add_category(name)
    chosen = chosen or _LOOKS.get(category, Look()).color or _spare(name)
    legend = legend or name[0].upper() + name[1:]
    _LOOKS[category] = Look(chosen, SHAPES[shape], symbol, legend)
    return category


def _spare(name: str) -> Color:
    taken = {look.color for look in _LOOKS.values()}
    for free in map(Color.from_hex, SPARE):
        if free not in taken:
            return free
    raise ValueError(f"{name!r} needs a color='#...': the {len(SPARE)} spare ones are taken")


def with_categories(theme: Theme) -> Theme:
    """``theme`` with a look for every category that was added. One that the style describes itself
    keeps that."""
    nodes = dict(theme.nodes)
    for category in registered_categories():
        if category not in nodes:
            nodes[category] = _look(theme, category, {s.texture for s in nodes.values()})
    return theme if len(nodes) == len(theme.nodes) else dataclasses.replace(theme, nodes=nodes)


def retinted(theme: Theme) -> Theme:
    """The added categories with fills as light and outlines as strong as the others have now."""
    nodes = dict(theme.nodes)
    for category in registered_categories():
        if category in nodes and category in _LOOKS:
            new = _look(theme, category)
            nodes[category] = dataclasses.replace(nodes[category], fill=new.fill, stroke=new.stroke)
    return dataclasses.replace(theme, nodes=nodes)


def lookalikes(theme: Theme, categories: Iterable[OpCategory]) -> list[tuple[str, str]]:
    """Pairs of ``categories`` that are hard to tell apart in this style, because of a colour that
    somebody chose."""
    pairs = itertools.combinations(dict.fromkeys(categories), 2)
    return [
        (a, b) if is_registered(a) else (b, a)
        for a, b in pairs
        if (is_registered(a) or is_registered(b))
        and any(DISTINCT.compare((a, theme.node_style(a)), (b, theme.node_style(b))))
    ]


def _lightness(color: Color) -> float:
    return color.to_lab()[0]


def _middle(colors: Iterable[Color]) -> Color:
    ordered = sorted(colors, key=_lightness)
    return ordered[len(ordered) // 2]


def _look(theme: Theme, category: OpCategory, taken: Iterable[Texture | None] = ()) -> NodeStyle:
    asked = _LOOKS.get(category, Look())
    known = [theme.nodes[c] for c in OPERATIONS]
    box = Counter(s.shape for s in known).most_common(1)[0][0]
    like = next(s for s in known if s.shape is box) if asked.color else theme.nodes[C.OTHER]
    fill, stroke = like.fill, like.stroke
    if asked.color:
        fill, stroke = _middle(s.fill for s in known), _middle(s.stroke for s in known)
        if any(s.stroke.chroma >= DISTINCT.chroma_threshold for s in known):  # else: no colours
            fill, stroke = _tint(asked.color, like, fill), _outline(theme, asked.color)
    textured = asked.shape is None and like.texture is not None
    return NodeStyle(
        name=asked.legend or str(category),
        shape=asked.shape or box,
        fill=fill,
        stroke=stroke,
        text=like.text,
        opacity=like.opacity,
        texture=next((t for t in Texture if t not in taken), None) if textured else None,
        symbol=asked.symbol,
    )


def _tint(color: Color, like: NodeStyle, usual: Color) -> Color:
    """As light as ``usual``, where the text is easy to read; or as dark, if the text is light."""
    if _lightness(like.text) > _lightness(usual):
        return color.mixed_until(BLACK, lambda fill: _lightness(fill) <= _lightness(usual))
    return color.mixed_until(WHITE, lambda fill: _lightness(fill) >= _lightness(usual))


def _outline(theme: Theme, color: Color) -> Color:
    """It stands out from the background at least as much as the faintest of the others."""
    background = theme.background
    usual = min(theme.nodes[c].stroke.contrast_ratio(background) for c in OPERATIONS)
    on_dark = background.relative_luminance < 0.18
    return color.mixed_until(
        WHITE if on_dark else BLACK,
        lambda c: c.contrast_ratio(background) >= max(OUTLINE, usual),
    )
