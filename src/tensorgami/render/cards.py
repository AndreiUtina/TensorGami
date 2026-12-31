"""Cards behind a card: copies that work side by side, such as the experts of a mixture, are drawn
as one, with the edges of others peeking out behind it."""

from __future__ import annotations

import math
from collections.abc import Iterator

from tensorgami.render.canvas import Canvas, Paint
from tensorgami.render.painters import node_style, outline
from tensorgami.render.text import TextMeasurer
from tensorgami.scene import Box, Node, Point, Side
from tensorgami.style.glyphs import Shape, TextRole
from tensorgami.style.theme import Theme

STEP = 5.0  # how far a card peeks out from under the one before it, to the right and below


def cards_behind(copies: int) -> int:
    """One for two copies, two for any more."""
    return min(copies - 1, 2)


def reach(copies: int) -> float:
    """How far the cards behind the first reach beyond it."""
    return STEP * cards_behind(copies)


def off_cards(at: Point, side: Side, copies: int) -> Point:
    """Where a wire meets a pile of cards that it would meet ``at`` this point if it were a
    single one: to the right and below, at the edge of the last."""
    out = reach(copies)
    return at.offset(out * (side is Side.RIGHT), out * (side is Side.BOTTOM))


def beside_card(box: Box, copies: int) -> list[Box]:
    """The room that the cards behind ``box`` take, to its right and below it."""
    if (size := reach(copies)) <= 0:
        return []
    right = Box(box.right, box.y + STEP, size, box.h + size - STEP)
    return [right, Box(box.x + STEP, box.bottom, box.w - STEP, size)]


def paint_cards(canvas: Canvas, box: Box, copies: int, paint: Paint, radius: float) -> None:
    """The cards behind ``box``, each only where it shows: a translucent card on top must not
    let the others shine through."""
    for k in range(cards_behind(copies), 0, -1):
        card = Box(box.x + k * STEP, box.y + k * STEP, box.w, box.h)
        above = Box(card.x - STEP, card.y - STEP, box.w, box.h)
        edge = list(_edge(card, radius, STEP))
        if paint.fill is not None:
            inner = list(_edge(above, radius, -STEP))[::-1]
            canvas.polygon([*edge, *inner], Paint(paint.fill, opacity=paint.opacity))
        canvas.polyline(edge, Paint(None, paint.stroke, paint.width, paint.dash))


# --------------------------------------------------------------------------- badges and piles


def badge_box(badge: str, at: Point, theme: Theme, measurer: TextMeasurer) -> Box:
    """The pill of a repeat badge (``×8``), its middle ``at`` a point of a frame or box."""
    font = theme.font(TextRole.BADGE)
    return Box.centered(at.x, at.y, measurer.width(badge, font) + 14, font.size + 8)


def paint_badge(canvas: Canvas, badge: str, pill: Box, theme: Theme) -> None:
    style = theme.group
    canvas.rect(pill, Paint(style.badge_fill, style.stroke, style.width), pill.h / 2)
    canvas.text(pill.center, badge, theme.font(TextRole.BADGE))


def pile_badge(node: Node, theme: Theme, measurer: TextMeasurer) -> Box:
    """Where a box that stands for copies says how many: right on its corner, off its text."""
    corner = Point(node.box.right, node.box.y)
    return badge_box(f"×{node.copies}", corner, theme, measurer)


def paint_pile(canvas: Canvas, node: Node, theme: Theme) -> None:
    """The cards behind a box that stands for copies side by side."""
    style = node_style(node, theme)
    radius = theme.metrics.corner_radius if style.shape is Shape.RECT else 0.0
    paint_cards(canvas, node.box, node.copies, outline(style, theme), radius)


def paint_pile_badge(canvas: Canvas, node: Node, theme: Theme, measurer: TextMeasurer) -> None:
    paint_badge(canvas, f"×{node.copies}", pile_badge(node, theme, measurer), theme)


# --------------------------------------------------------------------------- geometry


def _edge(card: Box, radius: float, step: float) -> Iterator[Point]:
    """The bottom and the right side of a card, with the corners between them, from where its
    outline crosses that of the card ``step`` up and left of it (if negative: down and right)."""
    left, bottom = card.x + radius, card.bottom - radius
    right, top = card.right - radius, card.y + radius
    if radius > abs(step):  # they cross in the round corners
        lean = math.copysign(math.degrees(math.asin(abs(step) / math.sqrt(2) / radius)), step)
        # angles from the right, clockwise: 90 is down
        yield from _arc(left, bottom, radius, 135 + lean, 90)
        yield from _arc(right, bottom, radius, 90, 0)
        yield from _arc(right, top, radius, 0, -45 - lean)
    elif step > 0:  # on the left and at the top
        yield Point(card.x, card.bottom - step)
        yield from _arc(left, bottom, radius, 180, 90)
        yield from _arc(right, bottom, radius, 90, 0)
        yield from _arc(right, top, radius, 0, -90)
        yield Point(card.right - step, card.y)
    else:  # at the bottom and on the right
        yield Point(card.x - step, card.bottom)
        yield from _arc(right, bottom, radius, 90, 0)
        yield Point(card.right, card.y - step)


def _arc(x: float, y: float, radius: float, start: float, end: float) -> Iterator[Point]:
    if radius <= 0:
        yield Point(x, y)
        return
    steps = max(round(abs(end - start) / 12), 1)
    for k in range(steps + 1):
        angle = math.radians(start + (end - start) * k / steps)
        yield Point(x + radius * math.cos(angle), y + radius * math.sin(angle))
