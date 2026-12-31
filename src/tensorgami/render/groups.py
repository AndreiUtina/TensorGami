"""Group frames: a titled, dashed frame with an optional repeat badge (e.g. ``×6``)."""

from __future__ import annotations

from tensorgami.render.canvas import Canvas, Paint
from tensorgami.render.text import TextMeasurer
from tensorgami.scene import Box, Group, Point, TextAnchor
from tensorgami.style.glyphs import TextRole
from tensorgami.style.theme import Theme


def caption_boxes(group: Group, theme: Theme, measurer: TextMeasurer) -> list[Box]:
    """Where a frame's title (first) and badge are written."""
    style, box, boxes = theme.group, group.box, []
    if group.title:
        font = theme.font(TextRole.GROUP_TITLE)
        inset = style.corner_radius or style.padding * 0.5  # square corners: off the edge
        width = measurer.width(group.title, font)
        top = box.y + style.padding * 0.5 - font.size * 0.1
        boxes.append(Box(box.x + inset, top, width, font.size * 1.2))
    if group.badge:  # a pill sitting on the top-right corner of the frame
        font = theme.font(TextRole.BADGE)
        width = measurer.width(group.badge, font) + 14
        cx = box.right - style.corner_radius - width / 2
        boxes.append(Box.centered(cx, box.y, width, font.size + 8))
    return boxes


class GroupPainter:
    def __init__(self, theme: Theme, measurer: TextMeasurer) -> None:
        self._theme, self._measurer = theme, measurer

    def paint(self, canvas: Canvas, group: Group) -> None:
        """The frame itself (painted first, behind everything)."""
        style = self._theme.group
        paint = Paint(style.fill, style.stroke, style.width, style.dash, style.fill_opacity)
        canvas.rect(group.box, paint, style.corner_radius)

    def paint_labels(self, canvas: Canvas, group: Group) -> None:
        """Title and badge, painted *after* the edges on a small background patch: a wire that
        enters the frame where its title sits passes visibly under the title."""
        style, boxes = self._theme.group, caption_boxes(group, self._theme, self._measurer)
        if group.title:
            box, font = boxes[0], self._theme.font(TextRole.GROUP_TITLE)
            behind = self._theme.background if style.fill_opacity < 1 else style.fill
            canvas.rect(box.inflate(self._theme.metrics.label_halo), Paint(behind), radius=2)
            canvas.text(Point(box.x, box.cy), group.title, font, TextAnchor.START)
        if group.badge:
            pill, font = boxes[-1], self._theme.font(TextRole.BADGE)
            canvas.rect(pill, Paint(style.badge_fill, style.stroke, style.width), pill.h / 2)
            canvas.text(pill.center, group.badge, font)
