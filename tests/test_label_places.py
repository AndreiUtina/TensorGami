"""Where tensor shapes and the names of training arrows are written (no torch needed)."""

from __future__ import annotations

from itertools import combinations

from layout_checks import overlap

from tensorgami.layout.label_places import (
    Label,
    LabelStyle,
    Surroundings,
    place_labels,
)
from tensorgami.scene import Box, Point

ACROSS = LabelStyle(size=10, upright=False, lr=True)
LEVEL = (Point(100, 100), Point(200, 100))  # a wire of 100 px


def page(*boxes: Box, patch: float = 0.0) -> Surroundings:
    around = Surroundings(Box(0, 0, 400, 400), patch)
    around.add(*boxes)
    return around


def place(path, around, style=ACROSS, width=30.0, **options):
    """Where a single text goes: its centre, and the box it takes."""
    ((at, upright),) = place_labels([Label("3×32", path, width, "t", **options)], style, around)
    return at, style.box(at, width, upright)


def test_the_usual_place():
    assert place(LEVEL, page(), ACROSS)[0] == Point(150, 91)


def test_a_text_moves_aside_for_a_box():
    above = Box(140, 80, 20, 15)
    at, box = place(LEVEL, page(above))
    assert at != Point(150, 91) and not (box.right > above.x and box.x < above.right and at.y < 100)
    wide = Box(90, 80, 120, 15)  # above the whole wire: the text goes below it
    assert place(LEVEL, page(wide))[0] == Point(150, 109)


def test_a_text_keeps_off_the_wires_of_other_tensors():
    around = page()
    around.add_wire((Point(150, 50), Point(150, 150)), "other")
    at, box = place(LEVEL, around)
    assert box.right <= 150 or box.x >= 150
    around = page()
    around.add_wire((Point(150, 50), Point(150, 150)), "t")  # a branch of its own tensor
    around.add_wire((Point(120, 50), Point(120, 150)), "other")
    around.add_wire((Point(180, 50), Point(180, 150)), "other")
    assert place(LEVEL, around, width=50.0)[0].y in (91, 109)  # it may cross that if it must


def test_a_text_that_would_cover_something_everywhere_is_left_out():
    around = page(Box(90, 60, 120, 35), Box(90, 105, 120, 35))
    assert place_labels([Label("3×32", LEVEL, 30, "t")], ACROSS, around) == [None]


def test_texts_do_not_cover_each_other():
    places = place_labels([Label(str(k), LEVEL, 30, "t") for k in range(5)], ACROSS, page())
    boxes = [ACROSS.box(at, 30, upright) for at, upright in places]
    assert places[0] == (Point(150, 91), False)
    assert not any(overlap(a, b, pad=1) for a, b in combinations(boxes, 2))


# --------------------------------------------------------------------------- wires
