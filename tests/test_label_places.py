"""Where tensor shapes and the names of training arrows are written (no torch needed)."""

from __future__ import annotations

from itertools import combinations

import pytest
from layout_checks import overlap

from tensorgami.layout.label_places import (
    Label,
    LabelStyle,
    Surroundings,
    alone,
    place_labels,
    stretches,
)
from tensorgami.scene import Box, Point

ACROSS = LabelStyle(size=10, upright=False, lr=True)
DOWN = LabelStyle(size=10, upright=False, lr=False)
LEVEL = (Point(100, 100), Point(200, 100))  # a wire of 100 px
UPRIGHT = (Point(100, 100), Point(100, 200))


def page(*boxes: Box, patch: float = 0.0) -> Surroundings:
    around = Surroundings(Box(0, 0, 400, 400), patch)
    around.add(*boxes)
    return around


def place(path, around, style=ACROSS, width=30.0, **options):
    """Where a single text goes: its centre, and the box it takes."""
    ((at, upright),) = place_labels([Label("3×32", path, width, "t", **options)], style, around)
    return at, style.box(at, width, upright)


@pytest.mark.parametrize(
    ("style", "path", "at"),
    [
        (ACROSS, LEVEL, Point(150, 91)),  # above the middle
        (DOWN, UPRIGHT, Point(121, 150)),  # right of it
        (ACROSS, UPRIGHT, Point(121, 150)),  # a wire straight down, in a figure that runs right
        (DOWN, LEVEL, Point(150, 91)),
        (ACROSS, (Point(0, 50), Point(20, 50), Point(20, 90), Point(120, 90)), Point(70, 81)),
        # ↑ over the first stretch that is long enough
        (LabelStyle(10, True, True), LEVEL, Point(150, 81)),  # upright, standing on the wire
    ],
)
def test_the_usual_place(style, path, at):
    assert place(path, page(), style)[0] == at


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


def test_the_patch_behind_a_text_does_not_hide_the_wire_of_another_tensor():
    """It would look like the shape of that wire. The text's own wire may be close."""
    for patch, at in ((0.0, Point(150, 91)), (2.5, Point(150, 109))):
        around = page(patch=patch)
        around.add_wire((Point(50, 83), Point(250, 83)), "other")  # 2 px above the usual place
        around.add_wire(LEVEL, "t")
        assert place(LEVEL, around)[0] == at


def test_the_patch_behind_a_text_hides_the_edge_of_a_box_only_if_it_has_to():
    above, below = Box(90, 60, 120, 24), Box(90, 116, 120, 24)  # 1 px from a text at the wire
    assert place(LEVEL, page(above))[0] == Point(150, 91)
    assert place(LEVEL, page(above, patch=2.5))[0] == Point(150, 109)
    assert place(LEVEL, page(above, below, patch=2.5))[0] == Point(150, 91)  # better than none


def test_a_text_stands_before_a_branch_of_its_own_wire():
    around = page()
    around.add_wire((Point(100, 100), Point(160, 100), Point(160, 40)), "t")
    assert place(LEVEL, around)[0] == Point(130, 91)  # over the middle of the way there


def test_a_text_keeps_off_the_border_of_a_frame():
    """A wire into a frame: the text stands before the border or behind it, not on it."""
    around = page()
    around.add_frame(Box(160, 50, 200, 100))
    at, box = place(LEVEL, around)
    assert box.right <= 160 and at == Point(130, 91)  # over the middle of what is outside
    near = page()
    near.add_frame(Box(50, 90, 300, 200))  # its upper border runs right above the wire
    assert place(LEVEL, near)[0] == Point(150, 109)
    tight = page()
    tight.add_frame(Box(125, 50, 50, 100))  # no part of the wire is long enough
    assert place(LEVEL, tight, width=80.0)[0] == Point(150, 91)


def test_a_text_stands_off_the_cards_behind_a_frame():
    """A wire comes out of a frame, crosses the card behind it and ends 16 px further on."""
    frame, card = Box(50, 40, 200, 80), Box(55, 120, 195, 5)
    around = page(card, patch=2.0)
    around.add_frame(frame)
    around.add_cards(frame, 5.0)
    box = place((Point(100, 110), Point(100, 141)), around, DOWN)[1]
    assert card.bottom + 2 <= box.y and box.bottom + 2 <= 141  # nor does its patch hide it


def test_a_wire_hardly_longer_than_the_text_has_two_sides_as_well():
    around = page(Box(90, 60, 120, 35))  # above the wire
    assert place(LEVEL, around, width=98.0)[0] == Point(150, 109)
    longer = Label("3×32", LEVEL, 102.0, "t")
    assert place_labels([longer], ACROSS, around) == [None]


def test_a_text_that_would_cover_something_everywhere_is_left_out():
    around = page(Box(90, 60, 120, 35), Box(90, 105, 120, 35))
    assert place_labels([Label("3×32", LEVEL, 30, "t")], ACROSS, around) == [None]


def test_texts_do_not_cover_each_other():
    places = place_labels([Label(str(k), LEVEL, 30, "t") for k in range(5)], ACROSS, page())
    boxes = [ACROSS.box(at, 30, upright) for at, upright in places]
    assert places[0] == (Point(150, 91), False)
    assert not any(overlap(a, b, pad=1) for a, b in combinations(boxes, 2))


def test_a_text_that_can_have_its_usual_place_gets_it_first():
    """Also if another, asked before it, has to look for one and would like this one."""
    around = page(Box(140, 80, 20, 15))  # on the usual place of the first
    beside = (Point(69, 100), Point(169, 100))
    labels = [Label("a", LEVEL, 30, "t"), Label("b", beside, 30, "u")]
    assert place(LEVEL, page(Box(140, 80, 20, 15)))[0] == Point(119, 91)
    (first, _), (second, _) = place_labels(labels, ACROSS, around)
    assert (first, second) == (Point(181, 91), Point(119, 91))


def test_a_text_can_have_a_usual_place_of_its_own():
    """The names of training arrows stand beside the arrow head."""
    asked = Point(300, 300)
    assert place(LEVEL, page(), at=asked)[0] == asked
    assert place(LEVEL, page(Box(290, 290, 20, 20)), at=asked)[0] == Point(150, 91)


def test_no_text_leaves_the_page():
    at, _ = place((Point(100, 5), Point(200, 5)), page())
    assert at == Point(150, 14)  # below the wire: above it there is no room


# --------------------------------------------------------------------------- wires


def test_the_straight_parts_of_a_wire():
    path = [Point(0, 10), Point(50, 10), Point(50, 40), Point(20, 40)]
    assert list(stretches(path)) == [(True, 10, 0, 50), (False, 50, 10, 40), (True, 40, 20, 50)]


def test_a_line_is_alone_unless_another_runs_beside_it():
    others = [(True, 104.0, 150.0, 300.0), (False, 150.0, 0.0, 400.0)]
    assert not alone(*LEVEL, others, 6)
    assert alone(*LEVEL, others, 4)  # crossing one is fine
    assert alone(Point(0, 100), Point(140, 100), others, 6)
