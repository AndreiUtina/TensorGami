"""Tracks in the gaps between the columns: a line of its own for every tensor (no torch needed)."""

from __future__ import annotations

import random
from itertools import combinations, pairwise

import pytest

from tensorgami.layout.tracks import ABOVE, BELOW, TRACK, Courses, Step, Tracks, Turn, assign


def lines(path: list[tuple[float, float]]) -> set[tuple]:
    """The straight parts of a path of (along, height): (level?, line, from, to)."""
    return {
        (False, x0, *sorted((y0, y1))) if x0 == x1 else (True, y0, *sorted((x0, x1)))
        for (x0, y0), (x1, y1) in pairwise(path)
    }


def wires(tracks: Tracks, turns: dict[str, Turn]) -> dict[str, set[tuple]]:
    """Each tensor's lines, from the column before the gap to the column after it."""
    return {
        key: {
            line
            for start in turn.before
            for end in turn.after
            for line in lines([(-1, start), *tracks.turn(key, start, end), (tracks.count, end)])
        }
        for key, turn in turns.items()
    }


def on_one_line(p: set[tuple], q: set[tuple]) -> list[tuple]:
    """Where two wires run on top of each other."""
    return [a for a in p for b in q if a[:2] == b[:2] and a[2] < b[3] and b[2] < a[3]]


# --------------------------------------------------------------------------- one gap


def test_a_tensor_with_several_targets_turns_once():
    tracks = assign({"a": Turn((0,), (0, 40, 80))})
    assert (tracks.count, tracks.width) == (1, 0)
    assert tracks.turn("a", 0, 80) == [(0, 0), (0, 80)]
    assert tracks.turn("a", 0, 0) == []  # this branch goes straight on


def test_a_straight_wire_needs_no_track():
    assert assign({"a": Turn((10,), (10,)), "b": Turn((50,), (50,))}) == Tracks()


def test_tensors_that_end_at_one_box_join_on_the_way():
    tracks = assign({"a": Turn((0,), (50,)), "b": Turn((100,), (50,)), "c": Turn((30,), (50,))})
    assert tracks.count == 1 and set(tracks.of) == {"a", "b", "c"}


@pytest.mark.parametrize(
    "other",
    [
        Turn((100,), (50, 80)),  # to a second box
        Turn((60, 100), (50,)),  # back to a box in its own column
        Turn((100,), (50,), reach=(200,)),  # and into the next row
    ],
)
def test_a_tensor_that_goes_elsewhere_too_joins_nobody(other):
    """On a shared line nobody could tell which of the two takes the other way."""
    tracks = assign({"a": Turn((0,), (50,)), "b": other})
    assert tracks.of["a"] != tracks.of["b"]


@pytest.mark.parametrize(
    ("second", "count"),
    [
        (Turn((30,), (90,)), 2),  # beside each other
        (Turn((60,), (90,)), 1),  # one below the other
        (Turn((43,), (90,)), 2),  # so close below that the two would look like one line
    ],
)
def test_tensors_share_a_track_only_one_below_the_other(second, count):
    assert assign({"a": Turn((0,), (40,)), "b": second}).count == count


def test_the_order_keeps_level_parts_apart():
    """The second goes out at the height where the first comes in: turning first, it would
    run on the first one's line."""
    for turns in (
        {"a": Turn((0,), (50,)), "b": Turn((100,), (0,))},
        {"b": Turn((100,), (0,)), "a": Turn((0,), (50,))},
    ):
        tracks = assign(turns)
        assert tracks.of["a"] < tracks.of["b"]


def test_the_order_crosses_as_few_wires_as_possible():
    tracks = assign({"a": Turn((0,), (100,)), "b": Turn((20,), (120,))})
    assert tracks.of["b"] < tracks.of["a"]  # the other way round, they would cross twice


def test_two_wires_that_change_places_do_so_on_three_tracks():
    turns = {"a": Turn((0,), (50,)), "b": Turn((50,), (0,))}
    tracks = assign(turns)
    assert len(tracks.crossover) == 1 and tracks.count == 3
    both = wires(tracks, turns)
    assert not on_one_line(both["a"], both["b"])


@pytest.mark.parametrize("seed", range(5))
def test_two_tensors_never_run_on_one_line(seed):
    rng = random.Random(seed)
    for _ in range(100):
        count = rng.randint(2, 9)
        starts = rng.sample(range(0, 400, 10), 2 * count)
        ends = rng.sample(range(0, 400, 10), 2 * count)
        turns = {
            k: Turn(
                tuple(starts.pop() for _ in range(rng.choice((1, 1, 1, 2)))),
                tuple(ends.pop() for _ in range(rng.choice((1, 1, 2)))),
            )
            for k in range(count)
        }
        found = wires(assign(turns), turns)
        for a, b in combinations(found, 2):
            assert not on_one_line(found[a], found[b]), (turns[a], turns[b])


def test_tracks_move_with_the_boxes_they_join():
    tracks = assign({"a": Turn((0,), (50,)), "b": Turn((50,), (0,))})
    moved = tracks.moved(100)
    same = [(track, height + 100) for track, height in tracks.turn("a", 0, 50)]
    assert moved.turn("a", 100, 150) == same
    assert tracks.crossed(10, 20) and not moved.crossed(10, 20) and moved.crossed(110, 120)


# --------------------------------------------------------------------------- through several


def test_the_way_into_the_next_row_turns_in_three_channels():
    """Out of the gap behind the last column, along between the rows, and in from the gap
    before the first column: every tensor has a line of its own in each of them."""
    courses = Courses(lambda index: "ab"[index])
    after, between, before = ("gap", 5), ("row", 0), ("start", 1)
    heights = {0: (10.0, 210.0), 1: (40.0, 240.0)}
    courses.steps = {
        index: [Step(after, start, BELOW), Step(between), Step(before, ABOVE, end)]
        for index, (start, end) in heights.items()
    }
    bounds = {after: (0.0, 60.0), before: (190.0, 260.0)}
    courses.turn_in_gaps(bounds.get)
    assert courses.tracks(*after).count == courses.tracks(*before).count == 2
    courses.first = {after: 500.0, before: 20.0, between: 100.0}
    courses.turn_in_rows()
    assert courses.tracks(*between).count == 2

    paths = {}
    for index, (start, end) in heights.items():
        corners = courses.corners(index)
        (out, y0), (_, lane), (back, _), (_, y1) = corners
        assert (y0, y1) == (start, end)
        assert out in (500, 500 + TRACK) and lane in (100, 100 + TRACK) and back in (20, 20 + TRACK)
        paths[index] = lines([(0 if index else 1, start), *corners, (600, end)])
    assert not on_one_line(paths[0] - paths[1], paths[1])


def test_a_channel_nobody_turns_in_has_no_tracks():
    assert Courses(str).tracks("gap", 0) == Tracks()
