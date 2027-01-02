"""Tracks in the gaps between the columns: a line of its own for every tensor (no torch needed)."""

from __future__ import annotations

import random
from itertools import combinations, pairwise

import pytest

from tensorgami.layout.tracks import Tracks, Turn, assign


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


def test_tensors_that_end_at_one_box_join_on_the_way():
    tracks = assign({"a": Turn((0,), (50,)), "b": Turn((100,), (50,)), "c": Turn((30,), (50,))})
    assert tracks.count == 1 and set(tracks.of) == {"a", "b", "c"}


@pytest.mark.parametrize(
    ("second", "count"),
    [
        (Turn((60,), (90,)), 1),  # one below the other
        (Turn((43,), (90,)), 2),  # so close below that the two would look like one line
    ],
)
def test_tensors_share_a_track_only_one_below_the_other(second, count):
    assert assign({"a": Turn((0,), (40,)), "b": second}).count == count


def test_the_order_crosses_as_few_wires_as_possible():
    tracks = assign({"a": Turn((0,), (100,)), "b": Turn((20,), (120,))})
    assert tracks.of["b"] < tracks.of["a"]  # the other way round, they would cross twice


def test_two_wires_that_change_places_do_so_on_three_tracks():
    turns = {"a": Turn((0,), (50,)), "b": Turn((50,), (0,))}
    tracks = assign(turns)
    assert len(tracks.crossover) == 1 and tracks.count == 3
    both = wires(tracks, turns)
    assert not on_one_line(both["a"], both["b"])


def test_two_tensors_never_run_on_one_line():
    rng = random.Random(0)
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


# --------------------------------------------------------------------------- through several
