"""Formulas: how they are read from an operation, put together and written (no torch needed)."""

from __future__ import annotations

import pytest

from tensorgami.ir import Node
from tensorgami.ir.formula import (
    CONSTANT,
    INPUT,
    PART,
    WEIGHT,
    after,
    common,
    formula_of,
    renumbered,
    shared,
    step,
    written,
)
from tensorgami.vocabulary import OpCategory as C

x, y, z = ((INPUT, k) for k in range(3))
first_half, second_half = (PART, 0, 0), (PART, 0, 1)
bias, scale = (WEIGHT, "layers.0.bias"), (WEIGHT, "layers.0.scale")
c = CONSTANT, ""


@pytest.mark.parametrize(
    ("formula", "text"),
    [
        (("div", x, ("sqrt", ("add", ("mean", ("pow", x, 2)), 1e-6))), "x / √(mean(x²) + 1e-6)"),
        (("div", x, ("div", y, z)), "x·z / y"),
        (("add", 1, ("sub", x, ("pow", y, 2))), "1 + x − y²"),
        # powers and roots
        (("pow", x, 0.5), "√x"),
        (("cat", ("sin", x), ("add", x, 1)), "sin(x) ‖ x + 1"),
    ],
)
def test_a_formula_reads_as_in_a_paper(formula, text):
    assert written(formula) == text


@pytest.mark.parametrize(
    ("formula", "text"),
    [
        (("div", x, ("mul", scale, 2)), "÷ (2·scale)"),
        (("mul", x, ("mean", x)), "x·mean(x)"),
    ],
)
def test_a_step_says_what_it_does_to_the_tensor(formula, text):
    assert step(formula) == text


def operation(op: str, inputs: int = 1, **params) -> str | None:
    node = Node("n", op, C.OTHER if inputs == 1 else C.MERGE, params=params)
    formula = formula_of(node, (x, y, z)[:inputs])
    return None if formula is None else written(formula)


@pytest.mark.parametrize(
    ("found", "text"),
    [
        (operation("rsub", args=(1,)), "1 − x"),  # as the trace has ``1 − x``
        (operation("norm", p=1, dim=-1), "norm_{1}(x)"),
        (operation("mul", 2, args=(3,)), None),
    ],
)
def test_what_an_operation_computes(found, text):
    assert found == text


def test_steps_and_tensors_in_a_new_order():
    assert after(("mul", x, 0.5), ("add", x, y)) == ("mul", ("add", x, y), 0.5)
    turned = renumbered(("sub", x, ("mul", y, 2)), [1, 0])  # the second one is the older now
    assert turned == ("sub", y, ("mul", x, 2)) and written(turned) == "y − 2·x"


def test_a_formula_for_all_copies_says_only_what_holds_for_all():
    """A number or a name that differs becomes a constant, or what the names have in common."""
    assert common([("mul", x, 0.1), ("mul", x, 0.2)]) == ("mul", x, c)
    names = [("add", x, (WEIGHT, f"layers.{i}.bias")) for i in range(3)]
    assert common(names) == ("add", x, (WEIGHT, "layers.bias"))
    assert common([("add", x, (WEIGHT, name)) for name in ("a.gain", "b.gain")])[2][1] == "gain"
    assert common([("add", x, bias), ("add", x, scale)]) == ("add", x, c)
    assert common([("mul", x, 2), ("add", x, 2)]) is None
    assert common([("mul", x, 2), ("mul", 2, x)]) is None

    def copy(i: int, **params) -> Node:
        return Node(f"n{i}", "mul", C.OTHER, params={"weights": (f"layers.{i}.scale",), **params})

    assert shared([copy(0), copy(1)]) == {"weights": ("layers.scale",)}
    folded = [copy(i, folded=("ReLU", ("mul", x, i / 10))) for i in range(2)]
    assert shared(folded)["folded"] == ("ReLU", ("mul", x, c))
