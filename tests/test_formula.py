"""Formulas: how they are read from an operation, put together and written (no torch needed)."""

from __future__ import annotations

import pytest

from tensorgami.ir import Node
from tensorgami.ir.formula import (
    CONSTANT,
    INPUT,
    LONGEST,
    OPERANDS,
    PART,
    WEIGHT,
    after,
    common,
    formula_of,
    length,
    renumbered,
    shared,
    short_name,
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
        (("sub", 1, x), "1 − x"),
        # numbers come first in a product, then weights, then tensors
        (("mul", ("mul", x, scale), 0.5), "0.5·scale·x"),
        (("mul", x, ("exp", scale)), "exp(scale)·x"),
        (("mul", ("mul", x, 2), ("mul", 3, x)), "6·x²"),
        (("mul", y, x), "x·y"),
        # a fraction has one bar
        (("div", ("div", x, y), z), "x / (y·z)"),
        (("div", x, ("div", y, z)), "x·z / y"),
        (("div", 1, ("add", x, 1)), "1 / (x + 1)"),
        # a sum of tensors is in their order, any other one as in the code
        (("add", ("mul", y, 0.1), x), "x + 0.1·y"),
        (("add", 1, ("sub", x, ("pow", y, 2))), "1 + x − y²"),
        (("sub", x, ("sub", y, z)), "x − y + z"),
        # one sign for each term, and a plus comes first
        (("sub", x, ("mul", y, -2)), "x + 2·y"),
        (("add", ("neg", x), y), "y − x"),
        (("sub", ("neg", x), y), "−x − y"),
        (("mul", ("neg", x), ("neg", y)), "x·y"),
        (("mul", ("sub", x, y), z), "(x − y)·z"),
        # powers and roots
        (("pow", x, 0.5), "√x"),
        (("pow", x, -0.5), "1 / √x"),
        (("pow", x, -1), "1 / x"),
        (("pow", ("add", x, 1), 12), "(x + 1)¹²"),
        (("pow", 2, ("neg", x)), "2^{−x}"),
        (("pow", ("neg", x), y), "(−x)^{y}"),
        (("pow", 2, second_half), "2^x_{2}"),  # an exponent has no index in braces of its own
        # numbers
        (("mul", x, 2**-0.5), "0.7071·x"),
        (("add", x, 2.0), "x + 2"),
        (("mul", x, 1e20), "1e20·x"),
        (("max", x, float("-inf")), "max(x, −∞)"),
        # the parts of a tensor, side by side
        (("cat", ("neg", second_half), first_half), "−x_{2} ‖ x_{1}"),
        (("cat", ("sin", x), ("add", x, 1)), "sin(x) ‖ x + 1"),
        # comparisons
        (("mul", x, ("gt", x, 0)), "x·(x > 0)"),
        (("and", ("ge", x, 0), ("not", ("eq", x, 1))), "(x ≥ 0) and ¬(x = 1)"),
        (("mod", x, 2), "x mod 2"),
        # functions
        (("max", 0.1, x), "max(x, 0.1)"),
        (("clamp", x, -1, 1), "clamp(x, −1, 1)"),
        (("norm", x), "norm(x)"),
        (("norm", x, 1), "norm_{1}(x)"),
        (("abs", ("sub", x, 1)), "|x − 1|"),
        # what a figure cannot name
        (("mul", x, c), "c·x"),
        (("mul", x, (CONSTANT, "arange")), "arange·x"),
    ],
)
def test_a_formula_reads_as_in_a_paper(formula, text):
    assert written(formula) == text


@pytest.mark.parametrize(
    ("formula", "text"),
    [
        (("mul", x, 0.5), "× 0.5"),
        (("mul", scale, x), "× scale"),
        (("mul", x, -1.5), "× −1.5"),
        (("mul", x, ("add", scale, 1)), "× (scale + 1)"),
        (("div", x, 2), "÷ 2"),
        (("div", x, ("mul", scale, 2)), "÷ (2·scale)"),
        (("div", ("mul", x, 2), scale), "× 2 / scale"),
        (("add", bias, x), "+ bias"),
        (("sub", x, ("mul", bias, 2)), "− 2·bias"),
        (("mean", x), "mean"),
        # these are no such step: the tensor is not where the step would put it
        (("sub", 1, x), "1 − x"),
        (("div", 1, x), "1 / x"),
        (("neg", x), "−x"),
        (("mul", x, ("mean", x)), "x·mean(x)"),
        (("add", x, x), "x + x"),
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
        (operation("rdiv", args=(2,)), "2 / x"),
        (operation("rpow", args=(2,)), "2^{x}"),
        (operation("add", 2, alpha=0.1), "x + 0.1·y"),
        (operation("sub_", args=(3,), alpha=2), "x − 6"),
        (operation("div", args=(2,), rounding_mode="floor"), "floor(x / 2)"),
        (operation("floor_divide", args=(2,)), "floor(x / 2)"),
        (operation("rsqrt"), "1 / √x"),
        (operation("clamp", min=0), "max(x, 0)"),
        (operation("clamp", args=(None, 1)), "min(x, 1)"),
        (operation("clamp_max", args=(1,)), "min(x, 1)"),
        (operation("clamp", args=(-1,), max=1), "clamp(x, −1, 1)"),
        (operation("norm", p=1, dim=-1), "norm_{1}(x)"),
        (operation("norm", p="fro"), "norm(x)"),
        (operation("mul", weights=("blocks.0.scale",)), "scale·x"),
        (operation("sub", **{OPERANDS: (c, None)}), "c − x"),
        (operation("lerp", 2, args=(0.5,)), "x + 0.5·(y − x)"),
        (operation("lerp", 3), "x + (y − x)·z"),
        (operation("addcmul", 3), "x + y·z"),
        (operation("addcdiv", 3, value=0.1), "x + 0.1·y / z"),
        (operation("addcmul", **{OPERANDS: (("weight", "b"), ("weight", "a"), None)}), "b + a·x"),
        (operation("exp2"), "2^{x}"),
        # where the trace does not say enough there is none
        (operation("clamp"), None),  # between two tensors
        (operation("mul", 2, args=(3,)), None),
        (operation("mul", args=(3,), out="?"), None),
        (operation("sub", **{OPERANDS: ()}), None),
        (operation("lerp", 3, args=(0.5,)), None),
        (operation("addcmul", 2, weights=("scale",)), None),  # which of the three is it?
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


@pytest.mark.parametrize(
    ("weight", "name"),
    [
        ("scale", "scale"),
        ("layers.0.scale", "scale"),
        ("scales.2", "scales[2]"),
        ("codes.weight", "codes.weight"),  # a table, not some layer's own
        ("layers.0.weight", "weight"),
    ],
)
def test_what_a_weight_is_called(weight, name):
    assert short_name(weight) == name


def test_the_length_counts_what_shows():
    """Braces and carets of the markup do not."""
    assert length(("cat", ("neg", second_half), first_half)) == len("−x2 ‖ x1")
    assert length(("pow", 2, x)) == len("2x")
    assert length(("div", x, ("sqrt", ("add", ("mean", ("pow", x, 2)), 1e-6)))) <= LONGEST
