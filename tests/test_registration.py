"""Operations and categories of the user's own (ADR-0009): one call adds them, and every style knows
what they look like."""

from __future__ import annotations

import dataclasses
import itertools
import warnings
from importlib import resources

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from figure_texts import boxes, own, weight, words  # noqa: E402
from models.handwritten import Net  # noqa: E402
from torch import nn  # noqa: E402

import tensorgami as tg  # noqa: E402
from tensorgami.importers import ImporterError, UnclassifiedOpWarning  # noqa: E402
from tensorgami.importers.torch import trace  # noqa: E402
from tensorgami.ir import GraphBuilder, from_json, to_json  # noqa: E402
from tensorgami.style import (  # noqa: E402
    Color,
    Shape,
    TextRole,
    ThemeError,
    ThemeValidator,
    available_palettes,
    available_styles,
    load_style,
    load_theme,
)
from tensorgami.style.categories import OPERATIONS, SPARE, lookalikes  # noqa: E402
from tensorgami.style.validation import DistinctCategoriesRule  # noqa: E402
from tensorgami.transforms import simplify  # noqa: E402
from tensorgami.vocabulary import (  # noqa: E402
    FOURIER,
    OpCategory,
    known_categories,
    registered_categories,
)

DEFAULT_TOML = (resources.files("tensorgami.style") / "themes/default.toml").read_text("utf-8")
LOOKS = [
    (style, variant, palette)
    for style in available_styles()
    for variant in (None, "dark", "greyscale", ("dark", "greyscale"))
    for palette in (None, *available_palettes())
]


# --------------------------------------------------------------------------- categories


def test_a_category_is_added_with_one_call():
    category = tg.register_category("message passing")
    assert category is OpCategory("message passing") is OpCategory(category)
    assert (category, str(category), category.value) == ("message passing",) * 3
    assert category in registered_categories() and category in known_categories()
    assert category not in list(OpCategory)  # it is no constant of Tensorgami's
    assert tg.register_category("message passing", color="#0dcfff") is category


def test_what_a_test_registers_is_gone_after_it():
    assert registered_categories() == (FOURIER,)
    with pytest.raises(ValueError, match="unknown category 'message passing'"):
        OpCategory("message passing")


def test_a_category_that_is_known_can_be_given_a_new_look():
    tg.register_category("fourier", color="#0be60b", legend="FFT")
    style = load_style().node_style(FOURIER)
    assert style.name == "FFT" and style.stroke.g > 2 * max(style.stroke.r, style.stroke.b)


def test_a_category_that_is_added_again_keeps_its_colour():
    category = tg.register_category("message passing", color="#8a5a00")
    brown = load_style().node_style(category)
    tg.register_category("message passing", legend="Messages")
    again = load_style().node_style(category)
    assert again == dataclasses.replace(brown, name="Messages")


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"name": "conv"}, "'conv'.*Tensorgami"),
        ({"name": ""}, "name"),
        ({"name": "a b", "color": "blue"}, r"color='blue': give a hex colour"),
        ({"name": "a", "shape": "star"}, r"shape='star': one of box, pill, circle"),
        ({"name": "a", "shape": "circle"}, "a circle shows a symbol"),
        ({"name": "a", "shape": "circle", "symbol": "four"}, "1 to 3 characters"),
        ({"name": "a", "symbol": "⊕"}, "add shape='circle'"),
    ],
)
def test_a_category_that_makes_no_sense_is_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        tg.register_category(**arguments)
    assert registered_categories() == (FOURIER,)


def test_there_are_three_spare_colours():
    """After that, somebody has to choose."""
    added = [tg.register_category(f"own {k}") for k in range(len(SPARE))]
    strokes = [load_style().node_style(c).stroke for c in added]
    assert len({*strokes}) == len(SPARE)
    with pytest.raises(ValueError, match=r"'another' needs a color='#...'"):
        tg.register_category("another")
    tg.register_category("another", color="#8a5a00")


@pytest.mark.parametrize("look", LOOKS, ids=str)
def test_every_style_knows_what_an_added_category_looks_like(look):
    """Its text can be read, its outline seen, and a spare colour is like no other."""
    added = [tg.register_category(f"own {k}") for k in range(len(SPARE))]
    added.append(tg.register_category("sum up", shape="circle", symbol="⊕", color="#8a5a00"))
    style, variant, palette = look
    theme = load_style(style, variant, palette)
    assert ThemeValidator().validate(theme) == []
    assert {*theme.nodes} == {*known_categories()}
    detail = theme.font(TextRole.DETAIL).color
    for category in (*added, FOURIER):
        card = theme.node_style(category)
        seen = card.fill.mix(theme.background, 1 - card.opacity)
        assert card.stroke.contrast_ratio(theme.background) >= 3
        for text, fill in itertools.product((card.text, detail), (card.fill, seen)):
            assert text.contrast_ratio(fill) >= 4.5
    assert theme.node_style(added[-1]).shape is Shape.CIRCLE
    if palette == "mono" or "greyscale" in str(variant):  # no colours, and so none for these
        greys = (c for card in map(theme.node_style, added) for c in (card.fill, card.stroke))
        assert max(c.chroma for c in greys) < DistinctCategoriesRule.chroma_threshold
    if palette is None and variant in (None, "dark"):
        rule = DistinctCategoriesRule()
        cards = [(c, theme.node_style(c)) for c in (*OPERATIONS, FOURIER, *added[:3])]
        for one, other in itertools.combinations(cards, 2):
            assert not [*rule.compare(one, other)]


def test_a_style_may_have_dark_boxes_with_light_text():
    """Then the tint is a dark one."""
    dark, light = Color.from_hex("#1f2937"), Color.from_hex("#f9fafb")
    plain = load_style("default", "dark")
    nodes = {
        c: dataclasses.replace(s, fill=dark, text=light, opacity=1.0)
        for c, s in plain.nodes.items()
    }
    category = tg.register_category("message passing")
    card = load_style(dataclasses.replace(plain, nodes=nodes)).node_style(category)
    assert card.text == light and light.contrast_ratio(card.fill) >= 4.5
    assert card.fill.chroma > dark.chroma


def test_a_style_that_tells_operations_apart_by_texture_gives_one_to_each():
    added = [tg.register_category(f"own {k}") for k in range(len(SPARE))]
    cards = [load_style("etching").node_style(c) for c in (*OPERATIONS, FOURIER, *added)]
    textures = [card.texture for card in cards if card.shape is not Shape.PILL]
    assert None not in textures and len({*textures}) == len(textures)


def test_a_style_file_may_describe_an_added_category(tmp_path):
    own_look = (
        '\n[categories."message passing"]\nname = "Messages"\nshape = "pill"\n'
        'fill = "#ffffff"\nstroke = "#123456"\n'
    )
    path = tmp_path / "mine.toml"
    path.write_text(
        DEFAULT_TOML.replace("[categories.conv]", own_look + "\n[categories.conv]"), "utf-8"
    )
    with pytest.raises(ThemeError, match=r"unknown category 'message passing'.*register_category"):
        load_theme(path)
    category = tg.register_category("message passing", color="#0dcfff")
    style = load_style(path).node_style(category)
    assert (style.name, style.shape, style.stroke) == ("Messages", Shape.PILL, Color(18, 52, 86))


@pytest.mark.parametrize("variant", [None, "dark"])
def test_a_theme_from_before_says_what_to_do(variant):
    before = load_style("default", variant)
    category = tg.register_category("message passing")
    with pytest.raises(ThemeError, match="'message passing', which was added after"):
        before.node_style(category)
    after = load_style(before)
    assert after.node_style(category).name == "Message passing"
    assert ThemeValidator().validate(after) == []


def test_the_legend_lists_an_added_category_where_it_is_drawn():
    tg.register_category("message passing", color="#0dcfff", legend="Messages")
    tg.register_category("never drawn", color="#0be60b")
    net = Net(lambda net, x: net.b(net.a(x)), a=nn.Linear(8, 8), b=nn.Linear(8, 8))
    fig = tg.draw(net, words(), overrides={"b": {"category": "message passing"}})
    svg = fig.to_svg()
    assert "Messages" in svg and "Never drawn" not in svg
    assert [n.category for n in fig.graph.nodes if n.op == "Linear"] == [
        OpCategory.LINEAR,
        "message passing",
    ]


def test_a_colour_like_another_one_in_the_figure_warns():
    """Not before: it may never stand beside that one."""
    theme = load_style()
    blue = theme.node_style(OpCategory.CONV).stroke.hex
    category = tg.register_category("message passing", color=blue)
    theme = load_style()
    assert lookalikes(theme, [category, OpCategory.CONV]) == [("message passing", "conv")]
    conv = nn.Sequential(nn.Conv2d(3, 8, 3), nn.Conv2d(8, 8, 3))
    marked = {"1": {"category": "message passing"}}
    with pytest.warns(UserWarning, match="'Message passing' looks much like 'Convolution'") as seen:
        tg.draw(conv, torch.randn(1, 3, 8, 8), overrides=marked)
    assert seen[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tg.draw(nn.Sequential(nn.GELU(), nn.LayerNorm(8)), words(), overrides=marked)


def test_a_graph_with_an_added_category_is_stored_by_its_name():
    category = tg.register_category("message passing")
    b = GraphBuilder("net")
    box = b.node("Conv", category="message passing", outputs=[(8,)])
    b.edge(b.input((8,)), box)
    b.output(box)
    graph = b.build()
    again = from_json(to_json(graph))
    assert again == graph and again.nodes[0].category is category


# --------------------------------------------------------------------------- operations


def graph_network() -> tuple[Net, tuple[torch.Tensor, ...]]:
    def run(net, x, edges):
        source, target = edges
        return net.b(torch.zeros_like(x).index_add(0, target, net.a(x)[source]))

    edges = torch.tensor([[0, 1, 2, 3, 3], [1, 0, 3, 2, 1]])
    return Net(run, a=nn.Linear(8, 8), b=nn.Linear(8, 8)), (torch.randn(4, 8), edges)


def test_a_function_is_registered_for_every_figure():
    net, inputs = graph_network()
    usual = ["Linear | 8→8", "Select | by index", "Aggregate | sum", "Linear | 8→8"]
    assert boxes(tg.draw(net, inputs).graph) == usual
    category = tg.register_category("message passing")
    tg.register_operation("index_add", category="message passing")
    graph = tg.draw(net, inputs).graph
    assert boxes(graph) == usual and graph.nodes[4].category is category
    tg.register_operation(torch.Tensor.index_add, label="Sum over neighbours")  # adds to that
    graph = tg.draw(net, inputs).graph
    assert boxes(graph)[2] == "Sum over neighbours | sum" and graph.nodes[4].category is category


@pytest.mark.parametrize(
    "operation", [torch.fft.rfft2, "rfft2", "fft.rfft2", "fft_rfft2", "torch.fft.rfft2"]
)
def test_a_function_has_several_names(operation):
    """Of them all, the trace has only one."""
    net = Net(lambda net, x: net.a(torch.fft.rfft2(x).abs()), a=nn.Linear(5, 8))
    for over in (False, True):
        if over:
            fig = tg.draw(net, words(), overrides={operation: {"label": "to frequencies"}})
        else:
            tg.register_operation(operation, label="spectrum")
            fig = tg.draw(net, words())
        assert boxes(fig.graph)[0].startswith("to frequencies" if over else "spectrum")


def test_what_has_a_name_from_the_user_is_drawn():
    """Also if it is bookkeeping otherwise: a transpose, a slice, a conversion, a mask."""

    def run(net, x):
        x = net.a(x.transpose(1, 2))[:, 1:].float()
        return torch.where(x > 0, x, 0.0) + torch.zeros(8)

    net = Net(run, a=nn.Linear(8, 8))
    assert boxes(tg.draw(net, words()).graph) == ["Linear | 8→8", "x > 0", "Mask | with 0"]
    marked = {
        "transpose": {"label": "swap axes"},
        "getitem": {"label": "drop the first"},
        "float": {"category": "reshape"},
        "gt": {"label": "is positive"},
        "add": {"label": "nothing"},
        "zeros": {"label": "zeros"},
    }
    shown = boxes(tg.draw(net, words(), overrides=marked).graph)
    assert shown == [
        "swap axes",
        "Linear | 8→8",
        "drop the first | [:, 1:]",
        "float",
        "is positive",
        "Mask | with 0",
        "zeros",
        "nothing",
    ]


def test_arithmetic_that_the_user_marked_is_no_part_of_a_formula():
    net = Net(lambda net, x: torch.exp(-(x**2)) * 0.5 + 1)
    assert boxes(tg.draw(net, words()).graph) == ["0.5·exp(−x²) + 1"]
    graph = tg.draw(net, words(), overrides={"exp": {"category": "attention"}}).graph
    assert boxes(graph) == ["−x²", "exp | × 0.5, + 1"]
    assert graph.nodes[2].category is OpCategory.ATTENTION


def test_a_class_is_registered_with_all_that_inherits_from_it():
    class GraphConv(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(8, 8)

        def forward(self, x):
            return self.lin(x).relu()

    class Attentive(GraphConv):
        pass

    tg.register_category("message passing")
    tg.register_operation(GraphConv, category="message passing", leaf=True)
    net = nn.Sequential(GraphConv(), Attentive(), nn.Linear(8, 4))
    graph = tg.draw(net, words()).graph
    assert boxes(graph) == ["GraphConv", "Attentive", "Linear | 8→4"]
    assert [n.category for n in graph.nodes[1:3]] == ["message passing"] * 2
    tg.register_operation("Attentive", label="attention over neighbours", category="attention")
    graph = tg.draw(net, words(), overrides={"0": {"label": "first"}}).graph
    assert boxes(graph)[:2] == ["first", "attention over neighbours"]
    assert [n.category for n in graph.nodes[1:3]] == ["message passing", "attention"]


def test_a_module_that_is_closed_has_the_category_of_its_layers():
    """As one that is closed by the level."""
    block = own(
        "Block", lambda net, x: net.b(net.a(x).relu()), a=nn.Linear(8, 8), b=nn.Linear(8, 8)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        graph = tg.draw(nn.Sequential(block), words(), overrides={"Block": {"leaf": True}}).graph
    assert boxes(graph) == ["Block"] and graph.nodes[1].category is OpCategory.LINEAR


def test_the_whole_model_can_have_a_name_and_a_category():
    net = own("Model", lambda net, x: net.a(x), a=nn.Linear(8, 8))
    marked = {"Model": {"label": "mine", "category": "attention"}}
    graph = tg.draw(net, words(), overrides=marked, level="system").graph
    assert boxes(graph) == ["mine"] and graph.nodes[1].category is OpCategory.ATTENTION
    assert boxes(tg.draw(net, words(), overrides=marked).graph) == ["Linear | 8→8"]


def test_a_module_with_an_added_category_is_one_box():
    """So are the recurrent cells and attention blocks that Tensorgami knows by themselves."""
    tg.register_category("message passing")
    conv = own("GraphConv", lambda net, x: net.lin(x).relu() + x, lin=nn.Linear(8, 8))
    net = nn.Sequential(conv, nn.Linear(8, 4))
    assert len(boxes(tg.draw(net, words()).graph)) == 3
    marked = {"GraphConv": {"category": "message passing"}}
    graph = tg.draw(net, words(), overrides=marked).graph
    assert boxes(graph) == ["GraphConv", "Linear | 8→4"]
    assert graph.nodes[1].category == "message passing"


def test_a_module_that_is_registered_as_one_box_can_be_opened():
    block = own("Block", lambda net, x: net.a(x).relu(), a=nn.Linear(8, 8))
    net = nn.Sequential(block, nn.Linear(8, 4))
    tg.register_operation("Block", leaf=True)
    assert boxes(tg.draw(net, words()).graph) == ["Block", "Linear | 8→4"]
    opened = tg.draw(net, words(), overrides={"Block": {"leaf": False}}).graph
    assert boxes(opened) == ["Linear | 8→8, ReLU", "Linear | 8→4"]


def test_a_path_is_no_function():
    """Many call a module by the name of a function."""
    net = Net(
        lambda net, x: net.a(F.gelu(net.gelu(x) @ x)), a=nn.Linear(8, 8), gelu=nn.Linear(8, 8)
    )
    marked = tg.draw(net, words(), overrides={"gelu": {"label": "first"}}).graph
    assert boxes(marked) == ["first | 8→8", "MatMul | GELU", "Linear | 8→8"]


def test_overrides_win_over_what_is_registered():
    tg.register_operation(nn.Linear, label="dense", category="attention")
    net = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8), nn.Linear(8, 4))
    for overrides, texts in [
        (None, ["dense | 8→8", "LayerNorm", "dense | 8→4"]),
        (
            {"Linear": {"label": "projection"}},
            ["projection | 8→8", "LayerNorm", "projection | 8→4"],
        ),
        ({"2": {"label": "head"}}, ["dense | 8→8", "LayerNorm", "head | 8→4"]),
    ]:
        graph = tg.draw(net, words(), overrides=overrides).graph
        assert boxes(graph) == texts
        assert graph.nodes[1].category is OpCategory.ATTENTION


@pytest.mark.parametrize(
    ("operation", "options", "message"),
    [
        ("relu", {}, "give a category=, label= or leaf="),
        ("relu", {"category": "convv"}, r"'relu'\): unknown category 'convv': did you mean 'conv'"),
        ("relu", {"label": 3}, "'label' must be a string"),
        (nn.ReLU, {"leaf": "yes"}, "'leaf' must be True or False"),
        (nn.ReLU(), {"label": "a"}, "expected a module class, a function of the framework"),
        ("", {"label": "a"}, "expected a module class"),
        (words, {"label": "a"}, "words is a Python function of your own.*Make it an nn.Module"),
    ],
)
def test_a_registration_that_makes_no_sense_is_refused(operation, options, message):
    with pytest.raises(ValueError, match=message):
        tg.register_operation(operation, **options)


def test_overrides_that_fit_nothing_warn():
    net = nn.Sequential(nn.Linear(8, 8), nn.GELU())
    with pytest.warns(UserWarning, match=r"overrides\['Linaer'\] has no effect.*mean 'Linear'"):
        tg.draw(net, words(), overrides={"Linaer": {"label": "a"}})
    with pytest.warns(UserWarning, match=r"overrides\['index_add'\] has no effect"):
        tg.draw(net, words(), overrides={"index_add": {"label": "a"}})
    with pytest.raises(ImporterError, match="Make it an nn.Module"):
        tg.draw(net, words(), overrides={words: {"label": "a"}})
    with warnings.catch_warnings():  # what is registered may be meant for another model
        warnings.simplefilter("error")
        tg.register_operation("index_add", label="a")
        tg.draw(net, words(), overrides={"0": {"label": "a"}, nn.GELU: {"label": "b"}})
        tg.draw(Net(lambda net, x: x.cumsum(1)), words(), overrides={"cumsum": {"label": "a"}})


def test_overrides_for_several_models_fit_one_of_them():
    both = {"a": nn.Linear(8, 8), "b": nn.GELU()}, {"a": words(), "b": words()}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = tg.draw(*both, overrides={"Linear": {"label": "one"}, "GELU": {"label": "other"}})
    assert boxes(fig.graph) == ["one | 8→8", "other"]
    with pytest.warns(UserWarning, match=r"overrides\['LayerNorm'\] has no effect") as seen:
        tg.draw(*both, overrides={"Linear": {"label": "one"}, "LayerNorm": {"label": "a"}})
    assert len(seen) == 1


def test_an_unknown_operation_can_be_registered(monkeypatch):
    """The warning about it says how."""
    from tensorgami.importers.torch import catalog

    monkeypatch.delitem(catalog.FUNCTION_CATEGORY, "rfft")
    net = Net(lambda net, x: torch.fft.rfft(x))
    with pytest.warns(UnclassifiedOpWarning, match=r"tg.register_operation\('rfft', category="):
        tg.draw(net, words())
    tg.register_operation("rfft", category="attention")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        graph = tg.draw(net, words()).graph
    assert graph.nodes[1].category is OpCategory.ATTENTION


def test_an_unknown_operation_with_a_name_needs_no_warning(monkeypatch):
    from tensorgami.importers.torch import catalog

    monkeypatch.delitem(catalog.FUNCTION_CATEGORY, "rfft")
    net = Net(lambda net, x: torch.fft.rfft(x))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        graph = tg.draw(net, words(), overrides={"rfft": {"label": "spectrum"}}).graph
    assert boxes(graph) == ["spectrum"]


def test_only_what_the_figure_shows_is_worth_a_warning(monkeypatch):
    from tensorgami.importers.torch import catalog

    monkeypatch.delitem(catalog.FUNCTION_CATEGORY, "rfft")
    hidden = own("Spectrum", lambda net, x: torch.fft.rfft(x).abs() + net.w, w=weight(1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert boxes(tg.draw(nn.Sequential(hidden), words()).graph) == ["Spectrum"]


def test_registering_changes_no_graph_that_was_traced_before():
    net = Net(lambda net, x: F.gelu(x))
    before = trace(net, words())
    tg.register_operation("gelu", category="attention", label="a")
    after = trace(net, words())
    assert before.nodes[1].category is OpCategory.ACTIVATION and boxes(simplify(before)) == ["GELU"]
    assert after.nodes[1].category is OpCategory.ATTENTION and boxes(simplify(after)) == ["a"]
    assert dataclasses.replace(after.nodes[1], category="activation").category == "activation"
