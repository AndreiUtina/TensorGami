"""``tg.draw``: from a ``torch.nn.Module`` to a figure in one call (step 10, ADR-0007)."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from importlib import resources

import pytest

torch = pytest.importorskip("torch")

import matplotlib.pyplot as plt  # noqa: E402
from models import REFERENCE  # noqa: E402
from models.cnn import SmallCNN  # noqa: E402
from PIL import Image  # noqa: E402
from torch import nn  # noqa: E402

import tensorgami as tg  # noqa: E402
from tensorgami.importers import ImporterError, UnclassifiedOpWarning  # noqa: E402
from tensorgami.importers.torch import catalog, trace  # noqa: E402
from tensorgami.ir import Graph, GraphBuilder, GraphError  # noqa: E402
from tensorgami.layout import LayoutOptions, layout  # noqa: E402
from tensorgami.render import render_svg  # noqa: E402
from tensorgami.style import ThemeError, available_styles, load_style  # noqa: E402
from tensorgami.transforms import simplify  # noqa: E402
from tensorgami.views import VIEWS, available_views, get_view  # noqa: E402


@pytest.fixture(scope="module")
def cnn():
    return SmallCNN()


@pytest.fixture(scope="module")
def x():
    return torch.randn(1, 3, 32, 32)


# --------------------------------------------------------------------------- end to end


@pytest.mark.parametrize("style", available_styles())
@pytest.mark.parametrize("name", REFERENCE)
def test_every_reference_model_is_drawn(name, style):
    make, example = REFERENCE[name]
    fig = tg.draw(make(), example(), style=style)
    assert isinstance(fig, tg.Figure)
    assert fig.style.name == style
    assert fig.scene.nodes and fig.graph is not None
    assert repr(fig).startswith(f"<tensorgami.Figure '{fig.graph.name}'")


def test_from_a_module_to_a_png(cnn, x, tmp_path):
    fig = tg.draw(cnn, x)
    path = fig.save(tmp_path / "cnn.png", dpi=300)
    w, h = fig.size
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert abs(image.width - w * 300 / 96) <= 1 and abs(image.height - h * 300 / 96) <= 1
    png, shown = fig._repr_png_()  # what Jupyter displays
    assert png.startswith(b"\x89PNG") and shown == {"width": round(w), "height": round(h)}


def test_draw_is_the_pipeline_in_one_call(cnn, x):
    theme = load_style("origami")
    graph = simplify(trace(cnn, x), 1)
    manual = render_svg(layout(graph, theme, LayoutOptions.for_style(theme, direction="TB")), theme)
    fig = tg.draw(cnn, x, level=1, style="origami", direction="TB")
    assert fig.to_svg() == manual
    assert fig.graph == graph  # the graph that is drawn, simplified to the level


# --------------------------------------------------------------------------- options


def test_options_after_the_input_are_keyword_only(cnn, x):
    with pytest.raises(TypeError):
        tg.draw(cnn, x, 2)


def test_level_by_number_or_name(cnn, x):
    assert tg.draw(cnn, x, level="stages").to_svg() == tg.draw(cnn, x, level=1).to_svg()
    assert len(tg.draw(cnn, x, level="system").graph.nodes) == 3  # input → model → output


class Tower(nn.Module):
    """Four stages of four blocks of five layers, each layer a little wider."""

    def __init__(self) -> None:
        super().__init__()
        sizes = range(8, 8 * 81, 8)
        layers = [nn.Linear(size, size + 8) for size in sizes]
        blocks = [nn.Sequential(*layers[k : k + 5]) for k in range(0, 80, 5)]
        self.stages = nn.ModuleList(nn.Sequential(*blocks[k : k + 4]) for k in range(0, 16, 4))

    def forward(self, x):
        for stage in self.stages:
            x = stage(x)
        return x


def test_auto_shows_as_much_as_is_easy_to_read(cnn, x):
    assert tg.draw(cnn, x, width="7in", level="auto").level == "layers"
    model, example = Tower(), torch.randn(1, 8)
    fig = tg.draw(model, example, width="7in", level="auto")
    assert fig.level == "depth 2" and "level 'depth 2', 7 in wide, box names 9 pt" in repr(fig)
    again = tg.draw(model, example, width="7in", level=fig.level)
    assert again.graph == fig.graph and again.level == fig.level
    assert tg.draw(model, example, level="Auto").level == "depth 2"  # to fit a screen
    every_layer = tg.draw(model, example)
    assert every_layer.level == "layers" and "level" not in repr(every_layer)


def test_style_by_name_path_or_theme(cnn, x, tmp_path):
    expected = tg.draw(cnn, x, style="origami").to_svg()
    path = tmp_path / "mine.toml"
    path.write_text(
        (resources.files("tensorgami.style.themes") / "origami.toml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    assert tg.draw(cnn, x, style=path).to_svg() == expected
    assert tg.draw(cnn, x, style=str(path)).to_svg() == expected
    assert tg.draw(cnn, x, style=load_style("origami")).to_svg() == expected


def test_layout_options_pass_through(cnn, x):
    assert tg.draw(cnn, x, direction="tb").to_svg() == tg.draw(cnn, x, direction="TB").to_svg()
    tall = tg.draw(cnn, x, direction="TB").size
    assert tall[1] > tall[0]
    plain = tg.draw(cnn, x, legend=False)
    assert not [n for n in plain.scene.nodes if n.id.startswith("legend:")]
    assert [n for n in tg.draw(cnn, x).scene.nodes if n.id.startswith("legend:")]


def test_overrides_reach_the_importer(cnn, x):
    fig = tg.draw(cnn, x, overrides={"classifier.2": {"label": "Classifier head"}})
    assert "Classifier head" in {node.label for node in fig.scene.nodes}


def test_views(cnn, x):
    assert available_views() == ["auto", "block", "unrolled", "volume", "cell"]
    assert VIEWS["auto"].choose(trace(cnn, x)) is get_view("block")
    assert tg.draw(cnn, x, view="block").to_svg() == tg.draw(cnn, x).to_svg()


# --------------------------------------------------------------------------- no side effects


def test_draw_leaves_the_model_the_caller_and_the_disk_alone(x, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = SmallCNN().train()  # dropout and batch-norm statistics would change in train mode
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state()
    figures = plt.get_fignums()

    tg.draw(model, x)._repr_png_()

    assert all(m.training for m in model.modules())
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert torch.equal(torch.get_rng_state(), rng)
    assert plt.get_fignums() == figures  # no pyplot figures left open
    assert list(tmp_path.iterdir()) == []  # nothing saved until fig.save(...)


def test_import_stays_light():
    code = (
        "import sys, tensorgami as tg; tg.draw; "
        "print('torch' in sys.modules, 'matplotlib' in sys.modules, 'draw' in dir(tg))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    # matplotlib comes with tg.Figure; torch only when a model is actually drawn
    assert result.stdout.split()[0] == "False" and result.stdout.split()[2] == "True"


# --------------------------------------------------------------------------- errors


class MustNotRun(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)

    def forward(self, x):  # pragma: no cover - the arguments are checked first
        raise AssertionError("the model ran before the arguments were checked")


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"directon": "TB"}, TypeError, "did you mean 'direction'"),
        ({"theme": "origami"}, TypeError, "did you mean 'style'"),
        ({"varient": "dark"}, TypeError, "did you mean 'variant'"),
        ({"variant": "night"}, ValueError, "unknown variant 'night'; available: dark"),
        ({"pallete": "mono"}, TypeError, "did you mean 'palette'"),
        ({"palette": "pastel"}, ValueError, "unknown palette 'pastel'; available: colorblind"),
        ({"fitt": "slide"}, TypeError, "did you mean 'fit'"),
        ({"fit": "poster"}, ValueError, "unknown fit 'poster'; available: slide, slide-4:3"),
        ({"fit": "slide", "width": "3.5in"}, ValueError, "give one of them"),
        ({"height": "4in"}, ValueError, "give width="),
        ({"width": "wide"}, ValueError, "width: a length such as '3.5in'"),
        ({"colour": "red"}, TypeError, "layout options are: direction"),
        ({"style": "origamy"}, ThemeError, "built-in styles: default, etching, origami"),
        ({"level": 9}, ValueError, "level must be one of 0 system"),
        ({"level": "automatic"}, ValueError, "or, in tg.draw, 'auto'; got 'automatic'"),
        ({"direction": "XY"}, ValueError, "direction must be 'LR'"),
        ({"view": "fancy"}, ValueError, "unknown view 'fancy'"),
        ({"wrap_width": "wide"}, TypeError, None),
    ],
)
def test_bad_arguments_fail_before_the_model_runs(options, error, message):
    with pytest.raises(error, match=message):
        tg.draw(MustNotRun(), torch.randn(1, 4), **options)


def test_model_errors_say_what_to_do(cnn):
    with pytest.raises(ImporterError, match=r"x\.unsqueeze\(0\)"):
        tg.draw(cnn, torch.randn(3, 32, 32))  # no batch dimension
    with pytest.raises(ImporterError, match=r"create it first, e\.g\. SmallCNN\(\)"):
        tg.draw(SmallCNN, torch.randn(1, 3, 32, 32))  # the class, not a model


class Spectrum(nn.Module):
    def forward(self, x):
        return torch.fft.rfft(x).abs()


def test_warnings_point_at_the_callers_line(monkeypatch):
    monkeypatch.delitem(catalog.FUNCTION_CATEGORY, "rfft")
    with pytest.warns(UnclassifiedOpWarning, match="rfft") as record:
        tg.draw(Spectrum(), torch.randn(1, 8))
    assert record[0].filename == __file__


def test_recurrent_models_get_the_unrolled_view():
    make, example = REFERENCE["convlstm"]
    fig = tg.draw(make(), example())  # view="auto": a cell called step after step
    assert any(g.type_name == "unrolled" for g in fig.graph.groups)
    folded = tg.draw(make(), example(), view="block")
    assert not any(g.type_name == "unrolled" for g in folded.graph.groups)
    make, example = REFERENCE["lstm"]
    fig = tg.draw(make(), example(), view="unrolled")  # a fused nn.LSTM, on request
    cells = [n for n in fig.graph.nodes if n.op == "LSTMCell"]
    assert len(cells) == 2 * 4  # 2 layers × 4 of the 5 steps (1, 2, 3, ⋯, 5)


def test_cell_view_draws_each_kind_of_cell_once():
    make, example = REFERENCE["convlstm"]
    fig = tg.draw(make(), example(), view="cell")  # two layers of one cell type
    assert [g.title for g in fig.scene.groups] == ["ConvLSTMCell · gates: Conv2d"]
    make, example = REFERENCE["lstm"]
    fig = tg.draw(make(), example(), view="cell")
    assert [g.title for g in fig.scene.groups] == ["LSTM cell · 8 → 32"]


# --------------------------------------------------------------------------- several models (11e)


def cgan():
    (make_g, example_g), (make_d, example_d) = (
        REFERENCE["cgan_generator"],
        REFERENCE["cgan_discriminator"],
    )
    (z, labels), (image, _) = example_g(), example_d()
    models = {"generator": make_g(), "discriminator": make_d()}
    inputs = {
        "generator": {"z": z, "labels": labels},
        "discriminator": {"image": image, "labels": labels},
    }
    return models, inputs


GAN = dict(
    links=[
        ("generator", "discriminator.image", "fake image"),
        ("generator.labels", "discriminator.labels"),
    ],
    annotations=[
        tg.Input("real image", to="discriminator.image"),
        tg.Loss("adversarial loss", "discriminator", trains=["generator", "discriminator"]),
    ],
)


def test_a_gan_in_one_figure():
    models, inputs = cgan()
    fig = tg.draw(models, inputs, **GAN)
    assert fig.graph.name == "generator + discriminator"
    assert {f.title for f in fig.scene.groups} >= {"generator", "discriminator"}
    inputs_drawn = {n.label for n in fig.graph.nodes if n.is_input}
    assert inputs_drawn == {"z", "labels", "real image"}  # one condition feeds both
    arrows = [
        e for e in fig.scene.edges if e.kind.value == "training" and isinstance(e.source, str)
    ]
    assert len(arrows) == 2  # the adversarial loop
    overview = tg.draw(models, inputs, level=0, **GAN)  # each model one box
    assert len([n for n in overview.graph.nodes if n.group in ("generator", "discriminator")]) == 2


def test_vae_losses():
    make, example = REFERENCE["vae"]
    fig = tg.draw(
        make(),
        example(),
        overrides={"mu": {"label": "μ"}, "logvar": {"label": "log σ²"}},
        annotations=[
            tg.Loss("reconstruction", "output 0", "input"),
            tg.Loss("KL divergence", "mu", "logvar"),
            tg.Note("the latent code", at="mu"),
        ],
    )
    losses = {n.label for n in fig.graph.nodes if n.category.value == "loss"}
    assert losses == {"reconstruction", "KL divergence"}
    assert "the latent code" in {n.detail for n in fig.scene.nodes}


@pytest.mark.parametrize(
    ("args", "error", "message"),
    [
        ({"links": [("a",)]}, TypeError, "each entry is"),
        ({"annotations": ["loss"]}, TypeError, "tg.Loss, tg.Input or tg.Note"),
    ],
)
def test_bad_extras_fail_before_the_model_runs(args, error, message):
    with pytest.raises(error, match=message):
        tg.draw(MustNotRun(), torch.randn(1, 4), **args)


def test_several_models_need_named_inputs():
    with pytest.raises(ValueError, match="dict of example inputs with the same names"):
        tg.draw({"a": MustNotRun(), "b": MustNotRun()}, {"a": torch.randn(1, 4)})
    with pytest.raises(ValueError, match="names without dots"):
        tg.draw({"a.b": MustNotRun()}, {"a.b": torch.randn(1, 4)})


def test_unknown_references_list_the_names_there_are():
    make, example = REFERENCE["vae"]
    with pytest.raises(ValueError, match="nothing called 'mean'; try one of: input"):
        tg.draw(make(), example(), annotations=[tg.Loss("KL", "mean")])
    with pytest.raises(ValueError, match="needs the tensors it compares"):
        tg.Loss("empty")


def test_draw_meta_device_model():
    """Verify that a model on the meta device draws end-to-end without computation."""
    model = SmallCNN().to("meta")
    fig = tg.draw(model, torch.randn(1, 3, 32, 32))
    assert isinstance(fig, tg.Figure)
    assert fig.scene.nodes


# --------------------------------------------------------------------------- graphs


def built() -> Graph:
    """A model that was never written."""
    b = GraphBuilder("my net", "MyNet")
    body = b.group("body", "Sequential")
    sizes = {"in_features": 8, "out_features": 4}
    layer = b.node("Linear", category="linear", group=body, outputs=[(1, 4)], params=sizes)
    half = b.node("mul", group=body, outputs=[(1, 4)], params={"args": (0.5,)})
    b.edge(b.input((1, 8)), layer)
    b.edge(layer, half)
    b.output(half)
    return b.build()


def same_figure(one: tg.Figure, other: tg.Figure) -> bool:
    return one.to_svg() == other.to_svg()


def test_a_graph_is_drawn_as_it_was_built():
    fig = tg.draw(built())
    assert fig.level == "as built" and fig.graph == built()
    svg = fig.to_svg()
    assert "my net" in svg and "8→4" in svg and "× 0.5" in svg
    layers = tg.draw(built(), level="layers", style="origami", variant="dark", width="3.5in")
    assert layers.level == "layers" and len(layers.graph.nodes) == 3  # × 0.5 is in the layer's box


@pytest.mark.parametrize("name", REFERENCE)
def test_the_graph_of_a_figure_can_be_drawn_again(name):
    make, example = REFERENCE[name]
    fig = tg.draw(make(), example(), view="block")
    assert same_figure(tg.draw(fig.graph), fig)


def test_a_figure_can_be_edited_before_it_is_drawn():
    """What nothing else can change: a node less, another label."""
    graph = tg.draw(SmallCNN(), torch.randn(1, 3, 32, 32)).graph
    first = next(n for n in graph.nodes if n.op == "Conv2d")
    nodes = [
        dataclasses.replace(n, label="stem", category="attention") if n == first else n
        for n in graph.nodes
    ]
    fig = tg.draw(dataclasses.replace(graph, nodes=tuple(nodes)))
    assert "stem" in fig.to_svg() and fig.graph.node(first.id).category == "attention"


def test_a_trace_can_be_drawn_at_every_level(cnn, x):
    graph = trace(cnn, x)
    for level in (0, 1, "depth 2", 2, 3, "auto"):
        assert same_figure(tg.draw(graph, level=level), tg.draw(cnn, x, level=level))
    for page in ({"fit": "slide"}, {"width": "3.5in"}):
        sized = tg.draw(graph, level="auto", **page)
        assert same_figure(sized, tg.draw(cnn, x, level="auto", **page))


def test_graphs_and_models_stand_side_by_side():
    both = {"mine": built(), "head": nn.Linear(4, 2)}
    fig = tg.draw(both, {"head": torch.randn(1, 4)}, links=[("mine", "head.input")])
    titles = {g.label for g in fig.graph.groups}
    assert {"mine", "head"} <= titles and fig.level == "layers"
    alone = tg.draw({"a": built(), "b": built()})
    assert alone.level == "as built" and len(alone.graph.nodes) == 2 * len(built().nodes)


@pytest.mark.parametrize(
    ("options", "named"),
    [
        ({"example_input": torch.randn(4, 4)}, "example_input"),
        ({"overrides": {"Linear": {"label": "a"}}}, "overrides"),
        ({"activations": True}, "activations"),
    ],
)
def test_a_graph_does_not_run(options, named):
    with pytest.raises(TypeError, match=f"does not run: no {named}.*dataclasses.replace"):
        tg.draw(built(), **options)
    assert tg.draw(built(), None, overrides={}, activations=False)


def test_a_model_needs_an_example_input(cnn):
    with pytest.raises(TypeError, match=r"draw\(\) needs an example input.*tg.draw\(model, torch"):
        tg.draw(cnn)
    with pytest.raises(ValueError, match="missing: cnn"):
        tg.draw({"mine": built(), "cnn": cnn}, {"mine": None})


def test_a_graph_that_is_broken_is_refused():
    graph = built()
    with pytest.raises(GraphError):
        tg.draw(dataclasses.replace(graph, nodes=graph.nodes[1:]))
