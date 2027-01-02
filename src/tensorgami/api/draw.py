"""``tg.draw``: from a loaded model, or a graph, to a figure in one call (ADR-0007, ADR-0008)."""

from __future__ import annotations

import difflib
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tensorgami.api.annotations import Annotation, Input, Loss, Note
from tensorgami.api.figure import Figure
from tensorgami.api.fit import AUTO, Drawn, check_fit, document, fit_to_page, fit_to_screen
from tensorgami.importers.report import TraceReport, warn
from tensorgami.ir import Graph, GraphValidator
from tensorgami.ir.activations import ActivationStore, resolve
from tensorgami.layout import LayoutOptions
from tensorgami.style import DEFAULT_STYLE, Theme, load_style, lookalikes
from tensorgami.transforms import Depth, Level
from tensorgami.transforms.annotate import add_input, add_loss, add_note, compose, link
from tensorgami.views import get_view

if TYPE_CHECKING:
    from torch import nn

LAYOUT_OPTIONS = tuple(f.name for f in fields(LayoutOptions))
_PARAMETERS = (
    "level",
    "view",
    "style",
    "variant",
    "palette",
    "fit",
    "width",
    "height",
    "overrides",
    "links",
    "annotations",
    "direction",
    "activations",
    *LAYOUT_OPTIONS,
)
_RENAMED = {"theme": "style"}  # the name sketched in ADR-0007, before ADR-0008
AS_BUILT = "as built"  # the level of a graph that is drawn box by box


def draw(
    model: nn.Module | Graph | Mapping[str, nn.Module | Graph],
    example_input: Any = None,
    *,
    level: int | str | Depth | None = None,
    view: str = "auto",
    style: str | Path | Theme = DEFAULT_STYLE,
    variant: str | Sequence[str] | None = None,
    palette: str | None = None,
    fit: str | None = None,
    width: str | float | None = None,
    height: str | float | None = None,
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
    links: Sequence[tuple[str, ...]] = (),
    annotations: Sequence[Annotation] = (),
    direction: str | None = None,
    activations: bool = False,
    **layout_options: Any,
) -> Figure:
    """Draw ``model`` as it runs on ``example_input``, or a graph as it was built.

    The model runs once, without gradients and in eval mode; its weights, training flags and
    the caller's random state are left as they were. Nothing is written to disk: the figure
    shows inline in Jupyter and is saved only on request, ``fig.save("model.png", dpi=300)``.

    Args:
        model: a loaded ``torch.nn.Module``, on any device (the input is moved to it), or a
            program from ``torch.export``. Or a :class:`~tensorgami.ir.Graph`: one that you
            built (:class:`~tensorgami.ir.GraphBuilder`), the trace of a model
            (:func:`tensorgami.importers.torch.trace`), or ``fig.graph``, also edited.
        example_input: what the model is called with: a tensor, a tuple of positional
            arguments, or a dict of keyword arguments. Include the batch dimension. (A graph
            needs none.)
        level: the detail, by number or name: 0 ``"system"`` (one box), 1 ``"stages"`` (the
            model's direct sub-modules), 2 ``"layers"`` (default), 3 ``"operators"``
            (everything traced), 4 ``"cells"``. A graph is drawn as it was built unless a level is
            given: a box for every node. Between stages and layers, ``"depth 3"`` draws
            every module three levels deep as one box. ``"auto"`` shows as much as is easy to
            read where the figure goes: with box names of at least 7 pt at a given ``width``,
            10 pt on a slide, or else in a figure that fits the screen. For that it closes the
            modules, innermost first; it may also turn the figure, unless ``direction`` or a
            wrap length is given, or draw a U-Net in rows. ``fig.level`` says what it chose.
        view: ``"block"`` (boxes and wires), ``"unrolled"`` (recurrence as a time × layer
            grid, with per-step inputs x_t), ``"volume"`` (CNN layers as tensor volumes),
            ``"cell"`` (the recurrent cells drawn as their gates), or ``"auto"`` (default:
            unrolled when modules are called step after step with state passed along, block
            otherwise, also if a step does more than call them).
        style: a built-in style (``"default"``, ``"origami"``, ``"origami-extended"``), the
            path of a ``.toml`` style, or a loaded :class:`~tensorgami.style.Theme`.
        variant: the style recoloured for where the figure goes: ``"dark"`` (a dark
            background, for slides) or ``"greyscale"`` (black-and-white print); a list
            applies several in order.
        palette: the operations' colours, for any style: ``"colorblind"`` (safe for
            colour-vision deficiency), ``"tab10"`` (matplotlib's colours, to match your plots),
            ``"vivid"`` (saturated, for slides and posters) or ``"mono"`` (one hue: layers
            with weights darker).
        fit: ``"slide"``: a figure made for a 16:9 slide (13.33 × 7.5 in, as PowerPoint,
            Keynote and Google Slides): larger text and lines, the layout whose text is
            largest once it fills the slide, centred on the slide's proportions; saved at that
            size (``fig.save("model.png", dpi=144)``: 1920 × 1080). ``"slide-4:3"``: 10 ×
            7.5 in.
        width: the figure's width in a document, e.g. ``"3.5in"`` (a two-column paper's
            column), ``"8.9cm"``, ``"88mm"``, ``"252pt"`` or a number of inches: laid out to
            fit it with the style's text size (box names 9 pt), shrunk only if nothing fits,
            and saved exactly that wide, so LaTeX's ``\\includegraphics`` places it at true
            size. ``height``: the most it may take (default: 9 in, a page's text height).
        overrides: what a part of the model is, by module path, class name or function:
            ``"category"``, ``"label"``, or ``"leaf"``: True for a module that is one box, False
            for one to look into. E.g.
            ``{"ConvLSTMCell": {"category": "recurrent", "label": "ConvLSTM cell"}}`` or
            ``{"fft.rfft2": {"label": "to frequencies"}}``. ``tg.register_operation`` says it for
            every figure, and ``tg.register_category`` adds a category of your own.
        links: with several models (``model`` a dict of name → module, ``example_input`` a
            dict of name → input), which tensor feeds which model input, as ``(source,
            target)`` or ``(source, target, label)``, e.g. ``("generator",
            "discriminator.image")``: the generator's output is the image its discriminator
            judges.
        annotations: what no module contains: ``tg.Loss`` terms (with ``trains=`` for the
            arrows back to the models they train), extra ``tg.Input`` and ``tg.Note``.
            Tensors are named by input/output names (``"input"``, ``"output 0"``, keyword
            names) or module paths (``"mu"``); with several models, after the model's name
            (``"discriminator.image"``; the name alone is the model's output).
        direction: ``"LR"`` (left → right) or ``"TB"`` (top → bottom); by default the
            style's choice, else ``"LR"``.
        activations: keep what every layer produces on the example input (a summary: value
            range, share of zeros, the most active feature maps), for ``fig.animate()`` to
            show under the figure as each layer runs; ``fig.activations`` holds them. The
            figure itself is unchanged. Needs real tensors (not the meta device).
        **layout_options: further :class:`~tensorgami.layout.LayoutOptions`, e.g.
            ``legend=False``, ``rank_gap=64``, ``wrap_width`` (left → right: wrap into rows
            beyond it; ``None``: one row) or ``wrap_height`` (top → bottom: columns).

    Example::

        import tensorgami as tg

        fig = tg.draw(model, torch.randn(1, 3, 224, 224), style="origami")
        fig  # shows inline in Jupyter
        fig.save("model.png", dpi=300)
    """
    # every argument is checked before the model runs, so a typo costs no forward pass
    _check_names(layout_options)
    _check_model(model, example_input, overrides, activations)
    _check_extras(links, annotations)
    theme = load_style(style, variant, palette)
    if fit is not None and width is not None:
        raise ValueError("fit= and width= both size the figure: give one of them")
    if height is not None and width is None:
        raise ValueError("height= is the most a figure of a given width= may take: give width=")
    page = check_fit(fit) if fit is not None else None
    if width is not None:
        page = document(width, height)
    if direction is not None:
        layout_options["direction"] = direction
    options = LayoutOptions.for_style(theme, **layout_options)
    auto = isinstance(level, str) and level.lower() == AUTO
    if level is None:
        models = list(model.values()) if isinstance(model, Mapping) else [model]
        level = None if all(isinstance(m, Graph) for m in models) else Level.LAYERS
    else:
        level = AUTO if auto else Level.parse(level)
    chosen = get_view(view)

    traced, stores, report = _capture(model, example_input, overrides, activations)
    graph = _annotate(traced, links, annotations)
    if page is not None:
        drawn = fit_to_page(
            page, graph, theme, chosen, level=level, options=options, fixed=set(layout_options)
        )
    elif auto:
        drawn = fit_to_screen(graph, theme, chosen, options=options)
    else:
        shown, scene = chosen.draw(graph, theme, level=level, options=options)
        drawn = Drawn(shown, scene, theme, level)
    warn(report.in_figure(drawn.graph))
    _check_colours(drawn)
    found = resolve(stores, drawn.graph) if activations else None
    if activations and not found:
        warnings.warn(
            "activations=True: no values to show (a model on the meta device has none)",
            stacklevel=2,
        )
    return Figure(
        drawn.scene,
        drawn.theme,
        drawn.graph,
        level=AS_BUILT if drawn.level is None else drawn.level.name.lower(),
        fitted=drawn.fitted,
        activations=found,
    )


def _capture(
    model, example_input: Any, overrides: Mapping | None, activations: bool = False
) -> tuple[Graph, dict[str, ActivationStore], TraceReport]:
    """The traced graph (several models composed into one); with ``activations``, what each model
    produced, by model name (``""`` for one model); and what there is to say about it."""
    several = isinstance(model, Mapping)
    graphs: dict[str, Graph] = {}
    stores: dict[str, ActivationStore] = {}
    reports: list[TraceReport] = []
    for name, module in model.items() if several else [("", model)]:
        if isinstance(module, Graph):
            graphs[name] = GraphValidator().ensure_valid(module)
            continue
        from tensorgami.importers.torch import TorchImporter  # torch is imported only for a model

        own = _own(name, model, overrides) if several else overrides
        example = example_input[name] if several else example_input
        graphs[name], store, report = TorchImporter(overrides=own).run(
            module, example, activations=activations
        )
        reports.append(report)
        if store is not None:
            stores[name] = store
    return compose(graphs) if several else graphs[""], stores, TraceReport.of(reports)


def _own(name: str, models: Mapping, overrides: Mapping | None) -> dict | None:
    """The overrides for one of several models: its own (``"generator.fc"`` → ``"fc"``) and
    the shared ones (class names and paths without a model's name)."""
    if not overrides:
        return None
    own = {}
    for key, value in overrides.items():
        head, _, rest = key.partition(".") if isinstance(key, str) else ("", "", "")
        if head == name and rest:
            own[rest] = value
        elif head not in models:
            own[key] = value
    return own


def _annotate(graph: Graph, links: Sequence[tuple[str, ...]], annotations) -> Graph:
    for a in annotations:  # extra inputs first: a link may then replace the input they join
        if isinstance(a, Input):
            graph = add_input(graph, a.name, a.to)
    for source, target, *label in links:
        graph = link(graph, source, target, *label)
    for a in annotations:
        if isinstance(a, Loss):
            graph = add_loss(graph, a.name, a.inputs, a.trains)
        elif isinstance(a, Note):
            graph = add_note(graph, a.text, a.at)
    return graph


def _check_model(model, example_input, overrides, activations: bool) -> None:
    several = isinstance(model, Mapping)
    if several and (not model or not all(isinstance(k, str) and "." not in k for k in model)):
        raise ValueError("several models: a dict of name → model, names without dots")
    to_run = [k for k, m in model.items() if not isinstance(m, Graph)] if several else []
    if several and to_run:
        given = example_input if isinstance(example_input, Mapping) else {}
        if missing := sorted(set(to_run) - set(given)):
            listed = ", ".join(missing) if given else "all"
            raise ValueError(
                "several models need a dict of example inputs with the same names "
                f"({', '.join(to_run)}); missing: {listed}"
            )
    elif isinstance(model, Graph) or several:
        given = {
            "example_input": example_input is not None,
            "overrides": bool(overrides),
            "activations": activations,
        }
        if unused := [name for name, value in given.items() if value]:
            raise TypeError(
                f"a graph is drawn as it is and does not run: no {' or '.join(unused)}. To change "
                "it, build it again from its parts: dataclasses.replace(graph, nodes=...)"
            )
    elif example_input is None:
        raise TypeError(
            "draw() needs an example input: what the model is called with, e.g. "
            "tg.draw(model, torch.randn(1, 3, 224, 224)), or () if it takes nothing"
        )


def _check_colours(drawn: Drawn) -> None:
    """Warn of an added category whose colour looks like another one in this figure."""
    for own, other in lookalikes(drawn.theme, drawn.scene.categories()):
        names = [drawn.theme.node_style(c).name for c in (own, other)]
        warnings.warn(
            f"{names[0]!r} looks much like {names[1]!r} in this style: give it another colour, "
            f"tg.register_category({str(own)!r}, color='#...')",
            stacklevel=3,
        )


def _check_extras(links, annotations) -> None:
    for entry in links:
        if not (isinstance(entry, tuple) and len(entry) in (2, 3)):
            raise TypeError(
                f"links: each entry is (source, target) or (source, target, label); got {entry!r}"
            )
    for a in annotations:
        if not isinstance(a, Loss | Input | Note):
            raise TypeError(f"annotations: tg.Loss, tg.Input or tg.Note; got {a!r}")


def _check_names(layout_options: Mapping[str, Any]) -> None:
    for name in layout_options:
        if name in LAYOUT_OPTIONS:
            continue
        close = (
            [_RENAMED[name]]
            if name in _RENAMED
            else difflib.get_close_matches(name, _PARAMETERS, n=1)
        )
        hint = (
            f"; did you mean {close[0]!r}?"
            if close
            else f"; layout options are: {', '.join(LAYOUT_OPTIONS)}"
        )
        raise TypeError(f"draw() got an unexpected keyword argument {name!r}{hint}")
