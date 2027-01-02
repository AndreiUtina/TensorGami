from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tensorgami.style import (
    Color,
    TextRole,
    ThemeError,
    load_theme,
    parse_theme,
    read_theme,
)
from tensorgami.style.validation import (
    DistinctCategoriesRule,
    DistinctEdgesRule,
    TextContrastRule,
)
from tensorgami.vocabulary import EdgeKind, OpCategory

DEFAULT_TOML = (Path(__file__).parents[1] / "src/tensorgami/style/themes/default.toml").read_text(
    encoding="utf-8"
)


# --------------------------------------------------------------------------- loading


def test_theme_can_be_loaded_from_a_path(tmp_path):
    path = tmp_path / "mine.toml"
    path.write_text(DEFAULT_TOML.replace('name = "default"', 'name = "mine"'), encoding="utf-8")
    assert load_theme(path).name == "mine"
    assert load_theme(str(path)).name == "mine"


def test_missing_theme_file():
    with pytest.raises(ThemeError, match="not found"):
        read_theme(Path("/nonexistent/theme.toml"))


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('fill = "#bfdbfe"', 'fill = "blue"', r"categories\.conv\.fill"),
        ('shape = "pill"\nfill = "#e2e8f0"', 'shape = "hexagon"\nfill = "#e2e8f0"', "shape"),
        ('family = "mono"', 'family = "serif"', "unknown family"),
        ("dash = [4, 3]\ncorner_radius", "dash = [-1]\ncorner_radius", "dash"),
        ("= 600", "== 600", "invalid TOML"),
    ],
)
def test_malformed_themes_report_the_offending_key(old, new, message):
    assert old in DEFAULT_TOML
    with pytest.raises(ThemeError, match=message):
        parse_theme(DEFAULT_TOML.replace(old, new, 1))


# --------------------------------------------------------------------------- validation


def _with_node(theme, category, **changes):
    nodes = dict(theme.nodes)
    nodes[category] = dataclasses.replace(nodes[category], **changes)
    return dataclasses.replace(theme, nodes=nodes)


def test_text_contrast_rule_flags_low_contrast_fill(theme):
    bad = _with_node(theme, OpCategory.CONV, fill=Color.from_hex("#1e293b"))
    issues = list(TextContrastRule().check(bad))
    assert any("label on 'conv'" in i.message for i in issues)


def test_distinct_categories_rule_flags_lookalike_hues(theme):
    conv = theme.node_style(OpCategory.CONV)
    bad = _with_node(theme, OpCategory.LINEAR, fill=conv.fill, stroke=conv.stroke)
    messages = [i.message for i in DistinctCategoriesRule().check(bad)]
    assert any("'conv' and 'linear'" in m for m in messages)


def test_distinct_edges_rule_flags_identical_edge_styles(theme):
    edges = dict(theme.edges)
    edges[EdgeKind.STATE] = edges[EdgeKind.DATA]
    bad = dataclasses.replace(theme, edges=edges)
    assert list(DistinctEdgesRule().check(bad))


def test_load_theme_refuses_invalid_theme(tmp_path):
    path = tmp_path / "ugly.toml"
    path.write_text(DEFAULT_TOML.replace('fill = "#bfdbfe"', 'fill = "#0f172a"'), encoding="utf-8")
    with pytest.raises(ThemeError, match="failed validation"):
        load_theme(path)
    assert load_theme(path, validate=False).node_style(OpCategory.CONV).fill.hex == "#0f172a"


# --------------------------------------------------------------------------- named styles


def test_a_style_may_carry_layout_preferences():
    theme = parse_theme(DEFAULT_TOML + '\n[layout]\nrank_gap = 96\ndirection = "TB"\n')
    assert dict(theme.layout) == {"rank_gap": 96, "direction": "TB"}
    assert dict(parse_theme(DEFAULT_TOML).layout) == {}
    with pytest.raises(ThemeError, match="layout.rank_gap"):
        parse_theme(DEFAULT_TOML + "\n[layout]\nrank_gap = [1, 2]\n")


# --------------------------------------------------------------------------- origami


def test_new_style_keys_are_parsed_and_checked():
    toml = DEFAULT_TOML.replace(
        'fill = "#bfdbfe"\nstroke = "#1d4ed8"',
        'fill = "#bfdbfe"\nstroke = "#1d4ed8"\nopacity = 0.5',
    )
    assert parse_theme(toml).node_style(OpCategory.CONV).opacity == 0.5
    with pytest.raises(ThemeError, match="categories.conv.opacity"):
        parse_theme(toml.replace("opacity = 0.5", "opacity = 1.5"))
    with pytest.raises(ThemeError, match="edges.data.start"):
        parse_theme(
            DEFAULT_TOML.replace('arrow = "filled"\n', 'arrow = "filled"\nstart = "star"\n', 1)
        )
    default = parse_theme(DEFAULT_TOML)
    assert default.node_style(OpCategory.CONV).opacity == 1.0  # defaults keep the old look
    assert default.edge_style(EdgeKind.DATA).start.value == "none"
    assert not default.font(TextRole.GROUP_TITLE).caps and default.group.fill_opacity == 1.0


def test_box_geometry_is_parsed_and_checked():
    from tensorgami.style import BoxGeometry, TextLayout

    assert parse_theme(DEFAULT_TOML).boxes == BoxGeometry()  # defaults keep the old look
    toml = DEFAULT_TOML + '\n[boxes]\ntext = "inline"\nheight = 26\nuniform_width = true\n'
    boxes = parse_theme(toml).boxes
    assert (boxes.text_lr, boxes.text_tb) == (TextLayout.INLINE, TextLayout.INLINE)
    assert (boxes.height, boxes.uniform_width) == (26, True)
    per_direction = DEFAULT_TOML + '\n[boxes]\ntext = { TB = "inline", LR = "rotated" }\n'
    boxes = parse_theme(per_direction).boxes
    assert boxes.text(vertical=True) is TextLayout.INLINE
    assert boxes.text(vertical=False) is TextLayout.ROTATED
    for bad, message in [
        ('text = "sideways"', "boxes.text.TB: expected one of: stacked, inline, rotated"),
        ('text = { XY = "inline" }', r"boxes.text: use one arrangement or \{ TB = …, LR = … \}"),
        ("height = true", "boxes.height: expected a number"),
        ('uniform_width = "yes"', "boxes.uniform_width: expected true or false"),
        ("colour = 1", "boxes: unknown keys"),
    ]:
        with pytest.raises(ThemeError, match=message):
            parse_theme(DEFAULT_TOML + f"\n[boxes]\n{bad}\n")
