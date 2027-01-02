"""Load a :class:`Theme` from a TOML file (parsing only; validation lives elsewhere)."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from typing import Any

from tensorgami.style.color import Color
from tensorgami.style.glyphs import (
    ArrowHead,
    BoxGeometry,
    EdgeStyle,
    Font,
    GroupStyle,
    Metrics,
    NodeStyle,
    Shape,
    TextLayout,
    TextRole,
    Texture,
)
from tensorgami.style.theme import Theme, ThemeError
from tensorgami.vocabulary import EdgeKind, OpCategory

_BUILTIN_PACKAGE = "tensorgami.style.themes"


def available_themes() -> list[str]:
    """Names of the themes shipped with Tensorgami."""
    folder = resources.files(_BUILTIN_PACKAGE)
    names = (p.name for p in folder.iterdir())
    return sorted(n.removesuffix(".toml") for n in names if n.endswith(".toml"))


def read_theme(source: str | Path) -> Theme:
    """Parse a built-in theme by name, or a ``.toml`` file by path."""
    if isinstance(source, Path) or str(source).endswith(".toml"):
        path = Path(source)
        if not path.is_file():
            raise ThemeError(f"style file not found: {path}")
        text = path.read_text(encoding="utf-8")
    else:
        resource = resources.files(_BUILTIN_PACKAGE) / f"{source}.toml"
        if not resource.is_file():
            known = ", ".join(available_themes())
            raise ThemeError(f"unknown style '{source}' (built-in styles: {known})")
        text = resource.read_text(encoding="utf-8")
    return parse_theme(text)


def parse_theme(text: str) -> Theme:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ThemeError(f"invalid TOML: {exc}") from exc
    return _ThemeParser(data).parse()


class _ThemeParser:
    """Turns the TOML document into style records, reporting errors by key path."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = data

    def parse(self) -> Theme:
        head = self._table(self._data, "theme")
        fonts = self._fonts(self._table(self._data, "fonts"))
        label_color = fonts[TextRole.LABEL].color
        nodes = self._keyed(
            self._table(self._data, "categories"),
            "categories",
            OpCategory,
            lambda t, p: self._node(t, p, label_color),
        )
        edges = self._keyed(self._table(self._data, "edges"), "edges", EdgeKind, self._edge)
        return Theme(
            name=self._str(head, "name", "theme"),
            description=str(head.get("description", "")),
            background=self._color(head, "background", "theme"),
            fonts=fonts,
            nodes=nodes,
            edges=edges,
            group=self._group(self._table(self._data, "group"), "group"),
            metrics=self._metrics(self._data.get("metrics", {}), "metrics"),
            layout=self._layout(self._data.get("layout", {}), "layout"),
            boxes=self._boxes(self._data.get("boxes", {}), "boxes"),
        )

    # ------------------------------------------------------------------ sections

    def _fonts(self, table: Mapping[str, Any]) -> dict[TextRole, Font]:
        families = {
            name: self._str_list(table.get("families", {}), name, "fonts.families")
            for name in table.get("families", {})
        }
        roles = {k: v for k, v in table.items() if k != "families"}

        def font(t: Mapping[str, Any], path: str) -> Font:
            family = self._str(t, "family", path)
            if family not in families:
                raise ThemeError(f"{path}.family: unknown family '{family}'")
            return Font(
                family=tuple(families[family]),
                size=self._number(t, "size", path),
                color=self._color(t, "color", path),
                weight=int(t.get("weight", 400)),
                italic=bool(t.get("italic", False)),
                caps=bool(t.get("caps", False)),
            )

        return self._keyed(roles, "fonts", TextRole, font)

    def _node(self, t: Mapping[str, Any], path: str, default_text: Color) -> NodeStyle:
        return NodeStyle(
            name=self._str(t, "name", path),
            shape=self._enum(t, "shape", path, Shape),
            fill=self._color(t, "fill", path),
            stroke=self._color(t, "stroke", path),
            text=self._color(t, "text", path) if "text" in t else default_text,
            dash=self._dash(t, path),
            opacity=self._fraction(t, "opacity", path),
            texture=self._enum(t, "texture", path, Texture) if "texture" in t else None,
        )

    def _edge(self, t: Mapping[str, Any], path: str) -> EdgeStyle:
        return EdgeStyle(
            name=self._str(t, "name", path),
            color=self._color(t, "color", path),
            width=self._number(t, "width", path),
            arrow=self._enum(t, "arrow", path, ArrowHead) if "arrow" in t else ArrowHead.FILLED,
            dash=self._dash(t, path),
            start=self._enum(t, "start", path, ArrowHead) if "start" in t else ArrowHead.NONE,
        )

    def _group(self, t: Mapping[str, Any], path: str) -> GroupStyle:
        return GroupStyle(
            fill=self._color(t, "fill", path),
            stroke=self._color(t, "stroke", path),
            width=self._number(t, "width", path),
            corner_radius=self._number(t, "corner_radius", path),
            padding=self._number(t, "padding", path),
            dash=self._dash(t, path),
            fill_opacity=self._fraction(t, "fill_opacity", path),
            badge_fill=self._color(t, "badge_fill", path)
            if "badge_fill" in t
            else Color(255, 255, 255),
        )

    def _metrics(self, t: Mapping[str, Any], path: str) -> Metrics:
        known = Metrics.__dataclass_fields__
        unknown = sorted(set(t) - set(known))
        if unknown:
            raise ThemeError(f"{path}: unknown keys {unknown}")
        return Metrics(**{k: self._number(t, k, path) for k in t})

    def _boxes(self, t: Mapping[str, Any], path: str) -> BoxGeometry:
        if not isinstance(t, Mapping):
            raise ThemeError(f"[{path}] must be a table")
        known = {"text"} | set(BoxGeometry.__dataclass_fields__) - {"text_lr", "text_tb"}
        unknown = sorted(set(t) - known)
        if unknown:
            raise ThemeError(f"{path}: unknown keys {unknown}; known: {sorted(known)}")
        values: dict[str, Any] = {}
        for key in t:
            if key == "text":  # one arrangement, or one per flow direction: { TB = …, LR = … }
                text = t[key] if isinstance(t[key], Mapping) else {"TB": t[key], "LR": t[key]}
                if set(text) - {"TB", "LR"}:
                    raise ThemeError(f"{path}.text: use one arrangement or {{ TB = …, LR = … }}")
                for direction in text:
                    arrangement = self._enum(text, direction, f"{path}.text", TextLayout)
                    values[f"text_{direction.lower()}"] = arrangement
            elif key == "uniform_width":
                if not isinstance(t[key], bool):
                    raise ThemeError(f"{path}.{key}: expected true or false")
                values[key] = t[key]
            else:
                values[key] = self._number(t, key, path)
        return BoxGeometry(**values)

    @staticmethod
    def _layout(t: Mapping[str, Any], path: str) -> dict[str, object]:
        """Layout preferences of a style (spacing, direction…). Their names are checked by the
        layout engine, which owns them; here only the value types are."""
        if not isinstance(t, Mapping):
            raise ThemeError(f"[{path}] must be a table")
        for key, value in t.items():
            if not isinstance(value, bool | int | float | str):
                raise ThemeError(f"{path}.{key}: expected a number, string or true/false")
        return dict(t)

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _keyed(table, path, enum_type, build):
        out = {}
        for key, value in table.items():
            try:
                member = enum_type(key)
            except ValueError as exc:
                valid = ", ".join(m.value for m in enum_type)
                known = str(exc) if enum_type is OpCategory else f"expected one of: {valid}"
                raise ThemeError(f"{path}.{key}: unknown key ({known})") from None
            if not isinstance(value, Mapping):
                raise ThemeError(f"{path}.{key}: expected a table")
            out[member] = build(value, f"{path}.{key}")
        return out

    @staticmethod
    def _table(t: Mapping[str, Any], key: str) -> Mapping[str, Any]:
        value = t.get(key)
        if not isinstance(value, Mapping):
            raise ThemeError(f"missing table [{key}]")
        return value

    @staticmethod
    def _str(t: Mapping[str, Any], key: str, path: str) -> str:
        value = t.get(key)
        if not isinstance(value, str) or not value:
            raise ThemeError(f"{path}.{key}: expected a non-empty string")
        return value

    @staticmethod
    def _str_list(t: Mapping[str, Any], key: str, path: str) -> list[str]:
        value = t.get(key)
        if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
            raise ThemeError(f"{path}.{key}: expected a non-empty list of strings")
        return value

    @staticmethod
    def _number(t: Mapping[str, Any], key: str, path: str) -> float:
        value = t.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ThemeError(f"{path}.{key}: expected a number")
        return float(value)

    @staticmethod
    def _color(t: Mapping[str, Any], key: str, path: str) -> Color:
        try:
            return Color.from_hex(t.get(key))
        except ValueError as exc:
            raise ThemeError(f"{path}.{key}: {exc}") from None

    @staticmethod
    def _enum(t: Mapping[str, Any], key: str, path: str, enum_type):
        try:
            return enum_type(t.get(key))
        except ValueError:
            valid = ", ".join(m.value for m in enum_type)
            raise ThemeError(f"{path}.{key}: expected one of: {valid}") from None

    @staticmethod
    def _fraction(t: Mapping[str, Any], key: str, path: str) -> float:
        value = t.get(key, 1.0)
        if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
            raise ThemeError(f"{path}.{key}: expected a number from 0 to 1")
        return float(value)

    @staticmethod
    def _dash(t: Mapping[str, Any], path: str) -> tuple[float, ...]:
        value = t.get("dash", [])
        if not isinstance(value, list) or not all(
            isinstance(v, int | float) and not isinstance(v, bool) and v > 0 for v in value
        ):
            raise ThemeError(f"{path}.dash: expected a list of positive numbers")
        return tuple(float(v) for v in value)
