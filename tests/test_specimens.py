"""The style specimens double as end-to-end and golden-file tests of the rendering stack."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from tensorgami.style import available_styles

DOCS = Path(__file__).parents[1] / "docs" / "style"


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_specimens", DOCS / "build_specimens.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = _load_builder()


@pytest.mark.parametrize("style", available_styles())
def test_committed_specimens_are_up_to_date(tmp_path, style):
    """Fails when a style changed but its specimens were not rebuilt."""
    from tensorgami.style import load_theme

    for path in builder.build(tmp_path, load_theme(style)):
        committed = builder.specimen_dir(style) / path.name
        assert committed.exists(), f"missing {committed}; run docs/style/build_specimens.py"
        assert committed.read_text(encoding="utf-8") == path.read_text(encoding="utf-8"), (
            f"{committed} is stale; run: uv run python docs/style/build_specimens.py"
        )
