from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")  # tests never open windows

import pytest

from tensorgami import vocabulary
from tensorgami.importers import overrides
from tensorgami.style import Theme, categories, load_theme


@pytest.fixture(scope="session")
def theme() -> Theme:
    return load_theme("default")


@pytest.fixture(autouse=True)
def registered_for_one_test():
    """The categories and operations that a test registers are gone after it."""
    registries = vocabulary._REGISTERED, categories._LOOKS, overrides._REGISTERED
    before = [dict(registry) for registry in registries]
    yield
    for registry, entries in zip(registries, before, strict=True):
        registry.clear()
        registry.update(entries)
