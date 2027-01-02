"""Architecture fitness tests: the import rules of ADR-0001 and ADR-0006.

Every module under ``src/tensorgami`` belongs to a component (its first package level). A
component may only import the components listed in ``ALLOWED``. A new package must be added
here deliberately, which keeps the dependency direction visible in review.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).parents[1] / "src" / "tensorgami"

_PIPELINE = {
    "vocabulary",
    "activations",
    "style",
    "scene",
    "render",
    "ir",
    "importers",
    "transforms",
    "layout",
}

ALLOWED: dict[str, set[str]] = {
    "vocabulary": set(),
    "activations": set(),  # summaries of what a model produced: numpy only (step 14d)
    "style": {"vocabulary"},
    "scene": {"vocabulary", "style"},
    "render": {"vocabulary", "activations", "style", "scene"},
    "ir": {"vocabulary", "activations"},
    "importers": {"vocabulary", "activations", "ir"},
    "transforms": {"vocabulary", "ir"},
    "layout": {"vocabulary", "ir", "scene", "style", "render"},
    "views": _PIPELINE,
    "api": _PIPELINE | {"views"},
    "__init__": _PIPELINE | {"views", "api"},  # the package facade
}

# third-party packages restricted to one place (ADR-0006)
RESTRICTED = {
    "torch": {"importers", "api"},
    "matplotlib": {"render", "api"},
}


def _component(path: Path) -> str:
    rel = path.relative_to(SRC)
    return rel.parts[0].removesuffix(".py") if len(rel.parts) > 1 else rel.stem


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.append(node.module)
    return names


MODULES = sorted(SRC.rglob("*.py"))


def test_every_component_is_registered():
    unknown = {_component(p) for p in MODULES} - set(ALLOWED)
    assert not unknown, f"add {unknown} to ALLOWED in tests/test_architecture.py (ADR-0001)"


def _violations(path: Path, component: str) -> list[str]:
    found = []
    for name in _imports(path):
        parts = name.split(".")
        if parts[0] == "tensorgami" and len(parts) > 1:
            if parts[1] != component and parts[1] not in ALLOWED[component]:
                allowed = sorted(ALLOWED[component])
                found.append(f"{path} imports {name}; '{component}' may only import {allowed}")
        elif parts[0] in RESTRICTED and component not in RESTRICTED[parts[0]]:
            allowed = sorted(RESTRICTED[parts[0]])
            found.append(f"{path} imports {name}, only allowed in {allowed} (ADR-0006)")
    return found


def test_imports_respect_the_layering():
    found = [line for path in MODULES for line in _violations(path, _component(path))]
    assert not found, "\n".join(found)


def test_the_checker_detects_violations(tmp_path):
    """Guard against a silently broken checker."""
    bad = tmp_path / "bad.py"
    bad.write_text("import torch\nfrom tensorgami.render import svg\n", encoding="utf-8")
    assert len(_violations(bad, "ir")) == 2 and not _violations(bad, "api")
