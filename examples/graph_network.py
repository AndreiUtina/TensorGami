"""A graph network with a category of its own, "message passing", drawn by Tensorgami.

Tensorgami has a colour for convolutions, one for attention, and so on. If your field has layers
of another kind, add a category for them: one call gives it a colour in every style, another says
which operations belong to it. Nothing in Tensorgami changes::

    uv run python examples/graph_network.py           # open the figure in a window
    uv run python examples/graph_network.py figures/  # save PNG + SVG variants into figures/
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

import tensorgami as tg


class GraphLayer(nn.Module):
    """A layer of a graph isomorphism network (Xu et al. 2019): every atom sums up what its
    neighbours send, adds it to its own state, and two linear layers make the next state of it."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(width, 2 * width)
        self.linear2 = nn.Linear(2 * width, width)
        self.norm = nn.BatchNorm1d(width)

    def forward(self, atoms: torch.Tensor, bonds: torch.Tensor) -> torch.Tensor:
        source, target = bonds
        received = torch.zeros_like(atoms).index_add(0, target, atoms[source])
        return self.norm(self.linear2(self.linear1(atoms + received).relu())).relu()


class MoleculeNetwork(nn.Module):
    """One number for each molecule, say its energy: an embedding for each element, four graph
    layers, and the mean over the atoms of a molecule."""

    def __init__(self, width: int = 64, layers: int = 4, elements: int = 119) -> None:
        super().__init__()
        self.embedding = nn.Embedding(elements, width)
        self.layers = nn.ModuleList(GraphLayer(width) for _ in range(layers))
        self.head = nn.Linear(width, 1)

    def forward(
        self, elements: torch.Tensor, bonds: torch.Tensor, molecule: torch.Tensor
    ) -> torch.Tensor:
        atoms = self.embedding(elements)
        for layer in self.layers:
            atoms = layer(atoms, bonds)
        molecules = torch.zeros(int(molecule.max()) + 1, atoms.shape[1])
        where = molecule[:, None].expand_as(atoms)
        mean = molecules.scatter_reduce(0, where, atoms, "mean", include_self=False)
        return self.head(mean)


def two_molecules() -> dict[str, torch.Tensor]:
    """Ethanol and acetic acid without their hydrogen atoms: the element of each atom, the two
    ends of each bond, both ways, and the molecule that each atom belongs to."""
    bonds = torch.tensor([[0, 1, 3, 4, 4], [1, 2, 4, 5, 6]])
    return {
        "elements": torch.tensor([6, 6, 8, 6, 6, 8, 8]),
        "bonds": torch.cat([bonds, bonds.flip(0)], dim=1),
        "molecule": torch.tensor([0, 0, 0, 1, 1, 1, 1]),
    }


def draw(*, open_layers: bool = True, **options: object) -> tg.Figure:
    """The network on two molecules; ``options`` go to ``tg.draw``. ``open_layers=False`` draws
    each graph layer as one box of the new category."""
    tg.register_category("message passing", color="#0dcfff")
    # for this figure alone; tg.register_operation("index_add", category=...) is for all
    operation = "index_add" if open_layers else GraphLayer
    messages = {operation: {"category": "message passing"}}
    return tg.draw(MoleculeNetwork(), two_molecules(), overrides=messages, **options)


def main(argv: list[str]) -> None:
    """Without arguments: open the figure in a window. With a folder: save a few variants there
    as PNG (300 dpi) and SVG."""
    if not argv:
        draw().show()
        return
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    variants = {
        "graph-network": {},
        "graph-network-layers": {"open_layers": False},
        "graph-network-etching": {"style": "etching"},
    }
    for name, options in variants.items():
        fig = draw(**options)
        fig.save(out / f"{name}.png", dpi=300)
        fig.save(out / f"{name}.svg")
        print(f"wrote {out / name}.png and .svg — {fig!r}")


if __name__ == "__main__":
    main(sys.argv[1:])
