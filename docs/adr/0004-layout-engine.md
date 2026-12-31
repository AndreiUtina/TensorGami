# ADR-0004: Pure-Python layered layout plus specialised layouts

Status: Accepted · 2026-10-09

## Context

The layout turns an IR graph (after transforms) into a `Scene` with positioned nodes and
routed edges. The style baseline fixes the conventions: main flow left → right with
orthogonal edges, deep stacks top → bottom, time on the x-axis for unrolled recurrence,
U-shapes for encoder/decoder models, and frames with `×N` badges. After collapsing to L2
(FR4, FR6), typical graphs have tens to a few hundred nodes. Installation must not require
system packages (NFR1).

## Decision

Implement layout in pure Python behind a `LayoutEngine` protocol (`Graph → Scene`):

1. **Layered (Sugiyama) layout** as the general engine:
   - rank assignment along the flow direction;
   - crossing minimisation (barycentre heuristic with a few sweeps);
   - coordinate assignment on the 8 px grid;
   - orthogonal edge routing, with residual edges in a side lane;
   - groups laid out recursively as frames.
2. **Specialised layouts** for shapes the general engine draws poorly:
   - linear chain with row wrapping;
   - vertical stack;
   - unrolled time × depth grid;
   - U-shape for skip-connected encoder/decoders.
3. A **view** picks the engine. The layered layout is the fallback.

*Implemented (step 11):* the specialised layouts are **block layouts** inside the layered
engine, registered by group type (`BLOCK_LAYOUTS`): a transform gathers the nodes into a group
of that type (`unrolled`: the time × layer grid, 11a; `u-shape`: the U, 11b) and the layered
engine places the group as one block, so the rest of the model is laid out around it.

*Row wrapping (2026-10-13, revised 2026-12-31):* every level of the recursion, not only the top,
wraps into rows when it is longer than its room, so a frame too wide for the page folds inside
(AlexNet's `features`, a ResNet stage). Rows read like lines of text.

- **Room.** The layout around a frame says how much it has: `wrap_width` for the figure, for a
  frame in it that less its padding, less the gutters beside the rows, and less the pills and
  merge circles that share its row. The frames in a row of a U share what its boxes leave.
- **Row ends.** A row ends where a single tensor goes on. So a residual block, with its skip
  alongside, stays whole if it fits in a row. A longer stretch without such a place (a skip along
  the whole network, an encoder's output that every decoder layer reads) ends its rows wherever
  few tensors are in flight and no row stays half empty.
- **Wires.** A tensor for another row leaves down the gap after its box, runs between the rows,
  past any others on their left, and comes in from above. Only within its row does it have lanes
  between the boxes, so a row is never higher for a tensor that only passes it.
- **Limits.** A row may be 15 % longer where that saves another one, and 25 % where a pill would
  otherwise stand alone. The levels of a U stay on one line each, so a U more than 1.8 times as
  long as a row is drawn as rows instead.

Not chosen: rows that end only where a single tensor goes on (the first version). One long skip
turned wrapping off, and DenseNet-121 was 25,000 px wide.

Top → bottom, the same rule with `wrap_height` makes columns side by side; a row or
column shorter than the longest is centred, so the wire into it comes back to the middle.

*Side inputs (2026-10-15):* an edge into a module partway along it, from another module that
is independent of the module's main input (the Transformer's encoder output into each decoder
layer's second attention), does not order the two: the module may share its rank with the
source, both start level, and the edge enters from the side, level with its target, along the
gap between them. Edges from pure sources, from loose tensors and from upstream of the main
input (residual skips) keep the usual rules.

*Tracks (2026-12-31):* wires run along the flow at the height of the boxes they join, and turn in
**channels**: the gap after a column, the space between two rows, the gutters beside them. In a
channel every tensor has a **track**, a line of its own, 8 px from the next. A tensor with several
targets is one trunk with branches; tensors that all end at one box, and nowhere else, share a
bus. The tracks are ordered so that no two level parts run on one line, then so that few wires
cross; where two wires change places, one of them changes tracks half-way (`layout/tracks.py`).

- The layouts (layered, U, grid) only say which channels an edge passes, its *course*. They size
  the gaps once the number of tracks is known.
- The outputs of a box leave it side by side, and what a loop feeds back takes a course of its own.
- Once all wires are drawn, each shape goes to the free place nearest its usual one
  (`layout/label_places.py`). Training arrows run around the finished figure
  (`layout/training.py`). They look for simple ways only; where there is none, an arrow may still
  pass through a box (in 4 of 400 random systems of several models).

- Behind a box or frame that stands for copies side by side there are cards: one for two copies, two
  for more, each 5 px further to the right and down (`render/cards.py`). They belong to its size, so
  nothing else comes near them. A wire that leaves the box starts at the last card.

Not chosen: a general router that searches a path for every wire. It would find those last ways,
but wires with the same job could take different forms, and a small change of the network could
redraw wires far away from it.

`tests/layout_checks.py` states these rules. The tests check them in the gallery, in the test
networks, and in networks made up at random (`tests/random_networks.py`), which are there for what
nobody thought of.

All engines are deterministic: ties are broken by execution order, never by hash or set
order.

## Alternatives considered

- **Graphviz `dot`** (used by torchview, torchviz, Keras `plot_model`). Its layouts are good,
  but it needs a system binary, its output is hard to restyle to our conventions, and its
  results shift between versions.
- **ELK (Eclipse Layout Kernel)**. It is excellent for layered, orthogonal layouts, but runs
  on Java or JavaScript, so it would need a runtime bridge.
- **networkx / grandalf**. networkx has no layered layout with orthogonal routing.
  grandalf (pure-Python Sugiyama) is small but unmaintained, and does not support groups or
  ports.

## Consequences

- No system dependencies, and layouts tuned exactly to the style baseline.
- Layout quality depends on our implementation. Tests check invariants (no overlaps, edges
  monotone in flow direction, groups contain their members, determinism) instead of exact
  coordinates.
- Hand-positioned scenes (the specimens) keep working, because layout only produces scenes.
