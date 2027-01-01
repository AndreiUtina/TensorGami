# ADR-0002: One framework-neutral graph IR

Status: Accepted · 2026-10-09

## Context

Between "what the model computes" and "what the figure shows" sit several transformations:
collapsing hierarchy (FR4), folding trivial ops and repeats (FR6), and choosing views
(FR8). They need a representation that is independent of PyTorch (ADR-0001) and rich enough
for every target family: CNN, LSTM, cGAN, VAE, ConvLSTM and Transformer (FR9). The capture
spike (ADR-0003) showed what a trace actually contains: operations in execution order,
their module path, the producing operation of every input tensor, and output shapes.

## Decision

`tensorgami.ir` holds an immutable directed graph:

- **`Node`**: id, `op` (e.g. `Conv2d`, `add`), `category: OpCategory`, `label`, `params`
  (selected hyper-parameters such as kernel size or channels), `module_path`, `call_index`
  (which invocation of a module this was; it separates the time steps of a recurrent cell),
  and the shapes of its outputs and what their numbers are (`output_types`: decimals, whole
  numbers, truth values or complex numbers).
- **`Edge`**: source node and output index → target node and input index, the tensor shape,
  and `kind: EdgeKind` (data, state, stochastic, training, tied).
- **`Group`**: a node of the module tree (path, type name, label, category override) with
  child groups and member nodes. This is the hierarchy that levels of detail collapse.
- **`Repeat`**: a group recognised as N repetitions of the same structure, either sequential
  layers or the time steps of a recurrent cell. Once folded, the group that stays carries the
  `count`, how the N work together (`repeat: RepeatKind`), and the ids of all it stands for.
- **Graph inputs and outputs** are explicit nodes (category `io`).

Rules:

- Edges come only from real data flow. *Shape-only* dependencies (`zeros_like`,
  `new_zeros`, `randn_like`, `empty_like`, `ones_like`, `full_like`) create a source node,
  not an edge; random sources get category `stochastic`. (The spike showed that without this
  rule the VAE's noise looks as if it were computed from μ.)
- Parameters and buffers are attributes of a node, not separate inputs.
- Validation: unique ids, no dangling edges, acyclic data flow, and every node in exactly
  one group.
- JSON serialisation with a schema version, for test fixtures and caching.

*What counts as a copy (2026-12-30):* blocks fold into one frame ×N when their sub-modules,
operations, shapes, settings and inner wiring (in argument order) are equal. Only dropout
rates, other decimal numbers (they may follow the depth) and the names of weights may differ,
and the folded box then leaves them out: it says only what holds for every copy.

One frame must also be able to show how the copies are wired. All copies have the same inputs,
and a later one takes each of them from the copy before it or from where the first copy takes
it (a mask for every layer). An output leaves from the last copy, or from every copy to a box of
its own, all of one kind (the long skips of a U-ViT). Where that fails, a new frame begins; a
stack inside a time step is cut at the same copies in every step.

A count is never lost on the way: a stage counts the layers of every copy, and a block folded
×N keeps its frame inside a U.

*Loops in the code (2026-12-31):* a loop in `forward` leaves no module that could fold, only the same
boxes again and again. `FoldLoops` looks for such runs, and their wiring says what they are:

| `RepeatKind` | Its passes | Badge |
|---|---|---|
| `PARALLEL` | read nothing of each other: experts, attention heads | ×8, on a pile of cards |
| `LAYERS` | each reads the one before, with weights of its own | ×4 |
| `TIME` | the same, with the same weights again: a solver, a decoder | ×4 steps |

The first pass stands for all if it can show how they are wired:

- Every pass reads the same: its own boxes, the pass before it, and the same tensors from outside,
  or each a part of its own, in order (the steps of a sequence).
- What goes from pass to pass is seen where it enters the frame and where it leaves. A `state` edge
  leads back from the end to the start if it does not do both (a state that begins at zero), or if
  every pass reads the tensor that it begins with: `h = f(h) + x`, where `h` starts from `x`, would
  look like `x + f(x)` otherwise. The edge stays, as a loop on the box, when the module is closed.
- Side by side, one box takes the results of all, or each has an output of its own. A chain of sums
  or of writes into one tensor (`total += expert(x)`) counts as one such box, from the first result
  to the last. What is added before or after them has a box of its own.
- One after another, nothing outside reads a layer in the middle. The results of all steps may go to
  one box (the words of a decoder); what a step hands to the next then has its edge back. And this
  box takes nothing that only the last step gives: it would look as if every step gave it.
- The passes run modules of the same name but for its numbers (`experts.0`, `experts.1`), so that
  `mu` and `logvar` stay two layers.
- Folding saves at least four boxes: three equal layers in a row are easier to read as three.

How many rows an operation picks by a mask depends on the input (the tokens for one expert), so
copies may differ in that size. It is unknown in the box that stays (`None`, drawn as `?`).

The frame around such a pass is a group of type `LOOP`. It has no name, and it is no level of the
hierarchy: `level="depth 1"` closes the modules inside it, too. Edges remember in `through` which
operations were left out along them (a slice, a transpose), because copies that differ there are no
copies.

`tests/fold_checks.py` states what a true fold is a second time, independently of the code that
folds. The tests ask it about the test networks and about loops made up at random.

*What is no layer (2026-12-31):* a trace has every operation in `forward`. Drawn as boxes, most of
them look like layers and are none. The layer level makes this of them:

| In the trace | In the figure |
|---|---|
| a module of the user's own with no layer inside (an `RMSNorm`, a rotary embedding) | one box with its name |
| arithmetic on one tensor, or that reduces up to three | one box with its formula: `x / √mean(x²)`, `sum(x·y)` |
| a sum of several tensors, some of them scaled | one `+` with a note: `x + 0.1·y` |
| one step after a layer | a part of the layer's second line: `8→8, × scale` |
| work on an index or a mask, to choose entries or for a layer | nothing; the wire goes past it |
| what is made of constants alone (a causal mask) | nothing, or a number in a formula |
| an entry of a table of the model, `table[ids]` | an embedding with the name of the table |
| a change of type | nothing, unless it changes the numbers: `trunc(x)`, `x ≠ 0` |

- **A formula is right, or it is not there.** It is kept as nested tuples in `params["formula"]`
  (`("div", ("input", 0), 2)`), so that copies can be compared and the notation stays in one place
  (`ir/formula.py`). Where the trace does not say enough, the operations keep their boxes. A formula
  that would be too long to read gives way to "8 operations" and the functions in them.
- **It hides no wiring.** A `+` of two tensors that come in is always drawn, because it may end a
  residual connection. So is every place where tensors meet in another way, such as a gate.
- **x is the oldest tensor.** A formula numbers its tensors in the order in which the boxes ran that
  made them, however the code is written; what a loop hands on comes first. So the scaled tensor in
  `x + 0.1·y` is the branch, and a `−` that takes the older from the newer has the note `y − x`.
- **Runs are joined last**, after copies are folded. One run then stands for all, and a number that
  differs between them is written `c`.
- **An index is told from data** by its type and by its place among the operands: in
  `(ids + 1)[mask]` the mask is hidden and the `+ 1` is not. `params["operands"]` notes the weights
  and constants that no edge brings, in order, and `params["run"]` the operations that a box stands
  for.

Two checks in the tests share no code with all this. `tests/figure_checks.py` compares the boxes and
wires of a figure with the whole trace, and `tests/formula_reader.py` computes the outputs of a
network from nothing but the texts in its figure. Both run on programs made up at random, too.

## Alternatives considered

- **networkx graphs.** They are flexible, but untyped (attributes are free-form dicts), add a
  runtime dependency, and invariants would be checked by convention only.
- **Use `torch.fx.Graph` as the IR.** It is PyTorch-specific and cannot represent traces fx
  fails on (see ADR-0003).
- **Find the loops in the model's source code.** It would have to follow every call into other
  functions and libraries, and a loop in the code does not say that its passes do the same.
- **One box "arithmetic" for each run.** Easy to build, but the figure would not say what the
  network computes.
- **Draw the module tree only (no op-level graph).** This loses functional operations such
  as `x + y` (residuals), `torch.cat` and `split` (ConvLSTM gates), which carry the essential
  structure of most target models.

## Consequences

- Transforms are pure functions `Graph → Graph`, which are easy to test and compose.
- Recurrence is first-class: an unrolled trace (one cell called T times) can be shown
  unrolled or folded into a cell with a state self-loop and a delay marker.
- Importers for other frameworks (step 16) only need to emit this IR.
