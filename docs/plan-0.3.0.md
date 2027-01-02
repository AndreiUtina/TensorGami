# Plan for 0.3.0: ten improvements

From the audit of Tensorgami 0.2.0 on 2026-12-30. Each improvement is one commit package: a
single commit with the code, its tests, the docs and a changelog entry, and the gallery rebuilt
if drawings change. The full test suite and ruff pass before every commit.

Status: ✅ done · 🔶 waiting on user · ⬜ not started (as in the [roadmap](../roadmap.md))

| # | Improvement | Goal | Size | Status |
|---|---|---|---|---|
| 1 | [Fold only true copies](#1-fold-only-true-copies) | complex and unusual networks | S | ✅ |
| 2 | [One track per tensor](#2-one-track-per-tensor) | visual quality, complex networks | L | ✅ |
| 3 | [Fit any network on the page](#3-fit-any-network-on-the-page) | complex networks, visual quality | L | ✅ |
| 4 | [Fold parallel branches and loops](#4-fold-parallel-branches-and-loops) | complex networks | M | ✅ |
| 5 | [Hide the bookkeeping](#5-hide-the-bookkeeping) | complex and unusual networks | L | ✅ |
| 6 | [Open the vocabulary](#6-open-the-vocabulary) | unusual networks | M | ✅ |
| 7 | [Shared weights, 1-D and 3-D volumes](#7-shared-weights-1-d-and-3-d-volumes) | unusual networks | M | ⬜ |
| 8 | [Sharper drawing](#8-sharper-drawing) | visual quality | M | ⬜ |
| 9 | [Plot style](#9-plot-style) | plots | M | ⬜ |
| 10 | [Plot backend](#10-plot-backend) | plots | M | ⬜ |

**Order.** 1 comes first because it fixes figures that are wrong. 3 builds on 2, and 10 on 9.
9 and 10 are independent of the rest, so they can be done at any point. 2, 3 and 8 change
existing gallery figures, so each gets before/after pictures to approve before its commit.

## What the audit found

The test suite is healthy (944 passed, 2 skipped). The audit also drew 32 figures of 30 networks
that are not in the gallery: 8 from torchvision, 6 from Hugging Face and 16 written for it (graph,
flow, diffusion, mixture-of-experts, operator-learning and others). Below, these are the **test
networks**. Since package 1 they are in the repository (`tests/models/zoo.py`), so every "done
when" can be measured again. CI has neither torchvision nor Hugging Face's transformers and
skips those 14.

- **Tracing is solid.** Of 12 unusual features tried (checkpointing, `vmap`, custom autograd
  functions, sparse and complex tensors…), 10 are drawn correctly.
- **Folding is not.** It crashes on two test networks, and merges layers that differ.
- **Wiring and page fit break down on large networks.** Wires of different tensors overlap, and two
  figures are over 10,000 px wide.

## The packages

### 1. Fold only true copies

- **Before:** EfficientNet-B0 and MobileNetV3-small crashed. Layers with different settings were
  drawn as copies: a 1×1 convolution followed by a 3×3 depthwise one became "Conv 1×1 ×2", and
  dilations 1, 2, 4, 8 became "Conv 3×3 ×4".
- **Change:** compare the layers' settings as well as their shapes (except dropout rates and other
  decimal numbers, which often follow the depth); fold nested repeats from the outside in; show
  dilation in the label.
- **Found on the way, and fixed too:**
  - A frame ×N hid how its copies are wired: a head on the second of four layers seemed to read the
    last one, and a mask for the first layer seemed to go to all. A new frame now begins there.
  - Slices and axes were not recorded, so attention over rows and then columns looked like copies.
  - Counts got lost. A U-Net with two equal blocks per level showed one and no ×2, the ×3 of Mamba
    was gone, and stages counted a repeated block once.
- **Files:** `transforms/` (`repeats.py`, `levels.py`, `ushape.py`), `layout/` (`labels.py`,
  `layered.py`, `ushape.py`), `importers/torch/`
- **Result:** all 32 figures draw, and each folds exactly what repeats. One gallery figure changes,
  because it was wrong: a stage of the small CNN has 10 layers, not 5.
- **Commit:** `fold only true copies, nested repeats included`

### 2. One track per tensor

- **Before:** wires of different tensors could share one vertical line. In the graph network's
  figure this made the two inputs look swapped. In four test networks (diffusion U-Net,
  DenseNet-121, T5, Mixtral) a wire ran through a box, and in 17 of the 35 default gallery figures
  one ran within 8 px of the image border. In vertical and `origami` U-Nets, shape labels covered
  box names.
- **Change:** each tensor gets its own track between two columns or rows, the gap widens to hold
  them, and wires keep clear of boxes and of the border. Shapes look for a free place beside their
  wire.
- **Found on the way, and fixed too:**
  - DenseNet's dense blocks were taken for a U with 13 levels, and RealNVP's coupling layers for
    one, too. A diffusion U-Net lost the frames of its residual blocks, and its time step became a
    part of the encoder.
  - Several outputs of one box all left it at the same point.
  - The state that a loop feeds back, and the arrows from a loss, could run through boxes: the
    first in 260 of 600 random loops.
  - The stage level could stop with an error (since package 1) when only one of several equal
    blocks hands out a tensor from inside.
- **Files:** new `layout/tracks.py`, `layout/label_places.py` and `layout/training.py`; the layouts
  (`layered.py`, `ushape.py`, `unrolled.py`), `transforms/ushape.py`, `transforms/base.py`,
  `scene.py`, `render/`
- **Result:** none of these flaws is left in the gallery, the classics and the test networks, in
  both directions and in `origami` (379 layouts). New rules in `tests/layout_checks.py` keep it that
  way, also for networks made up at random. In the default gallery 27 of 35 figures change: in 4 of
  them boxes move, in the others only wires, shapes or the margin.
- **Commit:** `give each tensor its own wire track`

### 3. Fit any network on the page

- **Before:** a row could only end where a single wire continues, so one long skip connection
  turned wrapping off. 12 of the 32 figures were wider than 2,000 px (DenseNet-121: 25,724 px). In
  the six tried at `width="7in"`, the text was 0.8–2.0 pt; our own minimum for print is 7 pt.
- **Change:** rows can end anywhere, and the tensors in flight continue side by side into the next
  row. A residual block still stays whole if it fits in a row. A new `level="auto"` closes modules,
  innermost first, until the text is readable; it may also turn the figure, or draw a U in rows.
- **Found on the way, and fixed too:**
  - Frames inside frames did not count what stands beside them, and the residual blocks in a U never
    wrapped, so both could get wider than the page.
  - `width=` and `fit=` missed larger text. Over 77 figures (gallery, classics, test networks), box
    names now have 7.5 pt instead of 6.5 pt on average at 7 in, and 6.0 instead of 4.4 pt at 3.5 in.
  - The levels between "stages" and "layers" had no name. Now `level="depth 3"` draws one, and
    `fig.level` says what `"auto"` chose.
  - The patch behind a shape could hide a piece of another tensor's wire, which then seemed to have
    that shape. The search for its place now counts the patch, not only the text.
- **Files:** `layout/` (`layered.py`, `tracks.py`, `ushape.py`, `label_places.py`), `views/block.py`,
  `transforms/levels.py`, `api/` (`fit.py`, `draw.py`, `figure.py`)
- **Result:** no test network is wider than 1,433 px. `width="7in", level="auto"` gives at least 7 pt
  text on 28 of the 30. The other two have no modules to close: NeRF (4.2 pt) waits for package 5,
  the neural ODE (6.0 pt) for package 4. In the gallery four figures change: the layers of the cGAN
  (default and etching), the AlexNet slide in `origami-extended` and the VAE in `origami`.
- **Commit:** `fit any network on the page`

### 4. Fold parallel branches and loops

- **Before:** only modules that follow one another were folded. A mixture of experts was drawn as 8
  identical frames, and a loop over two module lists (as in the Fourier neural operator, FNO) was
  drawn in full.
- **Change:** what a loop in `forward` repeats is drawn once, though no module encloses it. Copies
  side by side become a pile of cards, "×8"; layers one after another a frame, "×4"; steps that run
  the same layers again a frame, "×4 steps". A green arrow back shows what goes from pass to pass
  where the frame alone does not.
- **Found on the way, and fixed too:**
  - An `nn.GRUCell` or `nn.LSTMCell` in a loop with other layers (a decoder that reads its own last
    word) stopped with an error.
  - A stack whose layers all add what the first one reads (GCNII) looked like a plain residual
    stack.
  - A skip connection that starts before a dropout was drawn from behind it.
  - The unrolled view of 30 steps showed 4 of them, but the layers behind all 30.
  - Masks and checks whose result nothing needs were drawn. (This was planned for package 5.)
  - A shape could hide another tensor's wire where that crossed a straight one, and a badge the title
    of the frame around it.
- **Files:** new `transforms/loops.py` and `render/cards.py`; `ir/model.py`, `transforms/`
  (`base.py`, `repeats.py`, `cleanup.py`, `collapse.py`, `levels.py`, `unroll.py`), `layout/`
  (`layered.py`, `label_places.py`), `views/block.py`, `api/animation.py`,
  `importers/torch/recorder.py`
- **Result:** the mixture of experts shows one expert ×8 (24 → 10 boxes), FNO one block ×4 (32 → 11)
  and the neural ODE one step ×4 (82 → 22). Mixtral folds as well (285 → 44): the number of tokens may
  differ from expert to expert. With `width="7in", level="auto"` all 30 test networks now have at
  least 7 pt text, also NeRF, which was to wait for package 5. The gallery gains the mixture of
  experts and FNO; in 12 of its 144 drawings a badge, a shape, a box or a wire changes a little. That
  a folded loop is true to the network is checked pass by pass (`tests/fold_checks.py`), also on loops
  made up at random.
- **Commit:** `fold parallel branches and loops`

### 5. Hide the bookkeeping

- **Before:** shape, mask and position arithmetic was drawn like layers. "Other operation" made up 8
  of 27 boxes in NeRF, 11 of 29 in LLaMA and 17 of 44 in Mixtral. A custom RMSNorm appeared as `pow`,
  `mean`, `rsqrt`, and a sparse mixture showed how it finds the tokens for each expert (`eq`,
  `nonzero`, `getitem`).
- **Change:** a run of arithmetic is one box that says what it computes, such as `x / √mean(x²)`. A
  module of the user's own without layers is one box with its name. Masks, indices and constants take
  no boxes: the wires lead past them. `level="operators"` still shows everything. What a model takes
  or returns inside a data class, a distribution or another object has its boxes.
- **Found on the way, and fixed too:**
  - The order of the operands was not recorded: `1 − x` was labelled `− 1`, and `2 ** x` like `x ** 2`.
  - Some operations were not drawn at all: a lookup in a table of the model (`self.table[ids]`), a
    conversion that rounds (`x.to(torch.int)`), an activation after a crop.
  - Every other entry, `x[:, :, ::2]`, was called a crop, and `x.expand_as(y)` had a wire from `y`.
  - In PNG and PDF, a symbol that the font does not have came out as `¤` in a label with an index.
- **Files:** new `ir/formula.py`, `transforms/arithmetic.py`, `transforms/bookkeeping.py` and
  `importers/torch/nested.py`; `ir/`, `importers/torch/`, `transforms/` (mostly `cleanup.py`,
  `levels.py`, `loops.py`), `layout/` (`labels.py`, `layered.py`), `render/mpl.py`
- **Result:** the test networks have 29 "Other operation" boxes instead of 104, and 1,340 boxes
  instead of 1,448: LLaMA 15 instead of 29, Mixtral 23 instead of 44, CLIP 42 instead of 59. Two
  networks are left with more than 20 % (it was 8), the graph network and FNO; package 6 gives their
  operations names. In the gallery, the VAE, the VAE with its losses and the mixture of experts change
  in every style. Two checks that share no code with the rest keep the figures true: one compares
  boxes and wires with the whole trace, the other computes a network's outputs from nothing but the
  texts in its figure. Both also run on programs made up at random.
- **Commit:** `hide bookkeeping operations`

### 6. Open the vocabulary

- **Before:** `overrides` worked for modules only, although the warning about unknown operations
  recommended it for functions too. New categories were rejected, FFT and graph operations had no
  name of their own, and a TorchScript submodule stopped the drawing with an error. Entries that the
  data picks were called `getitem`, as in the code, and `max` over all points was no pooling.
- **Change:** `tg.register_category` adds a category with its colour and shape, for every style and
  the legend. `tg.register_operation` says what a function or a module is, and `overrides` says it for
  one figure; `"leaf": False` opens a module that would be one box. Functions go by what they do:
  "Select", "Aggregate | sum", "Max pooling", "FFT | 2D". A part that TorchScript compiled is one
  closed box, and `tg.draw(graph)` takes a graph built or edited by hand.
- **Found on the way, and fixed too:**
  - Models from `torch.compile` and `torch.export` could not be drawn.
  - Blocks that begin with their activation were drawn as if it came after the convolution.
  - What follows the last call of a layer that runs several times, such as a `tanh` after a loop
    over a cell, was not drawn.
  - Some folded loops said something else than the network computes: states that reach back two
    steps, `h − previous h`, two tensors that change places, sums that begin with a constant, results
    of two steps that one box treats differently, and loops inside loops.
  - Inner loops of a module that is itself called in a loop were drawn in full. Where a loop does
    nothing but call one layer, each write of a result (`out[:, t] = h`), and each `cat` to a tensor
    that grows, had a box of its own.
- **Files:** new `importers/overrides.py`, `importers/report.py`, `importers/torch/compiled.py`,
  `ir/names.py`, `style/categories.py`, `transforms/naming.py` and `transforms/writes.py`;
  `vocabulary.py`, `importers/torch/`, `ir/`, `style/`, `transforms/`, `api/draw.py`,
  [ADR-0009](adr/0009-open-vocabulary.md)
- **Result:** the graph network and FNO have no "Other operation" box, and the 30 test networks have 16
  of them instead of 29, among 1,339 boxes. `examples/graph_network.py` adds "message passing" in two
  calls. A layer called 10 times whose results are written into a tensor takes 2 boxes instead of 11. In
  the gallery, FNO changes in every style, and the graph network joins twice: as it is, and with its
  layers opened. A third check computes a network's outputs from the texts of a figure with folded
  loops, also loops in loops; it runs on 54,000 loops made up at random.
- **Commit:** `open the vocabulary to new operations and categories`

### 7. Shared weights, 1-D and 3-D volumes

- **Today:** tied embedding and output weights, or the two arms of a Siamese network, look
  independent, although the styles already define a "Shared weights" wire. `view="volume"` draws
  Conv1d and Conv3d networks as plain boxes.
- **Change:** the importer records which layers use the same weights, and the figure links them.
  Audio-like (1-D) and video-like (3-D) convolutions get volumes of their own.
- **Files:** `importers/torch/`, `transforms/volume.py`, `layout/volume.py`
- **Done when:** both kinds of sharing show in the figure and its legend, and a Conv1d and a Conv3d
  example join the gallery in volume view.
- **Commit:** `show shared weights and 1-d / 3-d volumes`

### 8. Sharper drawing

- **Today:** the patch behind a wire label touches 98 of 563 arrowheads in the default gallery
  (bounding-box estimate), keeps the page colour on a grey frame, and can hide a piece of a box's
  edge (in vertical figures under a bend, on slides between two rows) or of a frame's border. Wires
  turn at hard corners, and make a step of a few pixels where two neighbours differ in height (in 16
  of 75 figures). A tensor with several targets is painted once for each, so the way they share looks
  bolder. In vertical figures the wire into a frame often passes behind its title or its badge. Pill
  ends are true arcs in SVG but not in PNG and PDF. PDFs embed Type 3 fonts, which some paper
  submission systems reject. In a scaled sum, only a note beside the `+` says which of the wires has
  the scale.
- **Change:** patches match their frame, spare arrowheads and lie under the boxes; neighbours line
  up, so that the wire between them is straight; bends are rounded, by an amount each style sets; a
  tensor is painted once; a scale stands on its wire; PNG and PDF use true arcs; PDFs embed TrueType
  fonts.
- **Files:** `layout/layered.py`, `render/edges.py`, `render/mpl.py`, `render/svg.py`,
  `api/figure.py`, the style files
- **Done when:** no patch touches an arrowhead, no wire makes a step of less than 8 px, corners
  match in all three formats, and saved PDFs hold no Type 3 font. (Tried: the font setting works; a
  test PDF grew from 21 to 42 kB.)
- **Commit:** `sharper drawing and truetype pdfs`

### 9. Plot style

- **Today:** Tensorgami only draws networks, and its colours cannot be reused for lines as they are.
  In the default style, neighbouring ones look alike to colour-blind readers (as in matplotlib's own
  `tab10`), and the `colorblind` palette is too pale for lines.
- **Change:** a new `plots` component turns any Tensorgami style, variants included, into matplotlib
  settings: line colours, colour maps, fonts, grid and sizes. `tg.plots.use("default")` sets it for
  a session or script, `with tg.plots.style("etching"):` for one figure.
- **Files:** new `plots/`, `tests/test_architecture.py`, a decision record
- **Done when:** line, scatter, bar, histogram, error-bar and heatmap examples are in the gallery
  for every style, and a test checks the colours for colour-blind readers. (Found: seven of
  Tensorgami's hues that pass; one, `#ca8a04`, is just under 3:1 contrast on white and needs a small
  change.)
- **Commit:** `add plot style`

### 10. Plot backend

- **Today:** `retina` makes notebook plots sharper, not better looking.
- **Change:** one line, `%matplotlib tensorgami` or `%load_ext tensorgami`, and ordinary matplotlib
  code gives double-resolution images in the style of package 9. It adds what settings alone cannot,
  such as no grid over images and rounded bar ends. It only touches what is still at matplotlib's
  default, never data or axis limits.
- **Files:** `plots/backend.py`, `__init__.py`, an entry point in `pyproject.toml`
- **Done when:** a real notebook, run from start to end, shows the same image through either line,
  and `%load_ext` also works on matplotlib 3.7, the oldest version we support.
- **Trial:** a prototype loads both ways in IPython 8.31 with matplotlib 3.10, giving 1280 × 960
  images shown at 640 × 480, as `retina` does. Jupyter, VS Code and older versions are untested.
  `%matplotlib tensorgami` needs matplotlib 3.9 or later, and one reinstall of Tensorgami.
- **Commit:** `add plot backend`
