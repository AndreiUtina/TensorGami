# ADR-0009: Operations and categories are added by registration

Status: Accepted · 2027-01-01 · extends ADR-0007 (`overrides`) and ADR-0008 (styles)

## Context

The 17 categories of operations cover the networks of the survey. A field with layers of another
kind, such as graph networks or Fourier operators, had to draw them as "Other operation" or edit
Tensorgami: `OpCategory` was a closed enumeration, and every style file had to describe each of
its members. `overrides` worked for modules only, although the warning about unknown operations
recommended it for functions too. And only a model could be drawn: a graph that was built or
edited by hand had no way into `tg.draw`.

## Decision

- **One call adds a category:** `tg.register_category("message passing", color="#0dcfff")`. It
  returns an `OpCategory` like the others. `OpCategory(name)` always gives the same object, and
  raises an error for a name that nobody registered; the error suggests a similar name, or this
  call. The 17 stay constants, and nobody can redefine them.
- **One colour does for every style.** A style file describes the categories that Tensorgami
  brings along. An added one is derived from them: the box that is usual in the style, a tint of
  the colour as light as the other fills, an outline as strong as the others. In `etching` it gets
  a texture that no other has (three are left); where a variant or palette has no colours, it has
  none. A style file may still describe an added category itself
  (`[categories."message passing"]`), and then that holds. Without `color=`, a category gets one
  of three colours that look like no other, in any style.
- **One call adds an operation:** `tg.register_operation(operation, category=…, label=…, leaf=…)`,
  for a module class or a function of PyTorch, given as such or by name (`torch.fft.rfft2`,
  `"fft.rfft2"`, `"rfft2"`). `overrides=` says the same for one figure. The more specific entry
  wins: the figure over the registry, a path over a class, a class over those it inherits from.
- **What the user marks is drawn.** An operation that has a name or a category from the user keeps
  its box where others like it are bookkeeping, and is no part of a formula. A module with an
  added category is one box, as an attention block is.
- **`"leaf"` says how far to look.** `True` makes one box of a module, `False` opens one that would
  be one box: an attention block, a recurrent cell, a module without layers. Without it, Tensorgami
  decides.
- **Tensorgami uses the same way itself:** `fourier`, for Fourier transforms, is registered and no
  18th constant.
- **Graphs can be drawn as well:** `tg.draw(graph)` draws an `ir.Graph` as it was built, or at a
  `level`. `fig.graph` can be changed with `dataclasses.replace` and drawn again.

## Alternatives considered

- **Any text as a category, without a registry.** A typing error would then be a new category.
- **Colours in style files only.** A new category would need an entry for each of the four styles,
  and whoever adds one wants to choose a colour once.
- **Categories as an argument of `tg.draw`.** They would have to be repeated in every call, though
  the categories of a field are the same in all of its figures.
- **A user's own Python functions as boxes.** A trace sees the operations that a function calls,
  and not the function. An `nn.Module` marks such a part, and the error says so.

## Consequences

- The registries are global, like matplotlib's colour maps, so a package for a field can register
  what it needs when it is imported.
- A theme that was loaded before a category was added does not know it. The error says to pass it
  through `load_style`.
- Graphs store a category by its name. Before reading one with an added category, register that.
- The rule that all categories are easy to tell apart holds for Tensorgami's own and the spare
  colours, but not for a colour that a user chose. A figure in which two look alike warns.
