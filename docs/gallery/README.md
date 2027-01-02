# Acceptance gallery

Every figure on this page is drawn **automatically** from a PyTorch model with `tg.draw`: the
model is traced, simplified to the chosen level and laid out; nothing is positioned by hand.
The models are the small reference implementations in [`tests/models/`](../../tests/models/),
one per family (CNN, LSTM, ConvLSTM, cGAN, VAE, Transformer, pix2pix) and two with loops in their
code (a mixture of experts, a Fourier neural operator), and the networks of
[`examples/`](../../examples/) (AlexNet, ResNet-18, a graph network). Every figure exists in each
built-in style: `default` on this page, [`origami/`](origami/) and
[`origami-extended/`](origami-extended/) below.

**Accepted by tests (roadmap step 12).** [`tests/test_gallery.py`](../../tests/test_gallery.py)
redraws every figure in every style and checks that it

- keeps the layout invariants: no overlapping boxes, no wire through a box, only horizontal
  and vertical wire segments, every box inside its frames;
- matches the committed SVG byte for byte, so any change to a drawing fails the test until
  it has been reviewed here and accepted by rebuilding the gallery:
  `uv run python docs/gallery/build_gallery.py`.

## CNN with residual blocks: layer level

The two identical residual blocks fold into one frame marked ×2. The skip connection enters
through a port and runs above the block's main path. Activations are folded into the layer
before them, and shapes appear only where they change.

![CNN](cnn.svg)

## The same CNN: stage level (L1)

![CNN stages](cnn-stages.svg)

## LSTM classifier

The fused `nn.LSTM` (2 layers) is one box; `view="unrolled"` draws it as a grid: a column
per time step, a row per layer, the per-step inputs x_t below and state passed along each row.
The 5-step sequence shows steps 1–3, "⋯" and step 5.

![LSTM](lstm.svg)

![LSTM, unrolled](lstm-unrolled.svg)

## Conditional GAN: generator and discriminator

![cGAN generator](cgan-generator.svg)

![cGAN discriminator](cgan-discriminator.svg)

Both in one figure (`tg.draw({"generator": G, "discriminator": D}, …)`): the generator's output
linked to the image input of the discriminator, one condition feeding both, the real images as
an extra input, and the adversarial loss with dashed training arrows back to both models. At
`level=0` each model is one box:

![cGAN](cgan.svg)

Layer by layer, top to bottom:

<img src="cgan-layers.svg" alt="cGAN, layers" width="590">

## VAE

The noise ε is a dashed source with a dotted arrow, kept separate from μ (the
reparameterisation trick).

![VAE](vae.svg)

With its loss terms (`annotations=[tg.Loss("reconstruction", "output 0", "input"),
tg.Loss("KL divergence", "mu", "logvar")]`) and μ, log σ² named through `overrides`:

![VAE with losses](vae-losses.svg)

## ConvLSTM encoder

The cells are called in a Python loop over time, so `view="auto"` unrolls them: the frames
x₁…x₃ enter the first layer, h and c pass from step to step (green), and the last state of the
top layer feeds the 1×1 convolution.

![ConvLSTM, unrolled](convlstm.svg)

With `view="block"` each layer is one cell, drawn once with its recurrent h/c state loops
(■ = one-step delay) and marked "×3 steps".

![ConvLSTM, folded](convlstm-folded.svg)

With `view="cell"`, the cell itself, as its gates: the LSTM is recognised from the traced
operations, and its gates are coloured as the convolution that computes them.

![ConvLSTM cell](convlstm-cell.svg)

The fused `nn.LSTM` of the LSTM classifier, the same way:

![LSTM cell](lstm-cell.svg)

## pix2pix: U-Net generator and PatchGAN discriminator

The generator's skip connections nest inside each other, so it is drawn as a U: one row per
level, encoder on the left, decoder on the right, each skip a short arrow into its concat (‖),
the bottleneck below. Each level's in-place LeakyReLU is folded into the layer before it, and
the decoder's ReLU into the concat. (Small sizes here: 5 levels, 32×32 images.)

![pix2pix generator](pix2pix-generator.svg)

![pix2pix discriminator](pix2pix-discriminator.svg)

The whole system in the volume view: the generator's volumes descend and climb as in the
U-Net paper; its output, fake B, and the real B each enter the discriminator together with
the input A (`ConditionalDiscriminator` stacks them, as pix2pix's training code does); the
GAN loss trains both networks, the L1 loss between fake and real B the generator:

![pix2pix, the whole system](pix2pix-system.svg)

## Transformer encoder: top to bottom

![Transformer](transformer.svg)

## Loops in the code: one drawn for all

What a loop in `forward` repeats is drawn once as well, though no module encloses it. In a mixture
of experts, eight equal networks work side by side on the same input. One of them is drawn, on top
of a pile of cards, marked ×8:

![Mixture of experts](mixture-of-experts.svg)

(Here every expert reads all tokens. Where a router sends each token to some of them, they fold as
well, but one that gets no token of the example input does not run, so it is not counted.)

The Fourier neural operator loops over two lists of layers at once, so what repeats has no name of
its own. A frame without one holds a single pass, marked ×4:

![Fourier neural operator](fourier-operator.svg)

If each pass runs the same layers again, as in the ConvLSTM above, the badge says "×3 steps".

## A category of your own: message passing

From [`examples/graph_network.py`](../../examples/graph_network.py): a graph network that reads
molecules. What `forward` does to the atoms has names for people: `atoms[source]` selects,
`index_add` aggregates. Tensorgami has no colour for the messages of a graph network, so the
example adds one, with a name for the legend, and nothing in Tensorgami changes:

```python
tg.register_category("message passing", color="#0dcfff")
tg.draw(network, molecules, overrides={"index_add": {"category": "message passing"}})
```

![Graph network](graph-network.svg)

A module can have the new category as well. It is one box then, as attention blocks are:

![Graph network, each layer one box](graph-network-layers.svg)

One colour does for every style: the fill is as light, and the outline as strong, as the style has
them for its own categories. [Etching](etching/graph-network.svg) gives it a texture instead.

## AlexNet

From [`examples/alexnet.py`](../../examples/alexnet.py): torchvision's AlexNet traced on one
224×224 image, at the layer level, top to bottom, and at the stage level. The collapsed
blocks are named after their attributes and coloured by their contents.

![AlexNet](alexnet.svg)

![AlexNet, stage level](alexnet-stages.svg)

<img src="alexnet-vertical.svg" alt="AlexNet, top to bottom" width="320">

With `view="volume"`, every layer is drawn as the tensor it produces, C × H × W, as in the
original paper; the dense layers are bars.

![AlexNet, volume view](alexnet-volume.svg)

## ResNet-18: rows inside frames

From [`examples/resnet.py`](../../examples/resnet.py): torchvision's ResNet-18 at the layer
level. A figure wider than `wrap_width` (1100 px by default) wraps into rows that read like
lines of text, and so does a frame wider than the room it has: each stage holds its two
residual blocks one above the other. A row ends where a single tensor goes on, so a residual
block, with its skip alongside, stays whole. (Above, AlexNet's `features` wraps the same way.)
Only a block too long for a row wraps inside; there all the tensors in flight go on side by side.

![ResNet-18](resnet18.svg)

## Variants: dark and greyscale

`variant="dark"` recolours any style for slides with a dark background: the cards keep their
fills and dark text, while wires, outlines, frames and the text on the background are
lightened just enough to stand out. `variant="greyscale"` is for black-and-white print: every
colour becomes the grey of the same luminance, so every contrast is kept, and the category
fills are spread over a wider range of greys so they stay apart. Both pass the same checks as
every style.

![AlexNet, dark](alexnet-dark.svg)

![AlexNet, greyscale](alexnet-greyscale.svg)

![AlexNet, volume view, dark](alexnet-volume-dark.svg)

![pix2pix generator, dark](pix2pix-generator-dark.svg)

![pix2pix, the whole system, dark](pix2pix-system-dark.svg)

The origami styles too:

![AlexNet, origami, dark](origami/alexnet-dark.svg)

![AlexNet, origami, greyscale](origami/alexnet-greyscale.svg)

## Palettes

`palette=` recolours the operations of any style: a light tint of each palette colour for the
fill (the text keeps 4.5 : 1), the colour itself for the outline, and the coloured wires
(recurrent state, sampling, training) in their category's colour. Every palette passes the
same checks as every style, with every variant.

`palette="colorblind"`: Okabe & Ito's palette, completed from Paul Tol's colour-blind-safe sets,
for readers with colour-vision deficiency.

![CNN, colorblind](cnn-colorblind.svg)

`palette="tab10"`: matplotlib's default colours, so the figure matches the plots of the paper.

![CNN, tab10](cnn-tab10.svg)

`palette="vivid"`: saturated hues with stronger fills, for slides and posters.

![CNN, vivid](cnn-vivid.svg)

`palette="mono"`: one hue; layers with weights (convolution, linear, recurrent, attention,
embedding) darker, the operations between them lighter, one outline for all.

![CNN, mono](cnn-mono.svg)

## Slides

`fit="slide"` makes a figure for a 16:9 slide: larger text and lines, the layout whose text is
largest once the figure fills the slide (here four rows), centred on the slide's proportions.
Saved, it is 13.33 × 7.5 in, the slide of PowerPoint, Keynote and Google Slides: at
`dpi=144`, 1920 × 1080 px.

![AlexNet, for a slide](alexnet-slide.svg)

## In a paper

`width="7in"` lays the figure out for a 7-inch text width (a two-column paper's full width):
the box names keep their 9 pt, the rows are as long as the width, and the figure is saved
exactly 7 in wide, so `\includegraphics{alexnet.pdf}` places it at true size. A figure that
cannot fit shrinks only as much as it must, never taller than a page (`height=` sets the most
it may take), and says when its text gets small for print.

![AlexNet, 7 in wide](alexnet-paper.svg)

A deeper network has too many layers for that. With `level="auto"` its modules close, innermost
first, until the box names have at least 7 pt (on a slide: 10 pt). At this width ResNet-18 shows
its residual blocks, but not their layers; `fig.level` says so: `"depth 2"`.

![ResNet-18, 7 in wide, as much detail as is easy to read](resnet18-paper.svg)

## Animations

`fig.animate()` plays the figure as the model runs (roadmap step 14): the layers light up in
the order data reaches them, parallel branches together, a merge once all its inputs have
arrived. Between two steps the data travels: a pulse runs along each wire into the next
layer, and the wire's tensor shape appears as it arrives.

The animations here are animated SVGs (`.save("model.svg")`): vector, sharp at any zoom, a
few kB once compressed, and playing wherever SVG does. Each also exists as a GIF
(`.save("model.gif")`, in [`animations/`](animations/)) for slides and chats; `.save("model.mp4")`
makes a video, `.save("model.html")` a page with the player that Jupyter shows (play/pause,
step by step, a time slider, the speed), and `.save_frames(folder)` one image per step.

![AlexNet, running](animations/alexnet.svg)

A block repeated ×N plays N passes, its badge counting them. A stack of layers (the
Transformer's encoder layer, ×2) reads its previous pass at each new one: the pulse starts at
the frame.

<img src="animations/transformer.svg" alt="Transformer, running" width="340">

A recurrent cell folded over time sends its state round its loops (the h and c wires) into the
next step, with the next frame of the input:

![ConvLSTM, folded, running](animations/convlstm-folded.svg)

Unrolled over time, the cells light up along the wavefront: each needs the cell below it (this
time step) and the cell before it (the last time step).

![LSTM, unrolled, running](animations/lstm-unrolled.svg)

The U-Net generator of pix2pix, skips and all, and AlexNet on a dark background:

![pix2pix generator, running](animations/pix2pix-generator.svg)

![AlexNet, dark, running](animations/alexnet-dark.svg)

## Activations

`tg.draw(model, x, activations=True)` keeps what every layer produces on the example input,
and the animation shows it under the figure as each layer runs: a card in the layer's colour
with its output shape, a picture of the values and their range. A feature map shows its 8
most active channels, an input picture itself, a sequence a heatmap (positions × features),
a vector its values as cells; once the model has run, the cards show its output. The figure
itself does not change.

AlexNet, untrained, on a picture drawn in numpy ([`examples/images.py`](../../examples/images.py)):
the first convolution already finds the sun, the stripes and the checks; deeper layers see
coarser blobs.

![AlexNet, running, with its activations](animations/alexnet-activations.svg)

A block folded ×N shows each pass's own values: the ConvLSTM's cells, step after step.

![ConvLSTM, folded, with its activations](animations/convlstm-folded-activations.svg)

## Etching style

`style="etching"`: black ink on white, the operations told apart by engraved textures instead
of colour, for black-and-white print and for every reader (see [the style
page](../style/etching.md)).

![AlexNet, etching](etching/alexnet.svg)

![AlexNet, etching, volume view](etching/alexnet-volume.svg)

![VAE with its losses, etching](etching/vae-losses.svg)

![pix2pix, the whole system, etching](etching/pix2pix-system.svg)

## Origami style

The same models drawn with `style="origami"`: upright cards, left → right (see [the style
page](../style/origami.md)).

![CNN, origami](origami/cnn.svg)

![ConvLSTM, origami](origami/convlstm.svg)

![VAE, origami](origami/vae.svg)

![cGAN generator, origami](origami/cgan-generator.svg)

<img src="origami/transformer.svg" alt="Transformer, origami" width="360">

![AlexNet, origami](origami/alexnet.svg)

## Origami-extended style

With `style="origami-extended"`: flat single-line cards, top → bottom.

<img src="origami-extended/cnn.svg" alt="CNN, origami-extended" width="420">
<img src="origami-extended/vae.svg" alt="VAE, origami-extended" width="420">

<img src="origami-extended/convlstm.svg" alt="ConvLSTM, origami-extended" width="360">
<img src="origami-extended/transformer.svg" alt="Transformer, origami-extended" width="360">

Left to right instead (`direction="LR"`): name above details, each card as wide as its text.

![AlexNet, origami-extended, left to right](origami-extended/alexnet-horizontal.svg)
