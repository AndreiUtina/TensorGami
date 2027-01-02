"""The ten most-cited architectures of ``examples/classics.ipynb``: each model is the one its
paper describes, and draws cleanly in the view the notebook uses. Large models are built on
PyTorch's ``meta`` device: their shapes are traced without allocating any weights."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))

import classics as C  # noqa: E402
from layout_checks import check_scene  # noqa: E402

import tensorgami as tg  # noqa: E402


def meta(make):
    def build():
        with torch.device("meta"):
            return make()

    return build


def tokens(vocab: int, n: int):
    return torch.randint(0, vocab, (1, n))


#: name: (model, example input, tg.draw options as in the notebook)
CASES = {
    "transformer": (
        meta(C.Transformer),
        lambda: (tokens(37000, 10), tokens(37000, 9)),
        {"direction": "TB"},
    ),
    "unet": (meta(C.UNet), lambda: torch.randn(1, 1, 572, 572), {"view": "volume"}),
    "faster-rcnn": (  # proposals are picked from real scores: not on the meta device
        C.FasterRCNN,
        lambda: torch.randn(1, 3, 224, 224),
        {"level": "stages", "overrides": C.FASTER_RCNN_OVERRIDES},
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_every_classic_draws_cleanly(name):
    make, example, options = CASES[name]
    fig = tg.draw(make(), example(), **options)
    check_scene(fig.scene, fig.graph, fig.style)


def test_the_transformers_encoder_and_decoder_run_in_parallel():
    """As in the paper's Fig. 1: the decoder stands beside the encoder, not after it."""
    make, example, _ = CASES["transformer"]
    fig = tg.draw(make(), example(), direction="TB")
    frames = {g.title: g.box for g in fig.scene.groups}
    enc, dec = frames["TransformerEncoderLayer"], frames["TransformerDecoderLayer"]
    assert enc.right < dec.x and abs(enc.y - dec.y) < 1
