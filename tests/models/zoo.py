"""The test networks: thirty that the reference models and the gallery do not cover.

Sixteen small ones of unusual kinds are written here (graph, flow, operator learning, mixture
of experts, spiking, diffusion…). Fourteen larger ones come from torchvision and transformers,
for wherever those packages are installed. :data:`ZOO` holds their figures: two networks are
drawn at two levels of detail.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class GraphConv(nn.Module):
    """A node's new features: the mean over its neighbours, after a linear layer."""

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.linear = nn.Linear(inputs, outputs)

    def forward(self, x: Tensor, edges: Tensor) -> Tensor:
        source, target = edges
        h = self.linear(x)
        total = torch.zeros_like(h).index_add(0, target, h[source])
        degree = torch.zeros(x.size(0)).scatter_add(0, target, torch.ones(target.size(0)))
        return total / degree.clamp(min=1).unsqueeze(-1)


class GraphNetwork(nn.Module):
    """Graph classification (Kipf & Welling 2017): features and an edge list go in."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1, self.conv2 = GraphConv(16, 32), GraphConv(32, 32)
        self.head = nn.Linear(32, 4)

    def forward(self, x: Tensor, edges: Tensor) -> Tensor:
        h = F.relu(self.conv1(x, edges))
        h = F.relu(self.conv2(h, edges))
        return self.head(h.mean(0, keepdim=True))


class Siamese(nn.Module):
    """One encoder applied to two images; the head compares the results."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 8, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(8 * 13 * 13, 32)
        )
        self.head = nn.Linear(32, 1)

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        return torch.sigmoid(self.head(torch.abs(self.encoder(a) - self.encoder(b))))


class Expert(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.up, self.down = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.gelu(self.up(x)))


class MixtureOfExperts(nn.Module):
    """Eight equal experts side by side, weighted by a gate."""

    def __init__(self, width: int = 32, experts: int = 8) -> None:
        super().__init__()
        self.gate = nn.Linear(width, experts)
        self.experts = nn.ModuleList(Expert(width) for _ in range(experts))
        self.norm = nn.LayerNorm(width)

    def forward(self, x: Tensor) -> Tensor:
        weights = F.softmax(self.gate(x), -1)
        outputs = torch.stack([expert(x) for expert in self.experts], -1)
        return self.norm(x + (outputs * weights.unsqueeze(-2)).sum(-1))


class SpectralConv(nn.Module):
    """A convolution as a product in Fourier space, on the lowest frequencies."""

    def __init__(self, width: int = 16, modes: int = 8) -> None:
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(torch.randn(width, width, modes, modes, dtype=torch.cfloat))

    def forward(self, x: Tensor) -> Tensor:
        m = self.modes
        spectrum = torch.fft.rfft2(x)
        out = torch.zeros_like(spectrum)
        out[:, :, :m, :m] = torch.einsum("bixy,ioxy->boxy", spectrum[:, :, :m, :m], self.weight)
        return torch.fft.irfft2(out, s=x.shape[-2:])


class FourierOperator(nn.Module):
    """Fourier neural operator (Li et al. 2021): a loop over two module lists at once."""

    def __init__(self, width: int = 16, layers: int = 4) -> None:
        super().__init__()
        self.lift = nn.Conv2d(3, width, 1)
        self.spectral = nn.ModuleList(SpectralConv(width) for _ in range(layers))
        self.local = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(layers))
        self.project = nn.Conv2d(width, 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.lift(x)
        for spectral, local in zip(self.spectral, self.local, strict=True):
            x = F.gelu(spectral(x) + local(x))
        return self.project(x)


def perceptron(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, outputs))


class DeepONet(nn.Module):
    """Operator learning (Lu et al. 2021): a function's samples meet a query point."""

    def __init__(self) -> None:
        super().__init__()
        self.branch, self.trunk = perceptron(100, 64, 64), perceptron(2, 64, 64)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, samples: Tensor, point: Tensor) -> Tensor:
        return torch.einsum("bi,bi->b", self.branch(samples), self.trunk(point)) + self.bias


class NeuralODE(nn.Module):
    """One small network called 16 times: four Runge–Kutta steps of four stages each."""

    def __init__(self) -> None:
        super().__init__()
        self.dynamics = perceptron(2, 32, 2)

    def forward(self, y: Tensor) -> Tensor:
        h, f = 0.25, self.dynamics
        for _ in range(4):
            k1 = f(y)
            k2 = f(y + h / 2 * k1)
            k3 = f(y + h / 2 * k2)
            k4 = f(y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return y


class Coupling(nn.Module):
    """One half of the features moves by what two networks make of the other half."""

    def __init__(self, flip: bool) -> None:
        super().__init__()
        self.flip = flip
        self.scale = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 2))
        self.shift = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        a, b = x.chunk(2, -1)
        if self.flip:
            a, b = b, a
        scale = torch.tanh(self.scale(a))
        b = b * torch.exp(scale) + self.shift(a)
        return torch.cat([b, a] if self.flip else [a, b], -1), scale.sum(-1)


class NormalizingFlow(nn.Module):
    """RealNVP (Dinh et al. 2017): coupling layers that take turns with the two halves; their
    log-determinants add up beside them."""

    def __init__(self, layers: int = 4) -> None:
        super().__init__()
        self.layers = nn.ModuleList(Coupling(flip=bool(k % 2)) for k in range(layers))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        total = 0
        for layer in self.layers:
            x, log_det = layer(x)
            total = total + log_det
        return x, total


class RadianceField(nn.Module):
    """NeRF (Mildenhall et al. 2020): sines and cosines of a point and a viewing direction."""

    def __init__(self) -> None:
        super().__init__()
        self.before = nn.ModuleList([nn.Linear(63, 64), *(nn.Linear(64, 64) for _ in range(3))])
        self.after = nn.ModuleList([nn.Linear(127, 64), *(nn.Linear(64, 64) for _ in range(2))])
        self.density, self.feature = nn.Linear(64, 1), nn.Linear(64, 64)
        self.view, self.colour = nn.Linear(64 + 27, 32), nn.Linear(32, 3)

    @staticmethod
    def encode(x: Tensor, frequencies: int) -> Tensor:
        waves = [f(2**k * math.pi * x) for k in range(frequencies) for f in (torch.sin, torch.cos)]
        return torch.cat([x, *waves], -1)

    def forward(self, point: Tensor, direction: Tensor) -> tuple[Tensor, Tensor]:
        point, direction = self.encode(point, 10), self.encode(direction, 4)
        h = point
        for layer in self.before:
            h = F.relu(layer(h))
        h = torch.cat([h, point], -1)
        for layer in self.after:
            h = F.relu(layer(h))
        view = F.relu(self.view(torch.cat([self.feature(h), direction], -1)))
        return torch.sigmoid(self.colour(view)), F.relu(self.density(h))


class SplineLayer(nn.Module):
    """A Kolmogorov–Arnold layer (Liu et al. 2024): a learned curve on every connection."""

    def __init__(self, inputs: int, outputs: int, points: int = 8) -> None:
        super().__init__()
        self.curves = nn.Parameter(torch.randn(inputs, outputs, points))
        self.base = nn.Parameter(torch.randn(inputs, outputs))
        self.register_buffer("grid", torch.linspace(-1, 1, points))

    def forward(self, x: Tensor) -> Tensor:
        basis = torch.exp(-((x.unsqueeze(-1) - self.grid) ** 2) * 8)
        return torch.einsum("big,iog->bo", basis, self.curves) + F.silu(x) @ self.base


class HyperNetwork(nn.Module):
    """A task's embedding generates the weights of the layer that reads the input."""

    def __init__(self) -> None:
        super().__init__()
        self.task = nn.Embedding(4, 16)
        self.generate = nn.Linear(16, 8 * 16 + 8)
        self.head = nn.Linear(8, 2)

    def forward(self, x: Tensor, task: Tensor) -> Tensor:
        weights = self.generate(self.task(task))[0]
        return self.head(F.relu(F.linear(x, weights[:128].view(8, 16), weights[128:])))


class SpikingLayer(nn.Module):
    """Leaky integrate-and-fire neurons: a spike where the voltage passes the threshold."""

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.linear = nn.Linear(inputs, outputs)

    def forward(self, x: Tensor, voltage: Tensor) -> tuple[Tensor, Tensor]:
        voltage = 0.9 * voltage + self.linear(x)
        spikes = (voltage > 1.0).float()
        return spikes, voltage - spikes


class SpikingNetwork(nn.Module):
    """Two spiking layers over the steps of a sequence; the output counts the spikes."""

    def __init__(self) -> None:
        super().__init__()
        self.layer1, self.layer2 = SpikingLayer(20, 32), SpikingLayer(32, 5)

    def forward(self, x: Tensor) -> Tensor:
        v1, v2, count = torch.zeros(1, 32), torch.zeros(1, 5), 0
        for t in range(x.size(1)):
            hidden, v1 = self.layer1(x[:, t], v1)
            spikes, v2 = self.layer2(hidden, v2)
            count = count + spikes
        return count


class Alignment(nn.Module):
    """PointNet's T-Net: predicts the matrix that turns the points it reads."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.size = size
        self.points = nn.Sequential(
            nn.Conv1d(size, 64, 1), nn.ReLU(), nn.Conv1d(64, 128, 1), nn.ReLU()
        )
        self.matrix = nn.Linear(128, size * size)

    def forward(self, x: Tensor) -> Tensor:
        h = self.points(x).max(-1)[0]
        return self.matrix(h).view(-1, self.size, self.size) + torch.eye(self.size)


class PointNet(nn.Module):
    """A cloud of points in any order (Qi et al. 2017)."""

    def __init__(self) -> None:
        super().__init__()
        self.align1, self.conv1 = Alignment(3), nn.Conv1d(3, 64, 1)
        self.align2, self.conv2 = Alignment(64), nn.Conv1d(64, 256, 1)
        self.head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 10))

    def forward(self, x: Tensor) -> Tensor:
        x = F.relu(self.conv1(torch.bmm(self.align1(x), x)))
        x = F.relu(self.conv2(torch.bmm(self.align2(x), x)))
        return self.head(x.max(-1)[0])


class Multimodal(nn.Module):
    """An image, a text and a sound, fused by attention; a dictionary of three heads."""

    def __init__(self) -> None:
        super().__init__()
        self.see = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten()
        )
        self.embed, self.read = nn.Embedding(100, 16), nn.GRU(16, 16, batch_first=True)
        self.hear = nn.Sequential(
            nn.Conv1d(1, 16, 9, 4), nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten()
        )
        self.fuse = nn.MultiheadAttention(16, 2, batch_first=True)
        self.heads = nn.ModuleDict(
            {"class": nn.Linear(16, 10), "box": nn.Linear(16, 4), "score": nn.Linear(16, 1)}
        )

    def forward(self, image: Tensor, text: Tensor, audio: Tensor) -> dict[str, Tensor]:
        words = self.read(self.embed(text))[0][:, -1]
        parts = torch.stack([self.see(image), words, self.hear(audio)], 1)
        h = self.fuse(parts, parts, parts)[0].mean(1)
        return {name: head(h) for name, head in self.heads.items()}


def video_network() -> nn.Module:
    return nn.Sequential(
        nn.Conv3d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool3d(2),
        nn.Conv3d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool3d(1),
        nn.Flatten(),
        nn.Linear(32, 10),
    )


def small_mlp() -> nn.Module:
    return nn.Sequential(
        nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 3)
    )


class TimedResidual(nn.Module):
    """A residual block that also reads the time step."""

    def __init__(self, inputs: int, outputs: int, time: int = 64) -> None:
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(4, inputs), nn.Conv2d(inputs, outputs, 3, padding=1)
        self.time = nn.Linear(time, outputs)
        self.norm2, self.conv2 = nn.GroupNorm(4, outputs), nn.Conv2d(outputs, outputs, 3, padding=1)
        self.skip = nn.Conv2d(inputs, outputs, 1) if inputs != outputs else nn.Identity()

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x))) + self.time(F.silu(t))[:, :, None, None]
        return self.conv2(F.silu(self.norm2(h))) + self.skip(x)


class PixelAttention(nn.Module):
    """Self-attention over the pixels of a feature map, written out."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(4, width)
        self.qkv, self.out = nn.Conv2d(width, 3 * width, 1), nn.Conv2d(width, width, 1)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, 3, c, h * w).unbind(1)
        weights = torch.softmax(q.transpose(1, 2) @ k / c**0.5, -1)
        return x + self.out((v @ weights.transpose(1, 2)).view(b, c, h, w))


class DiffusionUNet(nn.Module):
    """The denoiser of a diffusion model (Ho et al. 2020): a U-Net told the time step."""

    def __init__(self, widths: tuple[int, ...] = (16, 32, 64)) -> None:
        super().__init__()
        self.time = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 64))
        self.stem = nn.Conv2d(3, 16, 3, padding=1)
        self.down, self.up, c = nn.ModuleList(), nn.ModuleList(), 16
        for w in widths:
            pool = nn.Conv2d(w, w, 3, 2, 1)
            self.down.append(nn.ModuleList([TimedResidual(c, w), PixelAttention(w), pool]))
            c = w
        self.middle = nn.ModuleList([TimedResidual(c, c), PixelAttention(c), TimedResidual(c, c)])
        for w in reversed(widths):
            up = nn.ConvTranspose2d(c, w, 2, 2)
            self.up.append(nn.ModuleList([up, TimedResidual(2 * w, w), PixelAttention(w)]))
            c = w
        self.head = nn.Conv2d(c, 3, 3, padding=1)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        angles = t[:, None] * torch.exp(-math.log(1e4) * torch.arange(8) / 8)
        t = self.time(torch.cat([angles.sin(), angles.cos()], -1))
        h, skips = self.stem(x), []
        for block, attention, pool in self.down:
            h = attention(block(h, t))
            skips.append(h)
            h = pool(h)
        first, attention, second = self.middle
        h = second(attention(first(h, t)), t)
        for up, block, attention in self.up:
            h = attention(block(torch.cat([up(h), skips.pop()], 1), t))
        return self.head(h)


# --------------------------------------------------------------------------- from libraries


def _torchvision(name: str, **options: Any) -> Callable[[], nn.Module]:
    """A torchvision model on the ``meta`` device: shapes only, no weights are allocated."""

    def make() -> nn.Module:
        from torchvision import models

        with torch.device("meta"):
            return models.get_model(name, weights=None, **options)

    return make


def _transformers(model: str, config: str, **options: Any) -> Callable[[], nn.Module]:
    """A transformers model of a few thin layers, its attention written out in operations."""

    def make() -> nn.Module:
        import transformers

        settings = getattr(transformers, config)(**options)
        settings._attn_implementation = "eager"
        return getattr(transformers, model)(settings)

    return make


def _ids(n: int) -> Tensor:
    return torch.randint(0, 90, (1, n))


def _photo() -> Tensor:
    return torch.randn(1, 3, 224, 224)


def _text() -> dict[str, Any]:
    return {"input_ids": _ids(8), "use_cache": False}


THIN = {
    "vocab_size": 100,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
}


@dataclass(frozen=True)
class Drawing:
    """A test network and its figure: an example input, the ``tg.draw`` options, and what it
    draws once for several: modules (``stacks``: the first copy → ×N) and the passes of
    ``loops`` that no module encloses (how many, and how they work together)."""

    make: Callable[[], nn.Module]
    example: Callable[[], Any]
    options: Mapping[str, Any] = field(default_factory=dict)
    stacks: Mapping[str, int] = field(default_factory=dict)
    loops: tuple[str, ...] = ()
    library: str = ""  # the package the network comes from ("": written above)


def _vision(
    name: str,
    stacks: Mapping[str, int] | None = None,
    loops: tuple[str, ...] = (),
    **options: Any,
) -> Drawing:
    make = _torchvision(name, **options)
    return Drawing(make, _photo, stacks=stacks or {}, loops=loops, library="torchvision")


ZOO: dict[str, Drawing] = {
    "gcn": Drawing(GraphNetwork, lambda: (torch.randn(10, 16), torch.randint(0, 10, (2, 30)))),
    "siamese": Drawing(Siamese, lambda: (torch.randn(1, 1, 28, 28), torch.randn(1, 1, 28, 28))),
    "moe": Drawing(MixtureOfExperts, lambda: torch.randn(1, 32), stacks={"experts.0": 8}),
    "fno": Drawing(FourierOperator, lambda: torch.randn(1, 3, 32, 32), loops=("4 layers",)),
    "deeponet": Drawing(DeepONet, lambda: (torch.randn(1, 100), torch.randn(1, 2))),
    "neural_ode": Drawing(NeuralODE, lambda: torch.randn(1, 2), loops=("4 time",)),
    "realnvp": Drawing(NormalizingFlow, lambda: torch.randn(1, 4), loops=("2 layers",)),
    "nerf": Drawing(
        RadianceField,
        lambda: (torch.randn(1, 3), torch.randn(1, 3)),
        loops=("4 parallel", "10 parallel"),
    ),
    "kan": Drawing(
        lambda: nn.Sequential(SplineLayer(2, 5), SplineLayer(5, 5), SplineLayer(5, 1)),
        lambda: torch.randn(1, 2),
    ),
    "hypernetwork": Drawing(HyperNetwork, lambda: (torch.randn(1, 16), torch.tensor([2]))),
    "spiking": Drawing(SpikingNetwork, lambda: torch.randn(1, 6, 20), loops=("6 time",)),
    "pointnet": Drawing(PointNet, lambda: torch.randn(1, 3, 128)),
    "multimodal": Drawing(
        Multimodal,
        lambda: {
            "image": torch.randn(1, 3, 32, 32),
            "text": _ids(7),
            "audio": torch.randn(1, 1, 400),
        },
    ),
    "video": Drawing(video_network, lambda: torch.randn(1, 3, 8, 32, 32), {"view": "volume"}),
    "mlp": Drawing(small_mlp, lambda: torch.randn(1, 4)),
    "diffusion_unet": Drawing(
        DiffusionUNet, lambda: (torch.randn(1, 3, 32, 32), torch.tensor([10.0]))
    ),
    "densenet121": _vision("densenet121"),
    "densenet121-stages": Drawing(
        _torchvision("densenet121"), _photo, {"level": "stages"}, library="torchvision"
    ),
    "googlenet": _vision("googlenet", init_weights=False),
    "efficientnet_b0": _vision(
        "efficientnet_b0", {"features.4.1": 2, "features.5.1": 2, "features.6.1": 3}
    ),
    "mobilenet_v3_small": _vision("mobilenet_v3_small", {"features.5": 2, "features.10": 2}),
    "convnext_tiny": _vision(
        "convnext_tiny",
        {"features.1.0": 3, "features.3.0": 3, "features.5.0": 9, "features.7.0": 3},
    ),
    "swin_t": _vision("swin_t", {"features.7.0": 2}, ("3 layers",)),  # pairs of blocks
    "swin_t-stages": Drawing(
        _torchvision("swin_t"), _photo, {"level": "stages"}, library="torchvision"
    ),
    "vit_b_16": _vision("vit_b_16", {"encoder.layers.encoder_layer_0": 12}),
    "deeplabv3": _vision(
        "deeplabv3_resnet50",
        {
            "backbone.layer1.1": 2,
            "backbone.layer2.1": 3,
            "backbone.layer3.1": 5,
            "backbone.layer4.1": 2,
        },
        weights_backbone=None,
    ),
    "gpt2": Drawing(
        _transformers(
            "GPT2LMHeadModel", "GPT2Config", vocab_size=100, n_embd=32, n_layer=4, n_head=4
        ),
        _text,
        stacks={"transformer.h.0": 4},
        library="transformers",
    ),
    "llama": Drawing(
        _transformers("LlamaForCausalLM", "LlamaConfig", **THIN, num_key_value_heads=2),
        _text,
        stacks={"model.layers.0": 4},
        library="transformers",
    ),
    "mixtral": Drawing(  # its experts receive different numbers of tokens
        _transformers(
            "MixtralForCausalLM",
            "MixtralConfig",
            **THIN,
            num_key_value_heads=2,
            num_local_experts=4,
        ),
        _text,
        stacks={"model.layers.0": 4},
        loops=("4 parallel",),
        library="transformers",
    ),
    "mamba": Drawing(
        _transformers(
            "MambaForCausalLM",
            "MambaConfig",
            vocab_size=100,
            hidden_size=32,
            num_hidden_layers=3,
            state_size=4,
        ),
        _text,
        stacks={"backbone.layers.0": 3},
        loops=("8 time",),
        library="transformers",
    ),
    "t5": Drawing(  # the first block of each side also computes the relative positions
        _transformers(
            "T5ForConditionalGeneration",
            "T5Config",
            vocab_size=100,
            d_model=32,
            d_kv=8,
            d_ff=64,
            num_layers=3,
            num_heads=4,
        ),
        lambda: {"input_ids": _ids(8), "decoder_input_ids": _ids(6), "use_cache": False},
        stacks={"encoder.block.1": 2, "decoder.block.1": 2},
        library="transformers",
    ),
    "clip": Drawing(
        _transformers(
            "CLIPModel",
            "CLIPConfig",
            text_config={**THIN, "max_position_embeddings": 16},
            vision_config={
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 3,
                "num_attention_heads": 4,
                "image_size": 32,
                "patch_size": 8,
            },
            projection_dim=16,
        ),
        lambda: {"input_ids": _ids(8), "pixel_values": torch.randn(1, 3, 32, 32)},
        stacks={"text_model.encoder.layers.0": 4, "vision_model.encoder.layers.0": 3},
        library="transformers",
    ),
}
