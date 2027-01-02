"""What operations are called in a figure: words that say what they do, where PyTorch's name is one
for programmers."""

from __future__ import annotations

_NAMES = {
    # activations and normalisations, as the modules are called
    "ReLU": "relu",
    "ReLU6": "relu6",
    "GELU": "gelu",
    "QuickGELU": "quick_gelu",
    "SiLU": "silu",
    "Swish": "swish",
    "ELU": "elu",
    "SELU": "selu",
    "CELU": "celu",
    "GLU": "glu",
    "PReLU": "prelu",
    "RReLU": "rrelu",
    "LeakyReLU": "leaky_relu",
    "Sigmoid": "sigmoid",
    "LogSigmoid": "logsigmoid",
    "tanh": "tanh",
    "Softmax": "softmax",
    "LogSoftmax": "log_softmax",
    "Softmin": "softmin",
    "Softplus": "softplus",
    "Softsign": "softsign",
    "Softshrink": "softshrink",
    "Hardshrink": "hardshrink",
    "Hardswish": "hardswish",
    "Hardsigmoid": "hardsigmoid",
    "Hardtanh": "hardtanh",
    "Tanhshrink": "tanhshrink",
    "Threshold": "threshold",
    "Mish": "mish",
    "BatchNorm": "batch_norm BatchNorm1d BatchNorm2d BatchNorm3d",
    "LayerNorm": "layer_norm",
    "GroupNorm": "group_norm",
    "InstanceNorm": "instance_norm InstanceNorm1d InstanceNorm2d InstanceNorm3d",
    "LocalResponseNorm": "local_response_norm CrossMapLRN2d",
    "RMSNorm": "rms_norm",
    "Normalize": "normalize",
    "Dropout": "dropout dropout1d dropout2d dropout3d alpha_dropout feature_dropout "
    "feature_alpha_dropout",
    # layers
    "Linear": "linear",
    "Bilinear": "bilinear",
    "MatMul": "matmul mm bmm mv multi_dot chain_matmul scaled_mm grouped_mm scaled_grouped_mm",
    "Conv": "conv1d conv2d conv3d conv_tbc convolution",
    "ConvT": "conv_transpose1d conv_transpose2d conv_transpose3d",
    "Deformable conv": "deform_conv2d DeformConv2d",
    "Embedding": "embedding",
    "EmbeddingBag": "embedding_bag",
    "One-hot": "one_hot",
    "LSTM": "lstm",
    "GRU": "gru",
    "RNN": "rnn_tanh rnn_relu",
    "LSTMCell": "lstm_cell",
    "GRUCell": "gru_cell",
    "RNNCell": "rnn_tanh_cell rnn_relu_cell",
    "Attention": "scaled_dot_product_attention",
    "Multi-head attention": "multi_head_attention_forward MultiheadAttention",
    "Upsample": "interpolate upsample upsample_nearest upsample_bilinear UpsamplingNearest2d "
    "UpsamplingBilinear2d",
    "MaxPool": "MaxPool1d MaxPool2d MaxPool3d max_pool1d max_pool2d max_pool3d",
    "AvgPool": "AvgPool1d AvgPool2d AvgPool3d avg_pool1d avg_pool2d avg_pool3d",
    "LPPool": "LPPool1d LPPool2d LPPool3d lp_pool1d lp_pool2d lp_pool3d",
    "FractionalMaxPool": "FractionalMaxPool2d FractionalMaxPool3d fractional_max_pool2d "
    "fractional_max_pool3d",
    "MaxUnpool": "MaxUnpool1d MaxUnpool2d MaxUnpool3d max_unpool1d max_unpool2d max_unpool3d",
    "AdaptiveAvgPool": "AdaptiveAvgPool1d AdaptiveAvgPool2d AdaptiveAvgPool3d adaptive_avg_pool1d "
    "adaptive_avg_pool2d adaptive_avg_pool3d",
    "AdaptiveMaxPool": "AdaptiveMaxPool1d AdaptiveMaxPool2d AdaptiveMaxPool3d adaptive_max_pool1d "
    "adaptive_max_pool2d adaptive_max_pool3d",
    "PixelShuffle": "pixel_shuffle",
    "PixelUnshuffle": "pixel_unshuffle",
    "ChannelShuffle": "channel_shuffle",
    "RoI align": "roi_align ps_roi_align RoIAlign PSRoIAlign",
    "RoI pool": "roi_pool ps_roi_pool RoIPool PSRoIPool",
    # other shapes and places
    "Flatten": "flatten",
    "Split": "split chunk unbind",
    "Repeat": "repeat tile",
    "Repeat each": "repeat_interleave",
    "Shift": "roll",
    "Flip": "flip fliplr flipud",
    "Rotate": "rot90",
    "Pad": "pad",
    "Fold": "fold",
    "Unfold": "unfold",
    "Lower triangle": "tril",
    "Upper triangle": "triu",
    "Diagonal": "diagonal",
    "Diagonal matrix": "diag_embed diagflat",
    "Real part": "real",
    "Imaginary part": "imag",
    "Complex": "complex polar",
    "Sparse tensor": "sparse_coo_tensor sparse_csr_tensor sparse_csc_tensor sparse_bsr_tensor "
    "sparse_bsc_tensor sparse_compressed_tensor",
    "FFT shift": "fftshift",
    "Inverse FFT shift": "ifftshift",
    "STFT": "stft",
    "Inverse STFT": "istft",
    # losses
    "MSELoss": "mse_loss",
    "L1Loss": "l1_loss",
    "SmoothL1Loss": "smooth_l1_loss",
    "HuberLoss": "huber_loss",
    "CrossEntropyLoss": "cross_entropy",
    "NLLLoss": "nll_loss",
    "BCELoss": "binary_cross_entropy",
    "BCEWithLogitsLoss": "binary_cross_entropy_with_logits",
    "KLDivLoss": "kl_div",
    "CTCLoss": "ctc_loss",
    # arithmetic, where the trace does not say in which order it takes its tensors
    "Sum": "add",
    "Difference": "sub rsub",
    "Product": "mul",
    "Quotient": "div true_divide rdiv",
    "Power": "pow rpow",
    "Remainder": "remainder fmod",
    "Maximum": "maximum fmax",
    "Minimum": "minimum fmin",
    "Comparison": "eq ne gt ge lt le",
    # the rest
    "Choose": "where",
    "Top-k": "topk",
    "Sort": "sort msort",
    "Unique": "unique unique_consecutive",
    "Nonzero": "nonzero argwhere",
    "NMS": "nms batched_nms",
    "Histogram": "histc histogram histogramdd",
    "Distance": "pairwise_distance dist PairwiseDistance",
    "Distances": "cdist pdist",
    "Cosine similarity": "cosine_similarity CosineSimilarity",
    "Dot product": "dot vdot vecdot inner",
    "Outer product": "outer",
    "Cross product": "cross",
    "Kronecker product": "kron",
    "Covariance": "cov",
    "Correlation": "corrcoef",
    "SVD": "svd svd_lowrank",
    "QR": "qr",
    "LU": "lu",
    "Cholesky": "cholesky",
    "Eigenvectors": "eig eigh",
    "Eigenvalues": "eigvals eigvalsh",
    "Solve": "solve",
    "Least squares": "lstsq",
}
NAMES: dict[str, str] = {op: name for name, ops in _NAMES.items() for op in ops.split()}


def name_of(op: str) -> str:
    """The name of an operation in a figure, or ``""`` if there is none: then it goes by that in the
    code. In place (``index_add_``) or not makes no difference."""
    return NAMES.get(op) or NAMES.get(op.rstrip("_"), "")


def in_words(op: str) -> str:
    """``matrix_exp`` → ``Matrix exp``."""
    words = op.strip("_").replace("_", " ")
    return words[:1].upper() + words[1:]
