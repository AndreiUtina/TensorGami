"""What Tensorgami knows about PyTorch operations: names, categories, leaves, parameters.

Pure data plus small lookup functions. Classes are matched by *name* along the MRO, so
subclasses (e.g. ``NonDynamicallyQuantizableLinear``) inherit their parent's category and the
catalogue never needs the class objects themselves. A function that PyTorch has under several names
goes by one of them here (:func:`normalize_op_name`). Name lists are whitespace-separated strings to
keep the tables compact.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from tensorgami.vocabulary import FOURIER
from tensorgami.vocabulary import OpCategory as C


def _names(text: str) -> tuple[str, ...]:
    return tuple(text.split())


# --------------------------------------------------------------------------- modules

_MODULES: dict[C, tuple[str, ...]] = {
    C.CONV: _names("""Conv1d Conv2d Conv3d ConvTranspose1d ConvTranspose2d ConvTranspose3d
                      LazyConv1d LazyConv2d LazyConv3d"""),
    C.LINEAR: _names("Linear LazyLinear Bilinear"),
    C.RECURRENT: _names("RNN LSTM GRU RNNCell LSTMCell GRUCell"),
    C.ATTENTION: _names("MultiheadAttention"),
    C.NORM: _names("""BatchNorm1d BatchNorm2d BatchNorm3d SyncBatchNorm LayerNorm GroupNorm
                      InstanceNorm1d InstanceNorm2d InstanceNorm3d LocalResponseNorm RMSNorm
                      CrossMapLRN2d"""),
    C.ACTIVATION: _names("""ReLU ReLU6 LeakyReLU PReLU RReLU ELU SELU CELU GELU SiLU Mish
                            Sigmoid LogSigmoid Tanh Softmax Softmax2d LogSoftmax Softmin Softplus
                            Softsign Hardtanh Hardswish Hardsigmoid GLU Tanhshrink Softshrink
                            Hardshrink Threshold"""),
    C.RESAMPLE: _names("""MaxPool1d MaxPool2d MaxPool3d AvgPool1d AvgPool2d AvgPool3d
                          AdaptiveAvgPool1d AdaptiveAvgPool2d AdaptiveAvgPool3d
                          AdaptiveMaxPool1d AdaptiveMaxPool2d AdaptiveMaxPool3d LPPool1d LPPool2d
                          LPPool3d FractionalMaxPool2d FractionalMaxPool3d MaxUnpool1d MaxUnpool2d
                          MaxUnpool3d Upsample UpsamplingNearest2d UpsamplingBilinear2d
                          PixelShuffle PixelUnshuffle"""),
    C.EMBEDDING: _names("Embedding EmbeddingBag"),
    C.REGULARIZATION: _names(
        "Dropout Dropout1d Dropout2d Dropout3d AlphaDropout FeatureAlphaDropout"
    ),
    C.RESHAPE: _names("""Flatten Unflatten Fold Unfold ChannelShuffle CircularPad1d CircularPad2d
                         CircularPad3d ZeroPad1d ZeroPad2d ZeroPad3d ConstantPad1d ConstantPad2d
                         ConstantPad3d ReflectionPad1d ReflectionPad2d ReflectionPad3d
                         ReplicationPad1d ReplicationPad2d ReplicationPad3d"""),
    C.LOSS: _names("""AdaptiveLogSoftmaxWithLoss BCELoss BCEWithLogitsLoss CTCLoss
                      CosineEmbeddingLoss CrossEntropyLoss GaussianNLLLoss HingeEmbeddingLoss
                      HuberLoss KLDivLoss L1Loss LinearCrossEntropyLoss MSELoss MarginRankingLoss
                      MultiLabelMarginLoss MultiLabelSoftMarginLoss MultiMarginLoss NLLLoss
                      NLLLoss2d PoissonNLLLoss SmoothL1Loss SoftMarginLoss TripletMarginLoss
                      TripletMarginWithDistanceLoss"""),
    C.OTHER: _names("Identity CosineSimilarity PairwiseDistance"),
}
MODULE_CATEGORY: dict[str, C] = {name: cat for cat, names in _MODULES.items() for name in names}

#: Modules drawn as one operation; their internals are not traced (ADR-0003).
LEAF_MODULES: frozenset[str] = frozenset(MODULE_CATEGORY)

#: Hyper-parameters worth keeping per module type (first match along the MRO).
MODULE_PARAMS: dict[str, tuple[str, ...]] = {
    "_ConvNd": _names("in_channels out_channels kernel_size stride padding dilation groups"),
    "Linear": _names("in_features out_features"),
    "Bilinear": _names("in1_features in2_features out_features"),
    "RNNBase": _names("input_size hidden_size num_layers bidirectional batch_first"),
    "RNNCellBase": _names("input_size hidden_size"),
    "MultiheadAttention": _names("embed_dim num_heads batch_first"),
    "_NormBase": _names("num_features"),
    "LayerNorm": _names("normalized_shape"),
    "GroupNorm": _names("num_groups num_channels"),
    "_MaxPoolNd": _names("kernel_size stride"),
    "_AvgPoolNd": _names("kernel_size stride"),
    "_LPPoolNd": _names("kernel_size stride"),
    "_AdaptiveAvgPoolNd": _names("output_size"),
    "_AdaptiveMaxPoolNd": _names("output_size"),
    "Upsample": _names("scale_factor size mode"),
    "Embedding": _names("num_embeddings embedding_dim"),
    "EmbeddingBag": _names("num_embeddings embedding_dim"),
    "_DropoutNd": _names("p"),
    "LeakyReLU": _names("negative_slope"),
    "Softmax": _names("dim"),
    "LogSoftmax": _names("dim"),
    "Flatten": _names("start_dim end_dim"),
}

# --------------------------------------------------------------------------- functions

_FUNCTIONS: dict[C, tuple[str, ...]] = {
    C.CONV: _names("""conv1d conv2d conv3d conv_transpose1d conv_transpose2d conv_transpose3d
                      convolution conv_tbc deform_conv2d"""),
    C.LINEAR: _names("""linear bilinear matmul mm bmm addmm baddbmm addbmm einsum mv addmv
                        tensordot chain_matmul multi_dot outer dot vdot vecdot inner kron
                        scaled_mm grouped_mm scaled_grouped_mm"""),
    C.RECURRENT: _names(
        "lstm gru rnn_tanh rnn_relu lstm_cell gru_cell rnn_tanh_cell rnn_relu_cell"
    ),
    C.ACTIVATION: _names("""relu relu6 leaky_relu elu selu celu gelu silu mish sigmoid tanh
                            softmax log_softmax softmin softplus softsign hardtanh hardswish
                            hardsigmoid glu logsigmoid prelu rrelu threshold tanhshrink softshrink
                            hardshrink swish quick_gelu exp exp2 expm1 log log2 log10 log1p logit
                            sin cos tan asin acos atan sinh cosh asinh acosh atanh sinc"""),
    C.NORM: _names("""batch_norm layer_norm group_norm instance_norm local_response_norm
                      normalize rms_norm renorm"""),
    C.RESAMPLE: _names("""max_pool1d max_pool2d max_pool3d avg_pool1d avg_pool2d avg_pool3d
                          adaptive_avg_pool1d adaptive_avg_pool2d adaptive_avg_pool3d
                          adaptive_max_pool1d adaptive_max_pool2d adaptive_max_pool3d lp_pool1d
                          lp_pool2d lp_pool3d fractional_max_pool2d fractional_max_pool3d
                          max_unpool1d max_unpool2d max_unpool3d interpolate upsample
                          upsample_nearest upsample_bilinear pixel_shuffle pixel_unshuffle
                          grid_sample roi_align roi_pool ps_roi_align ps_roi_pool index_add
                          index_reduce scatter_add scatter_reduce segment_reduce bincount"""),
    C.ATTENTION: _names("scaled_dot_product_attention multi_head_attention_forward"),
    C.EMBEDDING: _names("embedding embedding_bag one_hot"),
    FOURIER: _names("""fft ifft rfft irfft hfft ihfft fft2 ifft2 rfft2 irfft2 hfft2 ihfft2 fftn
                       ifftn rfftn irfftn hfftn ihfftn stft istft"""),
    C.REGULARIZATION: _names("""dropout dropout1d dropout2d dropout3d alpha_dropout
                                feature_alpha_dropout feature_dropout"""),
    C.RESHAPE: _names("""view reshape flatten unflatten permute transpose t squeeze unsqueeze
                         contiguous getitem split chunk unbind expand expand_as repeat tile
                         narrow select movedim swapaxes swapdims view_as reshape_as flip roll
                         pad to float double half bfloat16 int long bool type clone detach T mT
                         H mH index_select gather masked_select data real imag broadcast_to
                         broadcast_tensors short type_as cpu cuda pin_memory requires_grad positive
                         resolve_conj resolve_neg atleast_1d atleast_2d atleast_3d cfloat cdouble
                         chalf char byte as_strided unfold fold channel_shuffle repeat_interleave
                         rot90 fliplr flipud diagonal diag_embed diagflat take take_along_dim
                         fftshift ifftshift complex polar view_as_complex view_as_real alias
                         align_to align_as align_tensors refine_names rename lift_fresh
                         to_sparse to_sparse_coo to_sparse_csr to_sparse_csc to_sparse_bsr
                         to_sparse_bsc to_dense to_mkldnn to_padded_tensor coalesce sparse_mask
                         indices values crow_indices col_indices ccol_indices row_indices
                         sparse_coo_tensor sparse_compressed_tensor sparse_csr_tensor
                         sparse_csc_tensor sparse_bsr_tensor sparse_bsc_tensor setitem index_put
                         put index_copy index_fill scatter masked_scatter select_scatter
                         slice_scatter diagonal_scatter as_strided_scatter fill_diagonal"""),
    C.MERGE: _names("cat concat concatenate stack hstack vstack dstack column_stack"),
    C.STOCHASTIC: _names("""randn rand randint randn_like rand_like randint_like normal bernoulli
                            binomial multinomial randperm poisson uniform exponential geometric
                            cauchy log_normal random kaiming_normal kaiming_uniform xavier_normal
                            xavier_uniform gumbel_softmax"""),
    C.TENSOR: _names("""zeros ones full empty zeros_like ones_like full_like empty_like arange
                        linspace logspace eye tensor as_tensor new_zeros new_ones new_full
                        new_empty new_tensor tril triu range asarray from_numpy frombuffer
                        scalar_tensor empty_strided empty_permuted new_empty_strided tril_indices
                        triu_indices fftfreq rfftfreq bartlett_window blackman_window
                        hamming_window hann_window kaiser_window"""),
    C.LOSS: _names("""mse_loss l1_loss cross_entropy nll_loss binary_cross_entropy
                      binary_cross_entropy_with_logits kl_div smooth_l1_loss huber_loss
                      cosine_embedding_loss margin_ranking_loss triplet_margin_loss ctc_loss
                      gaussian_nll_loss hinge_embedding_loss linear_cross_entropy
                      multi_margin_loss multilabel_margin_loss multilabel_soft_margin_loss
                      poisson_nll_loss soft_margin_loss triplet_margin_with_distance_loss"""),
}
FUNCTION_CATEGORY: dict[str, C] = {n: cat for cat, names in _FUNCTIONS.items() for n in names}

#: What the settings of a function are called that come after its first tensor. (The others go by
#: ``args``, as they stand in the code.)
FUNCTION_PARAMS: dict[str, tuple[str, ...]] = {
    name: _names(settings)
    for names, settings in {
        "linear": "weight bias",
        "embedding embedding_bag": "weight",
        "multi_head_attention_forward": "key value embed_dim num_heads",
        "conv1d conv2d conv3d": "weight bias stride padding dilation groups",
        "conv_transpose1d conv_transpose2d conv_transpose3d": "weight bias stride padding "
        "output_padding groups dilation",
        "convolution": "weight bias stride padding dilation transposed output_padding groups",
        "max_pool1d max_pool2d max_pool3d avg_pool1d avg_pool2d avg_pool3d": "kernel_size stride",
        "lp_pool1d lp_pool2d lp_pool3d": "norm_type kernel_size stride",
        "fractional_max_pool2d fractional_max_pool3d": "kernel_size output_size",
        "adaptive_avg_pool1d adaptive_avg_pool2d adaptive_avg_pool3d": "output_size",
        "adaptive_max_pool1d adaptive_max_pool2d adaptive_max_pool3d": "output_size",
        "interpolate upsample": "size scale_factor mode",
        "fft ifft rfft irfft hfft ihfft": "n dim norm",
        "fft2 ifft2 rfft2 irfft2 hfft2 ihfft2": "s dim norm",
        "fftn ifftn rfftn irfftn hfftn ihfftn": "s dim norm",
        "sum mean prod amax amin max min median nansum nanmean": "dim keepdim",
        "norm": "p dim keepdim",
        "topk": "k dim",
        "pad": "pad mode value",
        "normal_": "mean std",
        "uniform_": "from to",
        "masked_fill": "mask value",
        "roll": "shifts dims",
        "repeat_interleave": "repeats dim",
        "index_fill scatter index_add index_copy scatter_add": "dim index value",
        "scatter_reduce index_reduce": "dim index value reduce include_self",
    }.items()
    for name in names.split()
}

#: Element-wise binary operations: a *merge* when they combine two tensors, plain arithmetic
#: (category 'other') when one operand is a Python number, e.g. ``0.5 * logvar``.
ARITHMETIC: frozenset[str] = frozenset(
    _names("""add sub mul div true_divide floor_divide maximum minimum where remainder fmod
              atan2 hypot logaddexp logaddexp2 rsub rdiv rfloor_divide rremainder""")
)

#: Here it matters which operand comes first. ``1 - x`` is recorded as ``rsub(x, 1)``, as in
#: ``torch.rsub``, so that it does not look like ``x - 1``.
ORDERED: frozenset[str] = frozenset(_names("sub div true_divide floor_divide remainder pow"))

#: Known operations without a dedicated category: drawn as 'other', without a warning.
KNOWN_OTHER: frozenset[str] = frozenset(
    _names("""neg abs sqrt rsqrt pow rpow square reciprocal mean sum prod max min amax amin argmax
              argmin std var norm clamp clip clamp_min clamp_max sign round floor ceil trunc
              cumsum cumprod logsumexp sort topk eq ne lt le gt ge logical_not logical_and
              logical_or logical_xor masked_fill fill copy zero nonzero argwhere unique nan_to_num
              isnan isinf isfinite isclose erf all any _is_all_true _is_any_true count_nonzero diff
              cross trace diag addcmul addcdiv addr adj angle aminmax argsort msort
              kthvalue mode median nanmedian nanmean nansum quantile nanquantile std_mean var_mean
              sum_to_size cummax cummin logcumsumexp trapezoid cumulative_trapezoid gradient histc
              histogram histogramdd bucketize searchsorted isin isreal isneginf isposinf signbit
              unique_consecutive unravel_index meshgrid cartesian_prod combinations block_diag
              vander cdist pdist dist pairwise_distance cosine_similarity cov
              corrcoef lerp conj conj_physical sgn frac heaviside copysign nextafter gcd lcm ldexp
              frexp float_power deg2rad rad2deg bitwise_left_shift bitwise_right_shift
              erfc erfcx erfinv i0 i0e i1 i1e entr xlogy xlog1py ndtr ndtri log_ndtr zeta lgamma
              digamma polygamma mvlgamma gammainc gammaincc airy_ai bessel_j0 bessel_j1 bessel_y0
              bessel_y1 modified_bessel_i0 modified_bessel_i1 modified_bessel_k0
              modified_bessel_k1 scaled_modified_bessel_k0 scaled_modified_bessel_k1
              spherical_bessel_j0 chebyshev_polynomial_t chebyshev_polynomial_u
              chebyshev_polynomial_v chebyshev_polynomial_w shifted_chebyshev_polynomial_t
              shifted_chebyshev_polynomial_u shifted_chebyshev_polynomial_v
              shifted_chebyshev_polynomial_w hermite_polynomial_h hermite_polynomial_he
              laguerre_polynomial_l legendre_polynomial_p
              cholesky cholesky_ex cholesky_inverse cholesky_solve cond det slogdet logdet eig eigh
              eigvals eigvalsh householder_product ormqr geqrf inv inv_ex pinv ldl_factor
              ldl_factor_ex ldl_solve lstsq lu lu_factor lu_factor_ex lu_solve lu_unpack
              matrix_exp matrix_norm matrix_power matrix_rank nuclear_norm polar_decomposition qr
              solve solve_ex solve_triangular triangular_solve svd svdvals svd_lowrank pca_lowrank
              lobpcg tensorinv tensorsolve matrix_sqrth
              affine_grid affine_grid_generator quantize_per_tensor quantize_per_channel
              quantize_per_tensor_dynamic fake_quantize_per_tensor_affine
              fake_quantize_per_channel_affine dequantize int_repr nms hash_tensor constant dirac
              orthogonal sparse resize resize_as set map map2 apply grad norm_except_dim""")
)

#: Operations that read their tensor argument only for its *shape*: they become sources
#: without data edges (ADR-0002), e.g. ``randn_like(mu)`` is noise, not a function of μ.
SHAPE_ONLY: frozenset[str] = frozenset(
    _names("""zeros_like ones_like full_like empty_like randn_like rand_like randint_like
              new_zeros new_ones new_full new_empty new_tensor new_empty_strided
              normal_ uniform_ exponential_ geometric_ cauchy_ log_normal_ random_
              kaiming_normal_ kaiming_uniform_ xavier_normal_ xavier_uniform_""")
)

#: Operations that take a second tensor just to make the first one like it
LIKE_ANOTHER: frozenset[str] = frozenset(_names("expand_as view_as reshape_as type_as to"))

#: Operations that take entries of their first tensor where the others say. If that is a table of
#: the model, they are an embedding.
LOOKUPS: frozenset[str] = frozenset(_names("getitem index_select gather take take_along_dim"))

#: Fused operations that hide sub-module structure (ADR-0003 consequence).
FUSED: frozenset[str] = frozenset(
    _names("_transformer_encoder_layer_fwd _native_multi_head_attention")
)

_REFLECTED = frozenset(
    _names("add sub mul div truediv floordiv mod pow matmul and or xor lshift rshift")
)
_RENAMES = {
    "truediv": "div",
    "floordiv": "floor_divide",
    "mod": "remainder",
    "and": "logical_and",
    "or": "logical_or",
    "xor": "logical_xor",
    "invert": "logical_not",
    "lshift": "bitwise_left_shift",
    "rshift": "bitwise_right_shift",
}

#: Functions that PyTorch has under several names → the one that they go by here
_ALIASES: dict[str, str] = {
    alias: name
    for name, aliases in {
        "mul": "multiply",
        "div": "divide",
        "sub": "subtract",
        "abs": "absolute",
        "gt": "greater",
        "ge": "greater_equal",
        "lt": "less",
        "le": "less_equal",
        "ne": "not_equal",
        "logical_and": "bitwise_and",
        "logical_or": "bitwise_or",
        "logical_xor": "bitwise_xor",
        "logical_not": "bitwise_not",
        "trunc": "fix",
        "asin": "arcsin",
        "acos": "arccos",
        "atan": "arctan",
        "atan2": "arctan2",
        "asinh": "arcsinh",
        "acosh": "arccosh",
        "atanh": "arctanh",
        "sigmoid": "expit",
        "logsigmoid": "log_sigmoid",
        "lgamma": "gammaln",
        "digamma": "psi",
        "gammainc": "igamma",
        "gammaincc": "igammac",
        "mvlgamma": "multigammaln",
        "maximum": "fmax",
        "minimum": "fmin",
        "movedim": "moveaxis",
        "flatten": "ravel",
        "mH": "adjoint",
        "split": "split_with_sizes unsafe_split unsafe_split_with_sizes tensor_split hsplit "
        "vsplit dsplit",
        "chunk": "unsafe_chunk",
        "column_stack": "_column_stack",
        "vstack": "row_stack",
        "mm": "smm hspmm spmm _sparse_mm dsmm hsmm",
        "addmm": "sspaddmm saddmm _sparse_addmm",
        "outer": "ger",
        "norm": "vector_norm frobenius_norm",
        "inv": "inverse",
        "pinv": "pinverse",
        "householder_product": "orgqr",
        "trapezoid": "trapz",
        "pad": "constant_pad_nd",
        "flip": "reversed",
        "nonzero": "nonzero_static",
        "neg": "negative _neg_view",
        "conj": "_conj",
        "threshold": "_threshold",
        "convolution": "miopen_convolution miopen_depthwise_convolution",
        "batch_norm": "miopen_batch_norm quantized_batch_norm",
        "grid_sample": "grid_sampler grid_sampler_2d grid_sampler_3d",
        "to_dense": "_to_dense",
        "to_sparse": "_to_sparse",
        "indices": "_indices",
        "values": "_values",
        "index_put": "_index_put_impl",
        "rms_norm": "_fused_rms_norm",
        "hardswish": "hard_swish",
        "hardsigmoid": "hard_sigmoid",
    }.items()
    for alias in aliases.split()
}
#: ``torch.fft.rfft`` arrives as ``fft_rfft``, and some functions as what they call
_PREFIX = re.compile(r"^(fft|linalg|special|native|_native)_(?!batch_norm_legit|multi_head)")
_SUFFIX = re.compile(r"(?<!index)_copy$|_with_indices$")
#: Where PyTorch keeps its functions, as somebody may write it: ``F.relu``, ``torch.fft.rfft``
_NAMESPACE = re.compile(
    r"^(torch\.)?((nn\.)?(functional|init)\.|(F|Tensor|fft|linalg|special|sparse|ops\.\w+)\.)?"
)

_GROUP_KEYWORDS: tuple[tuple[tuple[str, ...], C], ...] = (
    (("lstm", "gru", "rnn", "recurrent"), C.RECURRENT),
    (("attention", "attn"), C.ATTENTION),
    (("embed",), C.EMBEDDING),
    (("conv",), C.CONV),
    (("norm",), C.NORM),
)

# --------------------------------------------------------------------------- lookups


def canonical(name: str) -> str:
    """What a function is called here that somebody calls ``torch.fft.rfft``, ``F.relu`` or
    ``Tensor.index_add_``."""
    found = _NAMESPACE.sub("", name, count=1)
    return name if "." in found else base_op(normalize_op_name(found))


def normalize_op_name(name: str) -> str:
    """``__add__``/``__radd__`` → ``add``; ``__iadd__`` → ``add_``; ``__getitem__`` →
    ``getitem``; ``__truediv__`` → ``div``; ``__rsub__`` → ``rsub`` (:data:`ORDERED`);
    ``multiply_`` → ``mul_``; ``fft_rfft`` → ``rfft``; ``add.Tensor`` → ``add``."""
    if name.startswith("__") and name.endswith("__"):
        core = name.strip("_")
        if core.startswith("r") and core[1:] in _REFLECTED:
            core = _RENAMES.get(core[1:], core[1:])
            return "r" + core if core in ORDERED else core
        if core.startswith("i") and core[1:] in _REFLECTED:
            return _RENAMES.get(core[1:], core[1:]) + "_"
        return _RENAMES.get(core, core)
    name = name.partition(".")[0]  # torch.ops.aten.add.Tensor: one of several signatures
    core = _SUFFIX.sub("", _PREFIX.sub("", base_op(name)))
    return _ALIASES.get(core, core) + name[len(base_op(name)) :]


def base_op(name: str) -> str:
    """In-place variants share the category of their base op: ``add_`` → ``add``."""
    return name[:-1] if name.endswith("_") and not name.startswith("_") else name


def module_category(mro_names: Iterable[str]) -> C | None:
    for name in mro_names:
        if name in MODULE_CATEGORY:
            return MODULE_CATEGORY[name]
    return None


def module_param_names(mro_names: Iterable[str]) -> tuple[str, ...]:
    for name in mro_names:
        if name in MODULE_PARAMS:
            return MODULE_PARAMS[name]
    return ()


def function_category(name: str, tensor_inputs: int) -> tuple[C, bool]:
    """Category of a functional op and whether it is known to the catalogue."""
    op = base_op(name)
    if op in ARITHMETIC:
        return (C.MERGE if tensor_inputs >= 2 else C.OTHER), True
    if op in FUNCTION_CATEGORY:
        return FUNCTION_CATEGORY[op], True
    return C.OTHER, op in KNOWN_OTHER


def guess_group_category(type_name: str) -> C | None:
    """Category hint for a user-defined module from its class name (``ConvLSTMCell`` →
    recurrent). Only used when the module is drawn collapsed."""
    lower = type_name.lower()
    for keywords, category in _GROUP_KEYWORDS:
        if any(k in lower for k in keywords):
            return category
    return None
