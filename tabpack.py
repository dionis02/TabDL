"""PLE Embeddings and their TabPack integration."""

import torch
from tabpackage.nn import (
    BufferPack,
    NumericalFeatureEmbeddingsPack,
    ParameterPack,
    check_pack_idx,
)


def piecewise_linear_encoding(x, w, b, single_bin_mask):
    """[..., B, F] -> [..., B, F, T]. Keep extrapolating tails (both for a single bin)."""
    fractions = (x.unsqueeze(-1) * w.unsqueeze(-3)).add_(b.unsqueeze(-3))
    if fractions.shape[-1] == 1:
        return fractions

    left = fractions[..., :1].clamp_max(1)
    middle = fractions[..., 1:-1].clamp(0, 1)
    last = fractions[..., -1:]
    right = torch.where(single_bin_mask[..., None, :, None], last, last.clamp_min(0))
    return torch.cat((left, middle, right), dim=-1)


def encoding_coefficients(bin_edges, max_bins):
    """Prepare fixed interval coefficients from one 1-D edge tensor per feature.

    Return w and b of shape (n_features, max_bins) and a boolean
    single-bin mask of shape (n_features,). Store the last interval at -1.
    """

    weights, biases, single_bins = [], [], []
    for edges in bin_edges:
        n_bins = len(edges) - 1
        if not 1 <= n_bins <= max_bins:
            raise ValueError("Expected between 1 and max_bins intervals per feature")
        weight = 1.0 / edges.diff()
        bias = -edges[:-1] * weight
        padding = weight.new_zeros(max_bins - n_bins)
        weights.append(torch.cat((weight[:-1], padding, weight[-1:])))
        biases.append(torch.cat((bias[:-1], padding, bias[-1:])))
        single_bins.append(n_bins == 1)
    w, b = torch.stack(weights), torch.stack(biases)
    return w, b, torch.tensor(single_bins, dtype=torch.bool, device=w.device)


class PiecewiseLinearEmbeddingsPack(NumericalFeatureEmbeddingsPack):
    def __init__(
        self,
        n_features,
        d_embedding,
        *,
        max_d_embedding=None,
        pack_size,
        bin_edges,
        max_bins,
    ):
        super().__init__(pack_size=pack_size)
        if isinstance(d_embedding, int):
            if max_d_embedding is not None and max_d_embedding != d_embedding:
                raise ValueError("max_d_embedding must equal a shared embedding width")
            d_embedding = [d_embedding] * pack_size
        if max_d_embedding is None:
            max_d_embedding = max(d_embedding)
        if len(d_embedding) != pack_size or not all(
            0 < d <= max_d_embedding for d in d_embedding
        ):
            raise ValueError(
                "Expected one positive embedding width per member within max_d_embedding"
            )

        if len(bin_edges) != pack_size or any(
            len(member_edges) != n_features for member_edges in bin_edges
        ):
            raise ValueError("Expected bin edges for every feature and pack member")
        coefficients = [
            encoding_coefficients(member_edges, max_bins) for member_edges in bin_edges
        ]
        w, b, single_bin_mask = (
            torch.stack(items) for items in zip(*coefficients, strict=True)
        )
        self.w = BufferPack(w)
        self.b = BufferPack(b)
        self.single_bin_mask = BufferPack(single_bin_mask)

        shape = (pack_size, n_features, max_d_embedding)
        widths = torch.tensor(d_embedding, device=w.device)
        bound = widths.to(w.dtype).rsqrt()[:, None, None]
        self.linear_weight = ParameterPack(w.new_empty(shape).uniform_(-1, 1) * bound)
        self.linear_bias = ParameterPack(w.new_empty(shape).uniform_(-1, 1) * bound)
        self.encoding_weight = ParameterPack(
            w.new_zeros(pack_size, n_features, max_bins, max_d_embedding)
        )
        channels = torch.arange(max_d_embedding, device=w.device)
        self.output_mask = BufferPack(channels < widths[:, None])

    @property
    def pack_size(self):
        return self.linear_bias.shape[0]

    def get_output_shape(self) -> torch.Size:
        """Shape of one object: (n_features, max_d_embedding)."""
        return torch.Size(self.linear_bias.shape[1:])

    def forward(self, x, pack_idx=None):
        tensors = (
            self.w,
            self.b,
            self.single_bin_mask,
            self.linear_weight,
            self.linear_bias,
            self.encoding_weight,
            self.output_mask,
        )
        if pack_idx is not None:
            check_pack_idx(pack_idx, self.pack_size)
            tensors = tuple(tensor[pack_idx] for tensor in tensors)
        (
            w,
            b,
            single_bin_mask,
            linear_weight,
            linear_bias,
            encoding_weight,
            output_mask,
        ) = tensors

        encoding = piecewise_linear_encoding(x, w, b, single_bin_mask)
        correction = (encoding.transpose(1, 2) @ encoding_weight).transpose(1, 2)
        linear = x.unsqueeze(-1) * linear_weight[:, None] + linear_bias[:, None]
        return (linear + correction) * output_mask[:, None, None]
