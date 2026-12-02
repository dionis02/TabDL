"""Dataset-independent numerical embeddings for TabPack bonus experiments."""

import math

import torch
from tabpackage.nn import (
    BufferPack,
    NumericalFeatureEmbeddingsPack,
    ParameterPack,
    check_pack_idx,
)
from torch import Tensor, nn


@torch.no_grad()
def compute_spline_knots(train_x: Tensor) -> Tensor:
    """Use central training quantiles to initialize the learnable knots."""
    levels = torch.linspace(0.05, 0.95, 32, device=train_x.device, dtype=train_x.dtype)
    return torch.quantile(train_x, levels, dim=0).T.contiguous().cpu()


def _select(tensor: Tensor, pack_idx: Tensor | None) -> Tensor:
    return tensor if pack_idx is None else tensor[pack_idx]


class AdaptiveSplineEmbeddingsPack(NumericalFeatureEmbeddingsPack):
    """Linear skip plus one trainable hinge in each output channel."""

    def __init__(
        self,
        n_features: int,
        d_embedding: int | list[int],
        *,
        max_d_embedding: int | None = None,
        pack_size: int,
        knots: Tensor,
    ) -> None:
        super().__init__(pack_size=pack_size)
        if isinstance(d_embedding, int):
            if max_d_embedding is not None and max_d_embedding != d_embedding:
                raise ValueError("max_d_embedding must equal a shared embedding width")
            d_embedding = [d_embedding] * pack_size
        if len(d_embedding) != pack_size or not d_embedding or min(d_embedding) <= 0:
            raise ValueError("Expected one positive embedding width per member")
        if max_d_embedding is None:
            max_d_embedding = max(d_embedding)
        if max(d_embedding) > max_d_embedding:
            raise ValueError("Embedding widths must not exceed max_d_embedding")
        if knots.ndim != 2 or knots.shape[0] != n_features or knots.shape[1] < 2:
            raise ValueError("Expected at least two quantiles per feature")

        widths = torch.tensor(d_embedding, device=knots.device)
        channels = torch.arange(max_d_embedding, device=knots.device)
        self.output_mask = BufferPack(channels < widths[:, None])

        # Spread the active hinges over the central quantiles for each member's width.
        # Repeated quantiles are valid because the hinge uses no interval division.
        last = knots.shape[1] - 1
        positions = ((channels + 0.5) / widths[:, None] * last).clamp_max(last)
        lower = positions.long()
        upper = (lower + 1).clamp_max(last)
        centers = (
            torch.lerp(
                knots[:, lower], knots[:, upper], (positions - lower).to(knots.dtype)
            )
            .transpose(0, 1)
            .contiguous()
        )
        bound = widths.to(knots.dtype).rsqrt()[:, None, None]
        self.linear_weight = ParameterPack(
            torch.empty_like(centers).uniform_(-1, 1) * bound
        )
        self.linear_bias = ParameterPack(
            torch.empty_like(centers).uniform_(-1, 1) * bound
        )
        self.basis_weight = ParameterPack(
            torch.empty_like(centers).uniform_(-0.5, 0.5) * bound
        )
        self.basis_bias = ParameterPack(-centers)

    @property
    def pack_size(self) -> int:
        return self.linear_weight.shape[0]

    def get_output_shape(self) -> torch.Size:
        return self.linear_weight.shape[1:]

    def _basis(self, x: Tensor, pack_idx: Tensor | None) -> Tensor:
        return (x + _select(self.basis_bias, pack_idx).unsqueeze(1)).relu()

    def forward(self, x: Tensor, pack_idx: Tensor | None = None) -> Tensor:
        if pack_idx is not None:
            check_pack_idx(pack_idx, self.pack_size)
        pack_size = self.pack_size if pack_idx is None else len(pack_idx)
        if (
            x.ndim != 3
            or x.shape[0] != pack_size
            or x.shape[-1] != self.get_output_shape()[0]
        ):
            raise ValueError(
                "Expected input of shape [selected models, rows, features]"
            )

        x = x.unsqueeze(-1)
        mask = _select(self.output_mask, pack_idx).unsqueeze(1)
        linear_weight = (_select(self.linear_weight, pack_idx) * mask).unsqueeze(1)
        linear_bias = (_select(self.linear_bias, pack_idx) * mask).unsqueeze(1)
        basis_weight = (_select(self.basis_weight, pack_idx) * mask).unsqueeze(1)
        linear = torch.addcmul(linear_bias, x, linear_weight)
        return torch.addcmul(linear, self._basis(x, pack_idx), basis_weight)


class FourierSplineEmbeddingsPack(AdaptiveSplineEmbeddingsPack):
    """Interleave adaptive hinges and learned cosine basis functions."""

    def __init__(
        self,
        n_features: int,
        d_embedding: int | list[int],
        *,
        max_d_embedding: int | None = None,
        pack_size: int,
        knots: Tensor,
        init_scale: float | list[float] = 1.0,
    ) -> None:
        super().__init__(
            n_features,
            d_embedding,
            max_d_embedding=max_d_embedding,
            pack_size=pack_size,
            knots=knots,
        )
        scales = torch.as_tensor(init_scale, dtype=knots.dtype, device=knots.device)
        if scales.ndim == 0:
            scales = scales.expand(pack_size)
        if scales.shape != (pack_size,) or not (scales.isfinite() & (scales > 0)).all():
            raise ValueError("Expected one positive finite frequency scale per member")

        phase = self.basis_bias[..., 1::2]
        self.frequency = None
        if phase.shape[-1]:
            with torch.no_grad():
                phase.uniform_(-math.pi, math.pi)
            frequency = nn.init.trunc_normal_(torch.empty_like(phase), a=-3.0, b=3.0)
            self.frequency = ParameterPack(
                frequency * (2 * math.pi * scales[:, None, None])
            )

    def _basis(self, x: Tensor, pack_idx: Tensor | None) -> Tensor:
        shifts = _select(self.basis_bias, pack_idx).unsqueeze(1)
        hinges = (x + shifts[..., ::2]).relu()
        if self.frequency is None:
            return hinges
        frequency = _select(self.frequency, pack_idx).unsqueeze(1)
        waves = torch.addcmul(shifts[..., 1::2], x, frequency).cos()
        n_waves = waves.shape[-1]
        paired = torch.stack((hinges[..., :n_waves], waves), dim=-1).flatten(-2)
        if hinges.shape[-1] > n_waves:
            paired = torch.cat((paired, hinges[..., n_waves:]), dim=-1)
        return paired


class ContextGatedEmbeddingsPack(AdaptiveSplineEmbeddingsPack):
    """Scale each feature's spline using a low-rank projection of the current row."""

    def __init__(
        self,
        n_features: int,
        d_embedding: int | list[int],
        *,
        max_d_embedding: int | None = None,
        pack_size: int,
        knots: Tensor,
    ) -> None:
        super().__init__(
            n_features,
            d_embedding,
            max_d_embedding=max_d_embedding,
            pack_size=pack_size,
            knots=knots,
        )
        rank = min(8, n_features)
        bound = n_features**-0.5
        self.context_in = ParameterPack(
            knots.new_empty(pack_size, n_features, rank).uniform_(-bound, bound)
        )
        self.context_out = ParameterPack(knots.new_zeros(pack_size, rank, n_features))

    def forward(self, x: Tensor, pack_idx: Tensor | None = None) -> Tensor:
        spline = super().forward(x, pack_idx)
        context = (x @ _select(self.context_in, pack_idx)).tanh()
        gate = 1 + 0.5 * (context @ _select(self.context_out, pack_idx)).tanh()
        return spline * gate.unsqueeze(-1)


BONUS_EMBEDDINGS = {
    "adaptive-spline": AdaptiveSplineEmbeddingsPack,
    "fourier-spline": FourierSplineEmbeddingsPack,
    "context-gated": ContextGatedEmbeddingsPack,
}
