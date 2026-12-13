"""PLE Embeddings and their TabPack integration."""

import torch
from tabpackage.nn import BufferPack, NumericalFeatureEmbeddingsPack, ParameterPack


def piecewise_linear_encoding(x, w, b, single_bin_mask):
    """[..., B, F] -> [..., B, F, T]. Keep extrapolating tails (both for a single bin)."""
    fractions = x.unsqueeze(-1) * w.unsqueeze(-3) + b.unsqueeze(-3)

    if fractions.shape[-1] == 1:
        return fractions

    first = fractions[..., :1].clamp_max(1)
    middle = fractions[..., 1:-1].clamp(0, 1)
    last = torch.where(
        single_bin_mask.unsqueeze(-2),
        fractions[..., -1],
        fractions[..., -1].clamp_min(0),
    ).unsqueeze(-1)

    return torch.cat((first, middle, last), dim=-1)


def encoding_coefficients(bin_edges, max_bins):
    """Prepare fixed interval coefficients from one 1-D edge tensor per feature.

    Return w and b of shape (n_features, max_bins) and a boolean
    single-bin mask of shape (n_features,). Store the last interval at -1.
    """

    if not bin_edges or max_bins < 1:
        raise ValueError("Expected bin edges and a positive max_bins")

    w = bin_edges[0].new_zeros(len(bin_edges), max_bins)
    b = torch.zeros_like(w)
    single_bin_mask = torch.zeros(len(bin_edges), dtype=torch.bool, device=w.device)

    for feature, edges in enumerate(bin_edges):
        n_bins = len(edges) - 1
        if not 1 <= n_bins <= max_bins or not torch.all(edges[1:] > edges[:-1]):
            raise ValueError("Expected increasing bin edges within max_bins")

        slopes = (edges[1:] - edges[:-1]).reciprocal()
        offsets = -edges[:-1] * slopes

        w[feature, : n_bins - 1] = slopes[:-1]
        b[feature, : n_bins - 1] = offsets[:-1]
        w[feature, -1], b[feature, -1] = slopes[-1], offsets[-1]
        single_bin_mask[feature] = n_bins == 1

    return w, b, single_bin_mask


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

        # For each model, compute coefficients from its list bin_edges
        # Stack w, b and single_bin_mask in model order and register as BufferPack.
        # Initialize linear_weight, linear_bias, encoding_weight (ParameterPack)
        # and output_mask (BufferPack). Shapes and initialization: README, part 2.

        if len(bin_edges) != pack_size or any(
            len(member_edges) != n_features for member_edges in bin_edges
        ):
            raise ValueError("Expected bin edges for every member and feature")

        coefficients = [encoding_coefficients(edges, max_bins) for edges in bin_edges]
        self.w, self.b, self.single_bin_mask = (
            BufferPack(torch.stack(values))
            for values in zip(*coefficients, strict=True)
        )

        shape = (pack_size, n_features, max_d_embedding)
        self.linear_weight = ParameterPack(self.w.new_empty(shape))
        self.linear_bias = ParameterPack(self.w.new_empty(shape))
        self.encoding_weight = ParameterPack(
            self.w.new_zeros(pack_size, n_features, max_bins, max_d_embedding)
        )

        for member, width in enumerate(d_embedding):
            bound = width**-0.5
            torch.nn.init.uniform_(self.linear_weight[member], -bound, bound)
            torch.nn.init.uniform_(self.linear_bias[member], -bound, bound)

        self.output_mask = BufferPack(
            torch.arange(max_d_embedding, device=self.w.device)[None]
            < torch.tensor(d_embedding, device=self.w.device)[:, None]
        )

    @property
    def pack_size(self):
        return self.linear_bias.shape[0]

    def get_output_shape(self) -> torch.Size:
        """Shape of one object: (n_features, max_d_embedding)."""
        return torch.Size(self.linear_bias.shape[1:])

    def forward(self, x, pack_idx=None):
        # Add the raw-value embedding and the encoding correction, then mask output channels.
        w, b, single, weight, bias, correction, mask = (
            value if pack_idx is None else value[pack_idx]
            for value in (
                self.w,
                self.b,
                self.single_bin_mask,
                self.linear_weight,
                self.linear_bias,
                self.encoding_weight,
                self.output_mask,
            )
        )

        encoding = piecewise_linear_encoding(x, w, b, single)
        residual = torch.einsum("kbft,kftd->kbfd", encoding, correction)
        output = x.unsqueeze(-1) * weight[:, None] + bias[:, None] + residual

        return output * mask[:, None, None]
