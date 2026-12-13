import math

import torch
from tabpackage.nn import CosineEmbeddingsPack, NumericalFeatureEmbeddingsPack

from tabpack import PiecewiseLinearEmbeddingsPack


class HybridEmbeddingsPack(NumericalFeatureEmbeddingsPack):
    def __init__(
        self,
        n_features,
        d_embedding,
        *,
        max_d_embedding=None,
        pack_size,
        init_scale,
        bin_edges,
        max_bins,
    ):
        super().__init__(pack_size=pack_size)
        self.cosine = CosineEmbeddingsPack(
            n_features,
            d_embedding,
            max_d_embedding=max_d_embedding,
            pack_size=pack_size,
            init_scale=init_scale,
        )
        self.ple = PiecewiseLinearEmbeddingsPack(
            n_features,
            d_embedding,
            max_d_embedding=max_d_embedding,
            pack_size=pack_size,
            bin_edges=bin_edges,
            max_bins=max_bins,
        )
        with torch.no_grad():
            self.ple.linear_weight.zero_()
            self.ple.linear_bias.zero_()

    @property
    def pack_size(self):
        return self.cosine.pack_size

    def get_output_shape(self):
        return self.cosine.get_output_shape()

    def forward(self, x, pack_idx=None):
        return self.cosine(x, pack_idx) + self.ple(x, pack_idx)


class GroupedHybridEmbeddingsPack(NumericalFeatureEmbeddingsPack):
    def __init__(
        self,
        n_features,
        d_embedding,
        *,
        max_d_embedding=None,
        pack_size,
        init_scale,
        bin_edges,
        max_bins,
        group_offsets=(0, 1),
        ple_scale=0.25,
    ):
        super().__init__(pack_size=pack_size)
        if not group_offsets or ple_scale < 0:
            raise ValueError(
                "Expected nonempty feature groups and nonnegative PLE scale"
            )
        self.group_offsets = tuple(group_offsets)
        self.ple_scale = ple_scale
        self.hybrid = HybridEmbeddingsPack(
            n_features,
            d_embedding,
            max_d_embedding=max_d_embedding,
            pack_size=pack_size,
            init_scale=init_scale,
            bin_edges=bin_edges,
            max_bins=max_bins,
        )
        self.grouped = CosineEmbeddingsPack(
            n_features,
            d_embedding,
            max_d_embedding=max_d_embedding,
            pack_size=pack_size,
            init_scale=init_scale,
        )

    @property
    def pack_size(self):
        return self.hybrid.pack_size

    def get_output_shape(self):
        return self.hybrid.get_output_shape()

    def forward(self, x, pack_idx=None):
        grouped = sum(torch.roll(x, -offset, -1) for offset in self.group_offsets)
        grouped = grouped / math.sqrt(len(self.group_offsets))
        return (
            self.hybrid.cosine(x, pack_idx)
            + self.ple_scale * self.hybrid.ple(x, pack_idx)
            + self.grouped(grouped, pack_idx)
        )
