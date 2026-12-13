"""Kumo Medium tensor core. One unpadded table.

Checkpoint names mirror NVIDIA's SDM; the computation uses only PyTorch.
"""

import torch
from torch import nn
from torch.nn import functional as F


def groups(columns, device=None):
    if columns < 1:
        raise ValueError("Expected at least one column")

    return (
        torch.arange(columns, device=device)[:, None]
        + torch.tensor([0, 1, 3], device=device)
    ) % columns


class Cells(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.num_freq = nn.Parameter(torch.randn(3, 32))
        self.cat_freq = nn.Parameter(torch.randn(3, 32))
        self.num_lin, self.cat_lin = nn.Linear(64, d), nn.Linear(64, d)
        self.nan_lin = nn.Linear(3, d, bias=False)

    def forward(self, x, n, cat, mean=None):
        missing = x.isnan()
        if mean is None:
            mean = x[:n].nanmean(0).nan_to_num()

        values = torch.where(missing, mean, x)
        indices = groups(x.shape[1], x.device)
        categorical = cat[indices]

        frequencies = torch.where(categorical[..., None], self.cat_freq, self.num_freq)
        angles = values[:, indices, None] * frequencies
        fourier = torch.cat((angles.sin(), angles.cos()), dim=-1)

        embeddings = torch.where(
            categorical[..., None], self.cat_lin(fourier), self.num_lin(fourier)
        ).sum(-2)

        return embeddings + self.nan_lin(missing[:, indices].to(embeddings.dtype))


class Rotary(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("inv_freq", 100000 ** (-torch.arange(0, width, 2) / width))

    def forward(self, x):
        positions = torch.arange(x.shape[-3], device=x.device, dtype=torch.float32)
        angles = positions[:, None] * self.inv_freq
        cosine, sine = angles.cos().to(x.dtype), angles.sin().to(x.dtype)

        left, right = x.chunk(2, dim=-1)
        return torch.cat(
            (
                left * cosine[:, None] - right * sine[:, None],
                right * cosine[:, None] + left * sine[:, None],
            ),
            dim=-1,
        )


class Block(nn.Module):
    def __init__(self, d, heads, scale, rotary=False):
        super().__init__()
        self.h = heads
        self.query_norm, self.key_value_norm = nn.RMSNorm(d), nn.RMSNorm(d)
        a = self.attn = nn.Module()
        a.qkv_lin, a.out_lin = nn.Linear(d, 3 * d), nn.Linear(d, d)
        for name in ("query_transform", "key_transform"):
            ops = [Rotary(d // heads)] if rotary else []
            setattr(
                a,
                name,
                nn.Sequential(
                    *ops, nn.RMSNorm(d // heads, eps=1e-6, elementwise_affine=False)
                ),
            )
        a.sdpa = nn.Module()
        if scale:
            s = a.sdpa.query_scaling = nn.Module()
            s.head_scale = nn.Parameter(torch.rand(heads))
            if rotary:
                s.gate = nn.Sequential(
                    nn.Linear(d // heads, 64), nn.GELU(), nn.Linear(64, d // heads)
                )
        self.mlp = nn.Sequential(
            nn.RMSNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )

    def forward(self, x, memory, kv_heads=None):
        attention = self.attn
        width = x.shape[-1]
        weight, bias = attention.qkv_lin.weight, attention.qkv_lin.bias

        query = F.linear(self.query_norm(x), weight[:width], bias[:width])
        key, value = F.linear(
            self.key_value_norm(memory), weight[width:], bias[width:]
        ).chunk(2, dim=-1)

        query = attention.query_transform(query.unflatten(-1, (self.h, -1)))
        key = attention.key_transform(key.unflatten(-1, (self.h, -1)))
        value = value.unflatten(-1, (self.h, -1))

        if hasattr(attention.sdpa, "query_scaling"):
            scaling = attention.sdpa.query_scaling
            factor = query.new_tensor(max(memory.shape[-2], 1)).log()
            scaled = query * factor * scaling.head_scale[:, None]
            if hasattr(scaling, "gate"):
                scaled = scaled * (1 + scaling.gate(query).tanh())
            query = scaled

        if kv_heads is not None:
            if not 0 < kv_heads <= self.h or self.h % kv_heads:
                raise ValueError("kv_heads must divide the number of query heads")

            key = key[..., :kv_heads, :].repeat_interleave(self.h // kv_heads, -2)
            value = value[..., :kv_heads, :].repeat_interleave(self.h // kv_heads, -2)

        output = (
            F.scaled_dot_product_attention(
                query.transpose(-3, -2), key.transpose(-3, -2), value.transpose(-3, -2)
            )
            .transpose(-3, -2)
            .flatten(-2)
        )

        output = x + attention.out_lin(output)
        return output + self.mlp(output)


class Induced(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.inducing_points = nn.Parameter(torch.randn(d, d) * 0.02)
        self.inducing_block = Block(d, heads=4, scale=True)
        self.output_block = Block(d, heads=4, scale=False)

    def forward(self, columns, n):
        inducing = self.inducing_points.expand(*columns.shape[:-2], -1, -1)
        summaries = self.inducing_block(inducing, columns[..., :n, :])

        return self.output_block(columns, summaries)


class KumoMedium(nn.Module):
    def __init__(self, classification=False):
        super().__init__()
        r = self.row_embedding = nn.Module()
        i = self.icl_block = nn.Module()
        width, depth = 256, 6
        for mod, d in ((r, width), (i, 512)):
            if classification:
                mod.y_emb = nn.Embedding(10, d)
            else:
                mod.y_lin = nn.Linear(1, d, bias=False)
            mod.norm = nn.RMSNorm(d)

        # this is encoder
        r.cell_embedding = Cells(width)
        r.readout_token = nn.Parameter(torch.randn(4, width) * 0.02)
        r.col_blocks = nn.ModuleList(Induced(width) for _ in range(depth))
        r.row_blocks = nn.ModuleList(
            Block(width, heads=4, scale=True, rotary=True) for _ in range(depth)
        )

        # this is the ICL transformer
        self.row_project = nn.Linear(1024, 512)
        i.layers = nn.ModuleList(Block(512, 8, True) for _ in range(24))
        i.head = nn.Sequential(
            nn.Linear(512, 1024),
            nn.GELU(),
            nn.Linear(1024, 10 if classification else 999),
        )

    def encoder(self, x, y, categorical):
        encoder = self.row_embedding
        n = len(y)
        cells = encoder.cell_embedding(x, n, categorical)
        labels = (
            encoder.y_emb(y.long())
            if hasattr(encoder, "y_emb")
            else encoder.y_lin(y[:, None])
        )

        cells = torch.cat((cells[:n] + labels[:, None], cells[n:]), dim=0)
        readout = encoder.readout_token.expand(len(x), -1, -1)

        for index, (column_block, row_block) in enumerate(
            zip(encoder.col_blocks, encoder.row_blocks, strict=True)
        ):
            cells = column_block(cells.transpose(0, 1), n).transpose(0, 1)

            tokens = torch.cat((readout, cells), dim=1)
            last = index == len(encoder.row_blocks) - 1
            output = row_block(readout if last else tokens, tokens)
            readout = output[:, :4]
            if not last:
                cells = output[:, 4:]

        return self.row_project(encoder.norm(readout).flatten(1))

    def icl(self, rows, y):
        icl = self.icl_block
        n = len(y)
        labels = icl.y_emb(y.long()) if hasattr(icl, "y_emb") else icl.y_lin(y[:, None])
        rows = torch.cat((rows[:n] + labels, rows[n:]), dim=0)

        for index, layer in enumerate(icl.layers):
            memory = rows[:n]
            query = layer(rows[n:], memory, kv_heads=2)

            if index == len(icl.layers) - 1:
                rows = query
            else:
                rows = torch.cat((layer(memory, memory), query), dim=0)

        return icl.head(icl.norm(rows))

    def forward(self, x, y, categorical):
        return self.icl(self.encoder(x, y, categorical), y)

    @classmethod
    def load(cls, path, classification=False, device="cpu"):
        with torch.device("meta"):
            model = cls(classification)
        state = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True, assign=True)
        return model.eval()
