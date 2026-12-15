"""Kumo Medium tensor core. One unpadded table.

Checkpoint names mirror NVIDIA's SDM; the computation uses only PyTorch.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from kumo_cache import embed_labels


def groups(columns, device=None):
    indices = torch.arange(columns, device=device)
    offsets = indices.new_tensor([0, 1, 3])
    return (indices[:, None] + offsets) % columns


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
            mean = x[:n].nanmean(dim=0).nan_to_num()
        x = torch.where(missing, mean, x)

        index = groups(x.size(1), x.device)
        categorical = cat[index]
        frequencies = torch.where(
            categorical[..., None], self.cat_freq.float(), self.num_freq.float()
        )
        phase = x[:, index, None].float() * frequencies
        fourier = torch.cat((phase.sin(), phase.cos()), dim=-1).to(
            self.num_lin.weight.dtype
        )

        weight = torch.where(
            categorical[..., None, None], self.cat_lin.weight.T, self.num_lin.weight.T
        )
        bias = torch.where(
            categorical[..., None], self.cat_lin.bias, self.num_lin.bias
        ).sum(dim=1)
        # Flatten the group so each column needs one projection and sum.
        projected = torch.bmm(fourier.transpose(0, 1).flatten(-2), weight.flatten(1, 2))
        projected = projected.transpose(0, 1) + bias.to(projected.dtype)
        return projected + self.nan_lin(missing[:, index].to(projected.dtype))


class Rotary(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("inv_freq", 100000 ** (-torch.arange(0, width, 2) / width))

    def forward(self, x):
        positions = torch.arange(x.size(-3), dtype=torch.float32, device=x.device)
        angles = positions[:, None] * self.inv_freq
        cos = angles.cos().unsqueeze(-2).to(x.dtype)
        sin = angles.sin().unsqueeze(-2).to(x.dtype)
        left, right = x.chunk(2, dim=-1)
        return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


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
        # A batch dimension lets SDPA use fused kernels for single tables as well.
        unbatched = x.ndim == 2
        if unbatched:
            x, memory = x.unsqueeze(0), memory.unsqueeze(0)
        heads = self.h if kv_heads is None else kv_heads
        width = x.size(-1)
        head_dim = width // self.h
        kv_width = heads * head_dim
        attn = self.attn
        q_weight, k_weight, v_weight = attn.qkv_lin.weight.split(width)
        q_bias, k_bias, v_bias = attn.qkv_lin.bias.split(width)
        query = F.linear(self.query_norm(x), q_weight, q_bias)
        normalized_memory = self.key_value_norm(memory)
        key = F.linear(normalized_memory, k_weight[:kv_width], k_bias[:kv_width])
        value = F.linear(normalized_memory, v_weight[:kv_width], v_bias[:kv_width])

        query = attn.query_transform(query.unflatten(-1, (self.h, head_dim)))
        key = attn.key_transform(key.unflatten(-1, (heads, head_dim)))
        value = value.unflatten(-1, (heads, head_dim))
        scaling = getattr(attn.sdpa, "query_scaling", None)
        if scaling is not None:
            scale = math.log(max(memory.size(-2), 1)) * scaling.head_scale[:, None]
            scaled_query = query * scale.to(query.dtype)
            if hasattr(scaling, "gate"):
                scaled_query = scaled_query * (1 + scaling.gate(query).tanh())
            query = scaled_query

        query = query.transpose(-3, -2)
        key = key.transpose(-3, -2).to(value.dtype)
        value = value.transpose(-3, -2)
        # Each KV head serves consecutive query heads. Fold them into the query
        # sequence so standard SDPA can reuse K/V on CPU and CUDA.
        query_length = x.size(-2)
        grouped_length = self.h // heads * query_length
        query = query.reshape(*query.shape[:-3], heads, grouped_length, head_dim)
        query = query.to(value.dtype)
        attended = F.scaled_dot_product_attention(query, key, value)
        attended = attended.reshape(
            *attended.shape[:-3], self.h, query_length, head_dim
        )
        attended = attended.transpose(-3, -2).flatten(-2)
        output = x + attn.out_lin(attended)
        output = output + self.mlp(output)
        return output.squeeze(0) if unbatched else output


class Induced(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.inducing_points = nn.Parameter(torch.randn(d, d) * 0.02)
        self.inducing_block = Block(d, heads=4, scale=True)
        self.output_block = Block(d, heads=4, scale=False)

    def forward(self, columns, n):
        columns = columns.transpose(0, 1)
        inducing = self.inducing_points.expand(columns.size(0), -1, -1)
        summaries = self.inducing_block(inducing, columns[:, :n])
        return self.output_block(columns, summaries).transpose(0, 1)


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
        labels = embed_labels(encoder, y).to(cells.dtype)
        cells = torch.cat((cells[:n] + labels[:, None], cells[n:]), dim=0)
        readout = encoder.readout_token.to(cells.dtype).expand(len(x), -1, -1)
        n_readout = readout.size(1)
        for index, (column_block, row_block) in enumerate(
            zip(encoder.col_blocks, encoder.row_blocks, strict=True)
        ):
            cells = column_block(cells, n)
            tokens = torch.cat((readout, cells), dim=1)
            if index + 1 == len(encoder.row_blocks):
                readout = row_block(readout, tokens)
            else:
                tokens = row_block(tokens, tokens)
                readout, cells = tokens[:, :n_readout], tokens[:, n_readout:]
        return self.row_project(encoder.norm(readout).flatten(1))

    def icl(self, rows, y):
        icl = self.icl_block
        n = len(y)
        context = rows[:n] + embed_labels(icl, y).to(rows.dtype)
        query = rows[n:]
        for index, layer in enumerate(icl.layers):
            query = layer(query, context, kv_heads=2)
            if index + 1 < len(icl.layers):
                context = layer(context, context)
        return icl.head(icl.norm(query))

    def forward(self, x, y, categorical):
        return self.icl(self.encoder(x, y, categorical), y)

    @classmethod
    def load(cls, path, classification=False, device="cpu"):
        with torch.device("meta"):
            model = cls(classification)
        state = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True, assign=True)
        return model.eval()
