"""The Materialistic network split into three exportable parts.

The upstream model (src/models/transformer.py in prafull7/materialistic) runs
everything for every click. For an interactive page it is split so the
expensive part runs once per image:

  Encoder    image -> four context maps (DINO ViT-B/8 blocks 3, 6, 9, 12 +
             readout projection + 1x1 conv + upsampling). Click-independent.
  Reference  context maps + query pixel -> four reference embeddings.
  Decoder    context maps + reference embeddings -> per-pixel scores in [0, 1]
             (sigmoid cross-attention, DPT-style fusion, per-pixel MLP).

Every part reuses the upstream modules and weights; the math is unchanged.
Two things differ only in how they are written, so that the graphs accept any
image size (sides multiples of 8):

* Spatial sizes are read from the tensors instead of being hard-coded for
  512x512 inputs.
* DINO interpolates its 28x28 positional embedding with bicubic upsampling and
  scale (n/8 + 0.1)/28, a value ONNX cannot carry as a dynamic shape. Bicubic
  interpolation is linear, so it is written as two matrix products with weight
  matrices computed outside the graph (bicubic_matrix below, mirrored in
  js/posembed.js). The result is identical to torch.nn.functional.interpolate.
* DINO's self-attention is computed in query chunks so no single buffer holds
  the full attention matrix (WebGPU limits buffer sizes). Softmax is per row,
  so this changes nothing numerically.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn

STRIDES = (2, 4, 8, 8)  # pixel stride of the four context maps
POS_GRID = 28  # DINO ViT-B/8 positional embedding grid (224 / 8)


def load_upstream_network(upstream_dir: str, checkpoint: str) -> nn.Module:
    """Builds upstream Transformer() and loads the released checkpoint."""
    sys.path.insert(0, os.path.abspath(upstream_dir))
    if not hasattr(nn, "quantized") or not hasattr(nn.quantized, "FloatFunctional"):
        import torch.ao.nn.quantized as aoq  # moved in recent PyTorch releases
        nn.quantized = aoq
    from src.models.transformer import Transformer

    net = Transformer()  # fetches DINO code (and its weights) through torch.hub
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = {}
    for k, v in blob["state_dict"].items():
        if k.startswith("net."):
            state[k[len("net."):]] = v
    net.load_state_dict(state, strict=True)
    return net.eval()


def bicubic_matrix(out_size: int, in_size: int = POS_GRID) -> np.ndarray:
    """Weights W (out_size x in_size) such that W @ v equals DINO's bicubic resize of v.

    Mirrors PyTorch upsample_bicubic2d with align_corners=False, a given
    scale factor s = (out_size + 0.1) / in_size, A = -0.75 and clamped borders.
    """
    a = -0.75
    scale = (out_size + 0.1) / in_size
    m = np.zeros((out_size, in_size), dtype=np.float64)
    for i in range(out_size):
        src = (i + 0.5) / scale - 0.5
        x0 = math.floor(src)
        t = src - x0
        w = (
            ((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a,
            ((a + 2) * t - (a + 3)) * t * t + 1,
            ((a + 2) * (1 - t) - (a + 3)) * (1 - t) * (1 - t) + 1,
            ((a * (2 - t) - 5 * a) * (2 - t) + 8 * a) * (2 - t) - 4 * a,
        )
        for k in range(4):
            m[i, min(max(x0 - 1 + k, 0), in_size - 1)] += w[k]
    return m.astype(np.float32)


class _Add(nn.Module):
    """Stand-in for nn.quantized.FloatFunctional, which the model uses only for a + b."""

    def add(self, a, b):
        return a + b


def _replace_float_functional(module: nn.Module):
    for m in module.modules():
        if hasattr(m, "skip_add"):
            m.skip_add = _Add()


class Encoder(nn.Module):
    def __init__(self, net: nn.Module, query_chunks: int = 128):
        super().__init__()
        self.dino = net.dino_model
        self.spatial = nn.ModuleList([net.spatial_transform_1, net.spatial_transform_2,
                                      net.spatial_transform_3, net.spatial_transform_4])
        self.query_chunks = query_chunks
        self.taps = (2, 5, 8, 11)  # blocks hooked by the upstream model

    def _attention(self, attn: nn.Module, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        heads = attn.num_heads
        qkv = attn.qkv(x).reshape(b, n, 3, heads, c // heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        kt = k.transpose(-2, -1)
        outs = []
        for i in range(self.query_chunks):
            s, e = (n * i) // self.query_chunks, (n * (i + 1)) // self.query_chunks
            a = ((q[:, :, s:e] @ kt) * attn.scale).softmax(dim=-1)
            outs.append(a @ v)
        y = torch.cat(outs, dim=2).transpose(1, 2).reshape(b, n, c)
        return attn.proj(y)

    def forward(self, image, interp_h, interp_w):
        d = self.dino
        x = d.patch_embed.proj(image)  # (1, 768, h, w)
        h, w = x.shape[2], x.shape[3]
        dim = x.shape[1]
        x = x.flatten(2).transpose(1, 2)

        # Positional embedding: bicubic resize of the 28x28 grid, as matrix products.
        grid = d.pos_embed[:, 1:].reshape(POS_GRID, POS_GRID * dim)
        pos = (interp_h @ grid).reshape(h, POS_GRID, dim).permute(0, 2, 1)  # (h, dim, 28)
        pos = (pos @ interp_w.transpose(0, 1)).permute(0, 2, 1).reshape(1, h * w, dim)
        pos = torch.cat([d.pos_embed[:, :1], pos], dim=1)
        x = torch.cat([d.cls_token, x], dim=1) + pos

        acts = []
        for i, blk in enumerate(d.blocks):
            x = x + self._attention(blk.attn, blk.norm1(x))
            x = x + blk.mlp(blk.norm2(x))
            if i in self.taps:
                acts.append(x)

        ctxs = []
        for act, st in zip(acts, self.spatial):
            # st = [ProjectReadout, Unflatten, Conv1x1, (Upsample)]
            t = st[0](act).transpose(1, 2).reshape(1, dim, h, w)
            for m in list(st)[2:]:
                t = m(t)
            ctxs.append(t)
        return tuple(ctxs)


class Reference(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.cross = nn.ModuleList([net.cross_attention_1, net.cross_attention_2,
                                    net.cross_attention_3, net.cross_attention_4])

    def forward(self, ctx1, ctx2, ctx3, ctx4, point):
        """point: int64 (2,) = (row, col) in pixels of the encoded image."""
        row, col = point[0:1], point[1:2]
        refs = []
        for ctx, ca, s in zip((ctx1, ctx2, ctx3, ctx4), self.cross, STRIDES):
            pr, pc = torch.div(row, s, rounding_mode="floor"), torch.div(col, s, rounding_mode="floor")
            idx = pr * ctx.shape[3] + pc
            e = ca.LayerNorm(torch.index_select(ctx.flatten(2)[0], 1, idx).transpose(0, 1))  # (1, C)
            # Same as upstream local_pixel_coord(): position inside the patch, in [-1, 1].
            denom = (s - 1) / 2.0 + 1e-4
            local = torch.stack([(row - (pr * s + (s - 1) / 2.0)) / denom,
                                 (col - (pc * s + (s - 1) / 2.0)) / denom], dim=1).to(e.dtype)
            refs.append(ca.get_reference_embedding.reference_feature_extractor(torch.cat([e, local], dim=1)))
        return tuple(refs)


class Decoder(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        _replace_float_functional(net)
        self.cross = nn.ModuleList([net.cross_attention_1, net.cross_attention_2,
                                    net.cross_attention_3, net.cross_attention_4])
        self.fusion = nn.ModuleList([net.fusion_1, net.fusion_2, net.fusion_3, net.fusion_4])
        self.out_conv = net.out_conv

    def forward(self, ctx1, ctx2, ctx3, ctx4, ref1, ref2, ref3, ref4):
        maps = []
        for ctx, ref, ca in zip((ctx1, ctx2, ctx3, ctx4), (ref1, ref2, ref3, ref4), self.cross):
            c, hl, wl = ctx.shape[1], ctx.shape[2], ctx.shape[3]
            nh, hc = ca.num_heads, ca.head_channels
            emb = ca.LayerNorm(ctx.flatten(2).transpose(1, 2))  # (1, N, C)
            q = ca.query(ref).reshape(1, 1, nh, hc).permute(0, 2, 1, 3)
            k = ca.key(emb).reshape(1, hl * wl, nh, hc).permute(0, 2, 1, 3)
            v = ca.value(emb).reshape(1, hl * wl, nh, hc).permute(0, 2, 1, 3)
            attn = torch.sigmoid((q @ k.transpose(-2, -1)) * ca.scale)  # (1, nh, 1, N)
            x = (attn.transpose(-1, -2) * v).permute(0, 2, 1, 3).reshape(1, hl * wl, nh * hc)
            x = ca.out_norm(ca.out(x))
            maps.append(x.transpose(1, 2).reshape(1, c, hl, wl))
        f1, f2, f3, f4 = self.fusion
        p4 = f4(maps[3])
        p3 = f3(maps[2], p4)
        p2 = f2(maps[1], p3)
        p1 = f1(maps[0], p2)
        return torch.sigmoid(self.out_conv(p1.permute(0, 2, 3, 1))[..., 0])  # (1, H, W)
