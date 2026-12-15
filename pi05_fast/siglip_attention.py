"""Two-image SigLIP attention for gfx1151, inference only."""

import torch
import triton
import triton.language as tl
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


@triton.jit
def _siglip_attention(Q, K, V, Out, STRIDE: tl.constexpr, SCALE: tl.constexpr):
    bh = tl.program_id(1)
    base = (bh // 16) * 256 * STRIDE + (bh % 16) * 72
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    # Split the head into 64 + 8 to avoid padding each WMMA dot to 128.
    d = tl.arange(0, 64)
    tail = 64 + tl.arange(0, 16)
    q = tl.load(Q + base + rows[:, None] * STRIDE + d[None, :])
    qt = tl.load(Q + base + rows[:, None] * STRIDE + tail[None, :], tail[None, :] < 72, 0.0)
    maximum = tl.full((64,), -float("inf"), tl.float32)
    denom = tl.full((64,), 0.0, tl.float32)
    acc = tl.full((64, 64), 0.0, tl.float32)
    acc_tail = tl.full((64, 16), 0.0, tl.float32)
    for start in tl.static_range(0, 256, 32):
        cols = start + tl.arange(0, 32)
        k = tl.load(K + base + cols[None, :] * STRIDE + d[:, None])
        v = tl.load(V + base + cols[:, None] * STRIDE + d[None, :])
        kt = tl.load(K + base + cols[None, :] * STRIDE + tail[:, None], tail[:, None] < 72, 0.0)
        vt = tl.load(V + base + cols[:, None] * STRIDE + tail[None, :], tail[None, :] < 72, 0.0)
        scores = tl.dot(qt, kt, tl.dot(q, k))
        new_maximum = tl.maximum(maximum, tl.max(scores, 1) * SCALE)
        weights = tl.exp2(scores * SCALE - new_maximum[:, None])
        prob = weights.to(tl.bfloat16)
        if start == 0:
            denom = tl.sum(weights, 1)
            acc = tl.dot(prob, v)
            acc_tail = tl.dot(prob, vt)
        else:
            factor = tl.exp2(maximum - new_maximum)
            denom = denom * factor + tl.sum(weights, 1)
            acc = tl.dot(prob, v, acc * factor[:, None])
            acc_tail = tl.dot(prob, vt, acc_tail * factor[:, None])
        maximum = new_maximum
    out = Out + (bh // 16) * 256 * 1152 + (bh % 16) * 72 + rows[:, None] * 1152
    tl.store(out + d[None, :], acc / denom[:, None])
    tl.store(out + tail[None, :], acc_tail / denom[:, None], tail[None, :] < 72)


@torch.library.custom_op("pi05::siglip_attention_72", mutates_args=(), tags=torch.Tag.flexible_layout)
def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # Inductor can combine the three projections after tracing. Inspect the
    # actual row pitch here, not the separate projections' pre-freezing strides.
    stride = q.stride(2)
    if not all(
        t.shape == (2, 16, 256, 72)
        and t.stride() == (256 * stride, 72, stride, 1)
        and t.dtype == torch.bfloat16
        and t.device == q.device
        for t in (q, k, v)
    ):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous()
    out = q.new_empty((2, 256, 16, 72))
    with torch.cuda.device(q.device):
        _siglip_attention[(4, 32)](
            q, k, v, out, stride, 72**-0.5 * 1.4426950408889634, num_warps=4, num_stages=1
        )
    return out


@_attention.register_fake
def _attention_fake(q, k, v):
    return q.new_empty((q.shape[0], q.shape[2], q.shape[1], q.shape[3]))


def _vision_attention(module, query, key, value, attention_mask, *, is_causal, scaling, dropout, **kwargs):
    if (
        not module.training and not torch.is_grad_enabled() and query.is_cuda
        and query.shape == (2, 16, 256, 72) and query.dtype == torch.bfloat16
        and attention_mask is None and not is_causal and not dropout and scaling == 72**-0.5
    ):
        return _attention(query, key, value), None
    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module, query, key, value, attention_mask, is_causal=is_causal, scaling=scaling, dropout=dropout, **kwargs
    )


def install_siglip_attention(vision_tower) -> None:
    if vision_tower.config._attn_implementation != "sdpa":
        raise ValueError("PI05_SIGLIP_ATTN=1 requires SigLIP SDPA")
    ALL_ATTENTION_FUNCTIONS.register("pi05_siglip", _vision_attention)
    vision_tower.config._attn_implementation = "pi05_siglip"
