"""
PointWorld attention backend.

Uses FlashAttention when available.
Falls back to PyTorch SDPA otherwise.
"""

import torch
import torch.nn.functional as F

try:

    from flash_attn.flash_attn_interface import (
        flash_attn_varlen_qkvpacked_func as _flash_attention
    )

except (ImportError, OSError):

    _flash_attention = None


ATTENTION_BACKEND = (
    "FlashAttention"
    if _flash_attention is not None
    else "PyTorch SDPA"
)


def flash_attn_varlen_qkvpacked_func(
    qkv,
    cu_seqlens,
    max_seqlen,
    dropout_p=0.0,
    softmax_scale=None
):

    # Preserve the original backend when available.

    if _flash_attention is not None and qkv.is_cuda:

        return _flash_attention(
            qkv,
            cu_seqlens,
            max_seqlen=max_seqlen,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale
        )

    # PyTorch SDPA fallback.

    boundaries = cu_seqlens.detach().cpu().tolist()

    outputs = []

    for start, end in zip(
        boundaries[:-1],
        boundaries[1:]
    ):

        if start == end:
            continue

        # Input shape:
        # (sequence_length, 3, heads, head_dim)

        patch = qkv[start:end]

        query, key, value = patch.unbind(dim=1)

        # SDPA expects:
        # (batch, heads, sequence_length, head_dim)

        query = query.transpose(0, 1).unsqueeze(0).contiguous()

        key = key.transpose(0, 1).unsqueeze(0).contiguous()

        value = value.transpose(0, 1).unsqueeze(0).contiguous()

        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=dropout_p,
            is_causal=False,
            scale=softmax_scale
        )

        # Restore original packed layout:
        # (sequence_length, heads, head_dim)

        output = (
            output.squeeze(0)
            .transpose(0, 1)
            .contiguous()
        )

        outputs.append(output)

    if not outputs:

        return qkv.new_empty(
            (0, qkv.shape[2], qkv.shape[3])
        )

    return torch.cat(outputs, dim=0)