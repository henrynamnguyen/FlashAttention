# problem_8.py
import torch
import triton
import triton.language as tl
import math
from typing import Optional

@triton.jit
def _flash_attention_forward_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr, L_ptr,
    q_stride_b, q_stride_h, q_stride_s,
    k_stride_b, k_stride_h, k_stride_s,
    v_stride_b, v_stride_h, v_stride_s,
    softmax_scale,
    SEQ_LEN,
    N_Q_HEADS,
    N_KV_HEADS,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Forward kernel with GQA support that saves logsumexp (in base 2) for backward."""
    q_block_idx = tl.program_id(axis=0)
    batch_head_idx = tl.program_id(axis=1)
    
    batch_idx = batch_head_idx // N_Q_HEADS
    q_head_idx = batch_head_idx % N_Q_HEADS
    
    num_groups = N_Q_HEADS // N_KV_HEADS
    kv_head_idx = q_head_idx // num_groups
    
    m_i = tl.full([BLOCK_M], -float('inf'), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    
    q_offsets = q_block_idx * BLOCK_M + tl.arange(0, BLOCK_M)
    q_ptrs = Q_ptr + batch_idx * q_stride_b + q_head_idx * q_stride_h + \
             (q_offsets[:, None] * q_stride_s + tl.arange(0, HEAD_DIM)[None, :])
    q_block = tl.load(q_ptrs, mask=q_offsets[:, None] < SEQ_LEN, other=0.0)
    
    qk_scale = softmax_scale * 1.44269504
    
    num_k_blocks = tl.cdiv(q_block_idx * BLOCK_M + BLOCK_M, BLOCK_N)
    
    for k_block_idx in range(num_k_blocks):
        k_offsets = k_block_idx * BLOCK_N + tl.arange(0, BLOCK_N)
        k_ptrs = K_ptr + batch_idx * k_stride_b + kv_head_idx * k_stride_h + \
                 (k_offsets[:, None] * k_stride_s + tl.arange(0, HEAD_DIM)[None, :])
        v_ptrs = V_ptr + batch_idx * v_stride_b + kv_head_idx * v_stride_h + \
                 (k_offsets[:, None] * v_stride_s + tl.arange(0, HEAD_DIM)[None, :])
        
        k_block = tl.load(k_ptrs, mask=k_offsets[:, None] < SEQ_LEN, other=0.0)
        v_block = tl.load(v_ptrs, mask=k_offsets[:, None] < SEQ_LEN, other=0.0)
        
        scores = tl.dot(q_block, tl.trans(k_block)) * qk_scale
        
        causal_mask = q_offsets[:, None] >= k_offsets[None, :]
        scores = tl.where(causal_mask, scores, -float('inf'))
        
        m_ij = tl.max(scores, axis=1)
        m_i_new = tl.maximum(m_i, m_ij)
        p = tl.math.exp2(scores - m_i_new[:, None])
        l_ij = tl.sum(p, axis=1)
        
        alpha = tl.math.exp2(m_i - m_i_new)
        l_i_new = alpha * l_i + l_ij
        
        acc = acc * alpha[:, None] + tl.dot(p.to(q_block.dtype), v_block)
        m_i = m_i_new
        l_i = l_i_new
    
    l_i_safe = tl.where(l_i == 0, 1.0, l_i)
    acc = acc / l_i_safe[:, None]
    
    o_ptrs = O_ptr + batch_idx * q_stride_b + q_head_idx * q_stride_h + \
             (q_offsets[:, None] * q_stride_s + tl.arange(0, HEAD_DIM)[None, :])
    tl.store(o_ptrs, acc.to(O_ptr.dtype.element_ty), mask=q_offsets[:, None] < SEQ_LEN)
    
    logsumexp_log2 = m_i + tl.log2(l_i_safe)
    l_ptrs = L_ptr + batch_idx * N_Q_HEADS * SEQ_LEN + q_head_idx * SEQ_LEN + q_offsets
    tl.store(l_ptrs, logsumexp_log2, mask=q_offsets < SEQ_LEN)


@triton.jit
def _flash_attention_backward_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr, dO_ptr, L_ptr,
    dQ_ptr, dK_ptr, dV_ptr,
    q_stride_b, q_stride_h, q_stride_s,
    k_stride_b, k_stride_h, k_stride_s,
    v_stride_b, v_stride_h, v_stride_s,
    softmax_scale,
    SEQ_LEN,
    N_Q_HEADS,
    N_KV_HEADS,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Backward kernel with GQA support using recomputation."""
    q_block_idx = tl.program_id(axis=0)
    batch_head_idx = tl.program_id(axis=1)
    
    batch_idx = batch_head_idx // N_Q_HEADS
    q_head_idx = batch_head_idx % N_Q_HEADS
    
    num_groups = N_Q_HEADS // N_KV_HEADS
    kv_head_idx = q_head_idx // num_groups
    
    q_offsets = q_block_idx * BLOCK_M + tl.arange(0, BLOCK_M)
    q_ptrs = Q_ptr + batch_idx * q_stride_b + q_head_idx * q_stride_h + (q_offsets[:, None] * q_stride_s + tl.arange(0, HEAD_DIM)[None, :])
    q_block = tl.load(q_ptrs, mask=q_offsets[:, None] < SEQ_LEN, other=0.0)
    
    o_ptrs = O_ptr + batch_idx * q_stride_b + q_head_idx * q_stride_h + (q_offsets[:, None] * q_stride_s + tl.arange(0, HEAD_DIM)[None, :])
    do_ptrs = dO_ptr + batch_idx * q_stride_b + q_head_idx * q_stride_h + (q_offsets[:, None] * q_stride_s + tl.arange(0, HEAD_DIM)[None, :])
    o_block = tl.load(o_ptrs, mask=q_offsets[:, None] < SEQ_LEN, other=0.0)
    do_block = tl.load(do_ptrs, mask=q_offsets[:, None] < SEQ_LEN, other=0.0)
    
    lse_ptrs = L_ptr + batch_idx * N_Q_HEADS * SEQ_LEN + q_head_idx * SEQ_LEN + q_offsets
    lse_i_log2 = tl.load(lse_ptrs, mask=q_offsets < SEQ_LEN, other=0.0)
    
    delta = tl.sum((do_block * o_block).to(tl.float32), axis=1)
    dq_acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    
    num_k_blocks = tl.cdiv(q_block_idx * BLOCK_M + BLOCK_M, BLOCK_N)
    
    qk_scale = softmax_scale * 1.44269504
    
    for k_block_idx in range(num_k_blocks):
        k_offsets = k_block_idx * BLOCK_N + tl.arange(0, BLOCK_N)
        k_ptrs = K_ptr + batch_idx * k_stride_b + kv_head_idx * k_stride_h + (k_offsets[:, None] * k_stride_s + tl.arange(0, HEAD_DIM)[None, :])
        v_ptrs = V_ptr + batch_idx * v_stride_b + kv_head_idx * v_stride_h + (k_offsets[:, None] * v_stride_s + tl.arange(0, HEAD_DIM)[None, :])
        
        k_block = tl.load(k_ptrs, mask=k_offsets[:, None] < SEQ_LEN, other=0.0)
        v_block = tl.load(v_ptrs, mask=k_offsets[:, None] < SEQ_LEN, other=0.0)
        
        scores = tl.dot(q_block, tl.trans(k_block)) * qk_scale
        
        causal_mask = q_offsets[:, None] >= k_offsets[None, :]
        scores = tl.where(causal_mask, scores, -float('inf'))
        
        p = tl.math.exp2(scores - lse_i_log2[:, None])
        
        dv_scaled = tl.dot(do_block, tl.trans(v_block))
        ds = p * (dv_scaled - delta[:, None])
        
        dq_acc += tl.dot(ds.to(k_block.dtype), k_block)
        
        dk_block = tl.dot(tl.trans(ds.to(q_block.dtype)), q_block)
        dv_block = tl.dot(tl.trans(p.to(do_block.dtype)), do_block)
        
        dk_ptrs = dK_ptr + batch_idx * k_stride_b + kv_head_idx * k_stride_h + (k_offsets[:, None] * k_stride_s + tl.arange(0, HEAD_DIM)[None, :])
        dv_ptrs = dV_ptr + batch_idx * v_stride_b + kv_head_idx * v_stride_h + (k_offsets[:, None] * v_stride_s + tl.arange(0, HEAD_DIM)[None, :])
        
        # --- FIX: Scale dK before accumulating ---
        tl.atomic_add(dk_ptrs, dk_block * softmax_scale, mask=k_offsets[:, None] < SEQ_LEN)
        tl.atomic_add(dv_ptrs, dv_block, mask=k_offsets[:, None] < SEQ_LEN)
    
    dq_acc *= softmax_scale
    dq_ptrs = dQ_ptr + batch_idx * q_stride_b + q_head_idx * q_stride_h + (q_offsets[:, None] * q_stride_s + tl.arange(0, HEAD_DIM)[None, :])
    tl.store(dq_ptrs, dq_acc.to(dQ_ptr.dtype.element_ty), mask=q_offsets[:, None] < SEQ_LEN)


class FlashAttention2Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, is_causal=True, softmax_scale: Optional[float] = None):
        batch, n_heads, seq_len, head_dim = q.shape
        n_kv_heads = k.shape[1]
        assert is_causal, "This kernel only supports causal attention"
        assert n_heads % n_kv_heads == 0, "num_attention_heads must be divisible by num_kv_heads"

        if softmax_scale is None:
            softmax_scale = 1.0 / math.sqrt(head_dim)

        o = torch.empty_like(q)
        M = torch.empty((batch, n_heads, seq_len), device=q.device, dtype=torch.float32)

        BLOCK_M, BLOCK_N = 128, 64
        grid = (triton.cdiv(seq_len, BLOCK_M), batch * n_heads)
        
        _flash_attention_forward_kernel[grid](
            q, k, v, o, M,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            softmax_scale,
            seq_len,
            n_heads,
            n_kv_heads,
            HEAD_DIM=head_dim,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )

        ctx.save_for_backward(q, k, v, o, M)
        ctx.softmax_scale = softmax_scale
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, M = ctx.saved_tensors
        batch, n_heads, seq_len, head_dim = q.shape
        n_kv_heads = k.shape[1]

        # --- FIX: Use float32 for accumulators to prevent precision loss ---
        dq = torch.empty_like(q, dtype=torch.float32)
        dk = torch.zeros_like(k, dtype=torch.float32)
        dv = torch.zeros_like(v, dtype=torch.float32)

        BLOCK_M, BLOCK_N = 128, 64
        grid = (triton.cdiv(seq_len, BLOCK_M), batch * n_heads)
        
        _flash_attention_backward_kernel[grid](
            q, k, v, o, do, M,
            dq, dk, dv,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            ctx.softmax_scale,
            seq_len,
            n_heads,
            n_kv_heads,
            HEAD_DIM=head_dim,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        
        # Cast gradients back to original data types
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None


def flash_attention_gqa(q, k, v, is_causal=True, softmax_scale=None):
    return FlashAttention2Function.apply(q, k, v, is_causal, softmax_scale)