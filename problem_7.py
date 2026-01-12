import torch
import triton
import triton.language as tl
import math

@triton.jit
def _flash_attention_forward_swa_kernel(
    # Pointers to Tensors
    Q_ptr, K_ptr, V_ptr, O_ptr,
    # Stride information for tensors
    q_stride_b, q_stride_h, q_stride_s,
    k_stride_b, k_stride_h, k_stride_s,
    v_stride_b, v_stride_h, v_stride_s,
    # Kernel parameters
    softmax_scale,
    SEQ_LEN,
    N_Q_HEADS,
    N_KV_HEADS,
    WINDOW_SIZE: tl.constexpr,
    SINK_SIZE: tl.constexpr,
    # Constexpr tile sizes
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Triton kernel for the forward pass of causal FlashAttention with GQA, Sliding Window Attention, and Attention Sink.
    """
    # 1. Identify the block of queries and the batch/head to be processed.
    q_block_idx = tl.program_id(axis=0)
    batch_head_idx = tl.program_id(axis=1)
    
    batch_idx = batch_head_idx // N_Q_HEADS
    q_head_idx = batch_head_idx % N_Q_HEADS

    # --- GQA Logic: Map Query Head to Shared K/V Head ---
    num_groups = N_Q_HEADS // N_KV_HEADS
    kv_head_idx = q_head_idx // num_groups

    # 2. Initialize accumulators in SRAM.
    m_i = tl.full([BLOCK_M], -float('inf'), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # 3. Load the block of queries (Q_i).
    q_offsets = (q_block_idx * BLOCK_M + tl.arange(0, BLOCK_M))
    q_ptrs = Q_ptr + batch_idx * q_stride_b + q_head_idx * q_stride_h + \
             (q_offsets[:, None] * q_stride_s + tl.arange(0, HEAD_DIM)[None, :])
    q_block = tl.load(q_ptrs, mask=q_offsets[:, None] < SEQ_LEN, other=0.0)
    
    qk_scale = softmax_scale * 1.44269504

    # --- STUDENT IMPLEMENTATION REQUIRED HERE ---
    # Calculate query block position
    q_start = q_block_idx * BLOCK_M
    q_end = tl.minimum(q_start + BLOCK_M, SEQ_LEN)
    
    # For each query position, we can attend to:
    # 1. Sink tokens: positions 0 to SINK_SIZE-1
    # 2. Window tokens: positions max(0, q_pos - WINDOW_SIZE + 1) to q_pos
    
    # Calculate the minimum position we need to attend to for the window
    # For the first query in this block
    window_start_for_first_q = tl.maximum(0, q_start - WINDOW_SIZE + 1)
    
    # We need to process all blocks that contain either:
    # - Sink tokens (first SINK_SIZE positions)
    # - Window tokens (from window_start_for_first_q onwards)
    
    # Process all K/V blocks up to and including the diagonal
    num_k_blocks = tl.cdiv(q_end, BLOCK_N)
    
    for k_block_idx in range(num_k_blocks):
        k_start = k_block_idx * BLOCK_N
        k_end = tl.minimum(k_start + BLOCK_N, SEQ_LEN)
        
        # Check if this block contains sink tokens or is in the window
        contains_sink = k_start < SINK_SIZE
        in_window = k_end > window_start_for_first_q
        
        # Skip blocks that are neither sink nor window
        should_process = contains_sink | in_window
        
        if should_process:
            # Load K and V blocks
            k_offsets = k_start + tl.arange(0, BLOCK_N)
            k_ptrs = K_ptr + batch_idx * k_stride_b + kv_head_idx * k_stride_h + \
                     (k_offsets[None, :] * k_stride_s + tl.arange(0, HEAD_DIM)[:, None])
            v_ptrs = V_ptr + batch_idx * v_stride_b + kv_head_idx * v_stride_h + \
                     (k_offsets[:, None] * v_stride_s + tl.arange(0, HEAD_DIM)[None, :])
            
            k_block = tl.load(k_ptrs, mask=k_offsets[None, :] < SEQ_LEN, other=0.0)
            v_block = tl.load(v_ptrs, mask=k_offsets[:, None] < SEQ_LEN, other=0.0)
            
            # Compute scores
            scores = tl.dot(q_block, k_block)
            scores *= qk_scale
            
            # Apply attention mask
            # A query at position q can attend to key at position k if:
            # 1. Causal: k <= q
            # 2. AND either:
            #    a. k < SINK_SIZE (sink token)
            #    b. k >= q - WINDOW_SIZE + 1 (within window)
            
            # First apply causal mask
            causal_mask = q_offsets[:, None] >= k_offsets[None, :]
            
            # Then check if key is either sink or within window
            is_sink_token = k_offsets[None, :] < SINK_SIZE
            
            # For window check, we need per-query window start
            # Each query q can see keys from (q - WINDOW_SIZE + 1) to q
            window_start_per_q = tl.maximum(0, q_offsets[:, None] - WINDOW_SIZE + 1)
            is_in_window = k_offsets[None, :] >= window_start_per_q
            
            # Combine all masks
            valid_mask = causal_mask & (is_sink_token | is_in_window)
            scores = tl.where(valid_mask, scores, -float('inf'))
            
            # Online softmax update
            m_ij = tl.max(scores, axis=1)
            m_i_new = tl.maximum(m_i, m_ij)
            p = tl.math.exp2(scores - m_i_new[:, None])
            l_ij = tl.sum(p, axis=1)
            
            alpha = tl.math.exp2(m_i - m_i_new)
            l_i_new = alpha * l_i + l_ij
            
            acc = alpha[:, None] * acc + tl.dot(p.to(q_block.dtype), v_block)
            m_i = m_i_new
            l_i = l_i_new
    
    # --- END OF STUDENT IMPLEMENTATION ---

    # 4. Normalize and write the final output block.
    l_i_safe = tl.where(l_i == 0, 1.0, l_i)
    acc = acc / l_i_safe[:, None]
    
    o_ptrs = O_ptr + batch_idx * q_stride_b + q_head_idx * q_stride_h + \
             (q_offsets[:, None] * q_stride_s + tl.arange(0, HEAD_DIM)[None, :])
             
    tl.store(o_ptrs, acc.to(O_ptr.dtype.element_ty), mask=q_offsets[:, None] < SEQ_LEN)


def flash_attention_forward(q, k, v, is_causal=True, window_size=128, sink_size=4):
    """
    Python wrapper for the SWA-enabled GQA causal FlashAttention kernel with attention sink support.
    """
    # Shape checks
    batch, n_q_heads, seq_len, head_dim = q.shape
    _, n_kv_heads, _, _ = k.shape
    
    # Assertions
    assert q.shape[0] == v.shape[0] and q.shape[2] == v.shape[2] and q.shape[3] == v.shape[3]
    assert k.shape == v.shape
    assert head_dim <= 128
    assert n_q_heads % n_kv_heads == 0
    assert is_causal, "This kernel only supports causal attention"
    
    o = torch.empty_like(q)
    softmax_scale = 1.0 / math.sqrt(head_dim)
    
    BLOCK_M, BLOCK_N = 128, 64
    grid = (triton.cdiv(seq_len, BLOCK_M), batch * n_q_heads)

    _flash_attention_forward_swa_kernel[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        softmax_scale,
        seq_len,
        n_q_heads,
        n_kv_heads,
        WINDOW_SIZE=window_size,
        SINK_SIZE=sink_size,
        HEAD_DIM=head_dim,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )
    return o