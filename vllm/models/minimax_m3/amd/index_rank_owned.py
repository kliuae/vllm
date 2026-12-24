# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 rank-owned NVFP4 index cache on ROCm decode engines (TP4).

The index keys are replicated across the four TP ranks. Here rank ``r`` keeps only
the index pages of the blocks ``b`` with ``b % 4 == r``, page ``b`` at slot
``b // 4``: the layout amd_kernels' four-GPU decode indexer scores
(``IndexSplit4RankOwned.score_topk(..., sharded=True)``). Every indexer row of a
step therefore goes through that scorer; no one-GPU scorer may read the cache.

The scorer takes requests of exactly 8 rows. A uniform 8-row decode step goes to it
as is. Any other step is cut into 8-row pseudo-requests: each request's rows in
consecutive slices of at most 8, a shorter slice padded in front, each slice with
its request's block table row and the causal length of its last row, so every row
is scored at its own causal length. This covers requests of more than 8 rows too
(a preempted request re-admitted on the decode recomputes the part of its context
that prefix-cache hits do not cover), in as many scorer calls as the scorer's
buffers need.

Enabled by ``VLLM_M31_INDEX_RANK_OWNED=1`` on P/D decode engines with the
amd_kernels qkv and indexer routes and ``indexer_decode_cp`` at TP4.
``VLLM_M31_INDEX_RANK_OWNED=2`` keeps the replicated cache (storage, inserts, block
pool and transfer as shipped) and only scores every row through this module's path
on it (``sharded=False``), to tell the scoring path from the storage path.
"""

import functools
import os

import numpy as np
import torch
import torch.nn.functional as F

from vllm.distributed import get_tensor_model_parallel_rank
from vllm.forward_context import get_forward_context

WORLD = 4
BLK = 128
PAGE_BYTES = BLK * 72
# Bytes per token the engine charges an index layer: 128 x 20 B per block holds
# ceil(n / 4) pages of 9216 B for n >= 27 blocks.
ACCOUNT_HEAD_BYTES = 20
QL = 8


@functools.cache
def _mode() -> str:
    return os.environ.get("VLLM_M31_INDEX_RANK_OWNED", "0")


def enabled() -> bool:
    """The rank-owned cache: storage, inserts, block pool, transfer and scoring."""
    return _mode() == "1"


def scoring() -> bool:
    """Every indexer row through ``topk`` (rank-owned or replicated cache)."""
    return _mode() in ("1", "2")


def view_pages(kv_cache: torch.Tensor) -> torch.Tensor:
    """An index layer's ``[n, 1, 128, 20]`` uint8 run as ``[ceil(n / 4), 128, 72]``
    slot pages."""
    n = kv_cache.shape[0]
    if not kv_cache.is_contiguous():
        raise ValueError(
            "The rank-owned index cache needs each index layer's pages in one run "
            "(a layer-outermost KV cache layout such as LBHNC)."
        )
    slots = -(-n // WORLD)
    if slots * PAGE_BYTES > kv_cache.numel():
        raise ValueError(
            f"{n} blocks are too few for the rank-owned index cache "
            f"({slots} pages of {PAGE_BYTES} B in {kv_cache.numel()} B)."
        )
    return torch.as_strided(kv_cache, (slots, BLK, 72), (PAGE_BYTES, 72, 1))


_slots_of_step: tuple = (None, None, None)


def owned_slot_mapping(slot_mapping: torch.Tensor) -> torch.Tensor:
    """This rank's index-cache slots of a step's tokens: the slot of a token in
    block ``b`` moves to slot page ``b // 4`` where this rank owns ``b``, else -1
    (the insert skips it). Built once per step; every layer reads the same tensor,
    so a captured graph holds one copy of these kernels, not sixty."""
    global _slots_of_step
    ctx = get_forward_context()
    if _slots_of_step[0] is ctx and _slots_of_step[1] is slot_mapping:
        return _slots_of_step[2]
    s = slot_mapping
    block = torch.div(s, BLK, rounding_mode="floor")
    owned = (s >= 0) & (torch.remainder(block, WORLD) == get_tensor_model_parallel_rank())
    out = torch.where(
        owned,
        torch.div(block, WORLD, rounding_mode="floor") * BLK + torch.remainder(s, BLK),
        torch.full_like(s, -1),
    )
    _slots_of_step = (ctx, slot_mapping, out)
    return out


def check_layer(attn: torch.nn.Module) -> None:
    """Refuse a layer whose inserts or scores would touch non-owned pages."""
    if not getattr(attn, "akr_qkv_insert", False):
        raise ValueError(
            "The rank-owned index cache needs the amd_kernels qkv route on every "
            "layer: its NVFP4 inserts skip index slots of -1."
        )


def _split():
    from vllm.models.minimax_m3.amd import akr_attn

    idx = akr_attn._IDX
    split = None if idx is None else idx.split
    if split is None or split.query_len != QL:
        raise RuntimeError(
            "The rank-owned index cache needs amd_kernels' four-GPU decode indexer "
            f"at {QL} rows per request (indexer route, indexer_decode_cp, TP4, "
            "DSpark 7)."
        )
    return split


def _plan(md, nd: int, device: torch.device, per_call: int):
    """The step's pseudo-requests (module doc) as ``(src, dst, pad, table, seq_lens,
    calls, max_seq_len)``: the token row each padded row reads, the token rows
    ``dst`` that padded rows ``pad`` scatter back to, a block table row and causal
    length per pseudo-request, and the scorer calls ``[p0, p1)`` of at most
    ``per_call`` pseudo-requests. Built once per step from metadata equal on every
    rank, so every rank issues the same calls in the same order (the scorer pushes
    to its peers); one host sync (the prefill query offsets)."""
    row0, rows, tables, seqs = [], [], [], []
    if nd > 0:
        d = md.decode
        reqs = d.seq_lens.shape[0]
        row0.append(np.arange(reqs, dtype=np.int64) * d.decode_query_len)
        rows.append(np.full(reqs, d.decode_query_len, dtype=np.int64))
        tables.append(d.block_table)
        seqs.append(d.seq_lens)
    if md.num_prefills > 0:
        p = md.prefill
        cu = p.cu_seqlens_q.cpu().numpy().astype(np.int64)
        row0.append(nd + cu[:-1])
        rows.append(np.diff(cu))
        tables.append(p.block_table)
        seqs.append(p.seq_lens)
    max_seq_len = max(
        md.decode.max_seq_len if nd > 0 else 0,
        md.prefill.max_seq_len if md.num_prefills > 0 else 0,
    )
    n = np.concatenate(rows)
    req = np.repeat(np.arange(n.size), -(-n // QL))
    if req.size == 0:
        return None, None, None, None, None, [], max_seq_len
    slice_row0 = (np.arange(req.size) - np.searchsorted(req, req)) * QL
    real = np.minimum(n[req] - slice_row0, QL)
    rows_after = n[req] - slice_row0 - real
    col = np.arange(QL) - (QL - real)[:, None]
    src = (np.concatenate(row0)[req] + slice_row0)[:, None] + np.maximum(col, 0)
    src = src.ravel()
    pad = np.flatnonzero(col >= 0)
    dst = src[pad]
    parts = (src, dst, pad, req, rows_after)
    src, dst, pad, req, rows_after = torch.split(
        torch.as_tensor(np.concatenate(parts), device=device), [a.size for a in parts]
    )
    # blocks past the step's longest sequence are never read
    ncols = -(-max_seq_len // BLK)
    table = torch.cat(
        [F.pad(t[:, :ncols], (0, ncols - min(ncols, t.shape[1]))) for t in tables]
    ).index_select(0, req)
    seq_lens = (torch.cat(seqs).index_select(0, req) - rows_after).to(torch.int32)
    num = req.numel()
    calls = [(c, min(c + per_call, num)) for c in range(0, num, per_call)]
    return src, dst, pad, table, seq_lens, calls, max_seq_len


def topk(impl, iq: torch.Tensor, kv: torch.Tensor, md, buf: torch.Tensor):
    """``(decode_topk, prefill_topk)`` of every indexer row of the step, scored
    across the four ranks on the rank-owned cache."""
    from amd_kernels.indexer.indexer_nvfp4_d128_p128_top16.reference import (
        score_width,
    )

    split = _split()
    nd = md.num_decode_tokens
    num_tokens = md.num_actual_tokens
    if nd == 0 and md.num_prefills == 0:
        return None, None
    if md.num_prefills == 0 and nd > 0 and md.decode.decode_query_len == QL:
        d = md.decode
        split.score_topk(
            iq[:nd, 0],
            kv,
            d.block_table,
            d.seq_lens,
            impl.init_blocks,
            impl.local_blocks,
            score_width(d.max_seq_len),
            buf[:, :nd],
            d.max_seq_len,
            sharded=enabled(),
        )
        return buf[:, :nd], None

    plan = getattr(md, "rank_owned_plan", None)
    if plan is None:
        plan = md.rank_owned_plan = _plan(md, nd, iq.device, split.max_rows // QL)
    src, dst, pad, table, seq_lens, calls, max_seq_len = plan
    if calls:
        rows = iq[:num_tokens, 0].view(torch.uint8).index_select(0, src).view(iq.dtype)
        out = torch.empty((1, rows.shape[0], 16), dtype=torch.int32, device=iq.device)
        width = score_width(max_seq_len)
        for p0, p1 in calls:
            split.score_topk(
                rows[p0 * QL : p1 * QL],
                kv,
                table[p0:p1],
                seq_lens[p0:p1],
                impl.init_blocks,
                impl.local_blocks,
                width,
                out[:, p0 * QL : p1 * QL],
                max_seq_len,
                sharded=enabled(),
            )
        buf[:, dst] = out[:, pad]
    decode_topk = buf[:, :nd] if nd > 0 else None
    prefill_topk = buf[:, nd:num_tokens] if md.num_prefills > 0 else None
    return decode_topk, prefill_topk
