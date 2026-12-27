"""Full-vocabulary BF16 cross-entropy for an 8-way sharded Qwen4 output head.

Call vocab_backward from the existing ce_mode="vocab" branch, after shifting
the labels and padding each sample with -100. The positional arguments match
loss._vocab_backward. block_size=65536 projects all eight source batches in
one GEMM. Smaller microtiles reduce the temporary statistics buffers.

Statistics and softmax arithmetic use FP32 in registers. A single BF16 buffer
holds first the logits, then dLogits. One all-gather of (max, sumexp, gold)
per block suffices for exact distributed normalization. The head always uses
WORLD, independently of the expert-parallel subgroup.
"""

from functools import lru_cache

import torch
import torch.distributed as dist

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as error:
    if error.name != "triton":
        raise
    triton = None


if triton is not None:

    @triton.jit
    def _partial_stats(Z, P, rows, V: tl.constexpr, FRAGMENTS: tl.constexpr,
                       R: tl.constexpr, C: tl.constexpr):
        # Keep adjacent columns contiguous in UB. Store the small statistics
        # plane-major so that consecutive token rows also store contiguously.
        for tile in range(tl.program_id(0), ((rows + R - 1) // R) * FRAGMENTS, tl.num_programs(0)):
            part = tile % FRAGMENTS
            r = (tile // FRAGMENTS) * R + tl.arange(0, R)
            c = part * C + tl.arange(0, C)
            mask = (r[:, None] < rows) & (c[None, :] < V)
            z = tl.load(Z + r[:, None] * V + c[None, :], mask, other=-float("inf")).to(tl.float32)
            maximum = tl.max(z, axis=1)
            total = tl.sum(tl.exp(z - maximum[:, None]), axis=1)
            tl.store(P + part * rows + r, maximum, r < rows)
            tl.store(P + (part + FRAGMENTS) * rows + r, total, r < rows)

    @triton.jit
    def _reduce_stats(P, OUT, rows, FRAGMENTS: tl.constexpr, F: tl.constexpr, R: tl.constexpr):
        # Each partial denominator is relative to its own maximum. Rescale
        # before summation. Resume the same operation over the gathered ranks.
        f = tl.arange(0, F)
        for base in range(tl.program_id(0) * R, rows, tl.num_programs(0) * R):
            r = base + tl.arange(0, R)
            offsets = f[:, None] * rows + r[None, :]
            mask = (f[:, None] < FRAGMENTS) & (r[None, :] < rows)
            maximum = tl.load(P + offsets, mask, other=-float("inf"))
            total = tl.load(P + FRAGMENTS * rows + offsets, mask, other=0.0)
            top = tl.max(maximum, axis=0)
            denominator = tl.sum(total * tl.exp(maximum - top[None, :]), axis=0)
            tl.store(OUT + r, top, r < rows)
            tl.store(OUT + rows + r, denominator, r < rows)

    @triton.jit
    def _merge_ranks(P, TARGET, OUT, LOSS, rows, WORLD: tl.constexpr, R: tl.constexpr):
        rank = tl.arange(0, WORLD)
        for base in range(tl.program_id(0) * R, rows, tl.num_programs(0) * R):
            r = base + tl.arange(0, R)
            offsets = (rank * 3)[:, None] * rows + r[None, :]
            ok = r < rows
            maximum = tl.load(P + offsets, ok[None, :], other=0.0)
            total = tl.load(P + rows + offsets, ok[None, :], other=0.0)
            chosen = tl.load(P + 2 * rows + offsets, ok[None, :], other=0.0)
            top = tl.max(maximum, axis=0)
            denominator = tl.sum(total * tl.exp(maximum - top[None, :]), axis=0)
            gold = tl.sum(chosen, axis=0)
            t = tl.load(TARGET + r, ok, other=-100)
            # Subtract the maximum from the target before adding log(total)
            # to avoid cancellation when the logits share a large offset.
            loss = tl.log(denominator) - (gold - top)
            tl.store(LOSS + r, tl.where(t == -100, 0.0, loss), ok)
            tl.store(OUT + r, top, ok)
            tl.store(OUT + rows + r, denominator, ok)

    @triton.jit
    def _write_grad(Z, TARGET, STATS, rows, first_col, inv_count,
                    V: tl.constexpr, FRAGMENTS: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
        for tile in range(tl.program_id(0), ((rows + R - 1) // R) * FRAGMENTS, tl.num_programs(0)):
            r = (tile // FRAGMENTS) * R + tl.arange(0, R)
            c = (tile % FRAGMENTS) * C + tl.arange(0, C)
            valid = r < rows
            idx = r[:, None] * V + c[None, :]
            mask = valid[:, None] & (c[None, :] < V)
            z = tl.load(Z + idx, mask, other=-float("inf")).to(tl.float32)
            t = tl.load(TARGET + r, valid, other=-100)
            maximum = tl.load(STATS + r, valid, other=0.0)
            total = tl.load(STATS + rows + r, valid, other=1.0)
            p = tl.exp(z - maximum[:, None]) / total[:, None]
            gold = (t[:, None] == first_col + c[None, :]).to(tl.float32)
            scale = tl.where(t == -100, 0.0, inv_count)
            grad = (p - gold) * scale[:, None]
            tl.store(Z + idx, tl.cast(grad, tl.bfloat16, fp_downcast_rounding="rtne"), mask)


@lru_cache(maxsize=8)
def _cores(device):
    if triton is None or device.type not in ("npu", "privateuseone"):
        raise RuntimeError("The fused vocabulary kernel requires triton-ascend and an NPU")
    prop = triton.runtime.driver.active.utils.get_device_properties(device.index)
    return int(prop["num_vectorcore"])


def _gather(tensor, world):
    result = tensor.new_empty((world * tensor.shape[0], *tensor.shape[1:]))
    dist.all_gather_into_tensor(result, tensor.contiguous(), group=dist.group.WORLD)
    return result


def _grid(cores, rows, tile, parts=1):
    return (min(cores, ((rows + tile - 1) // tile) * parts),)


def _stats(logits, target, first_col, cores, tile_rows, tile_cols):
    rows, vocab = logits.shape
    parts = (vocab + tile_cols - 1) // tile_cols
    power = 1 << (parts - 1).bit_length()
    if power > 128:
        raise ValueError("The vocabulary tile is too narrow for the partial reduction")
    partial = logits.new_empty((2, parts, rows), dtype=torch.float32)
    stats = logits.new_empty((3, rows), dtype=torch.float32)
    _partial_stats[_grid(cores, rows, tile_rows, parts)](
        logits, partial, rows, vocab, parts, tile_rows, tile_cols, multibuffer=False,
    )
    reducer_rows = min(128, 4096 // power)
    _reduce_stats[_grid(cores, rows, reducer_rows)](
        partial, stats, rows, parts, power, reducer_rows, multibuffer=False,
    )
    del partial
    # Read one BF16 logit per row. Clamping non-owners makes the index
    # valid even for ignored labels, and only the true owner contributes.
    local = target - first_col
    ids = local.clamp(0, vocab - 1).long()
    gold = logits.gather(1, ids.unsqueeze(1)).flatten()
    stats[2].copy_(torch.where((local >= 0) & (local < vocab), gold, 0.0))
    return stats


def _finish(logits, target, gathered, loss, first_col, count, world, cores, tile_rows, tile_cols):
    rows, vocab = logits.shape
    parts = (vocab + tile_cols - 1) // tile_cols
    stats = gathered.new_empty((2, rows))
    _merge_ranks[_grid(cores, rows, 256)](
        gathered, target, stats, loss, rows, world, 256, multibuffer=False,
    )
    _write_grad[_grid(cores, rows, tile_rows, parts)](
        logits, target, stats, rows, first_col, 1.0 / count,
        vocab, parts, tile_rows, tile_cols, multibuffer=False,
    )


@torch.no_grad()
def vocab_backward(h, head, targets, block_size, count, shape, *, tile_rows=4, tile_cols=1024):
    """Return per-rank loss and dHidden. Assign the averaged head shard gradient."""
    group = dist.group.WORLD
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    if world not in (2, 4, 8):
        raise ValueError("The fused vocabulary reduction supports 2, 4 or 8 owners")
    if not getattr(head, "_vocab_parallel", False) or getattr(head, "bias", None) is not None:
        raise ValueError("Expected a vocabulary-parallel output head without bias")
    weight = head.weight
    if (h.ndim != 2 or weight.ndim != 2 or weight.shape[1] != h.shape[1]
            or h.dtype != torch.bfloat16 or weight.dtype != h.dtype
            or h.device != weight.device or h.device != targets.device):
        raise ValueError("Expected BF16 activations, a compatible head and colocated labels")
    if (len(shape) != 3 or shape[0] * shape[1] != len(h) or shape[2] != h.shape[1]
            or targets.shape != (len(h),) or targets.dtype not in (torch.int32, torch.int64)
            or count != len(h) - shape[0] or count <= 0):
        raise ValueError("Expected one shifted target per row and one ignored tail per sample")
    if (type(block_size) is not int or block_size <= 0 or tile_rows not in (1, 2, 4, 8, 16)
            or tile_cols not in (512, 1024, 2048, 4096, 8192) or tile_rows * tile_cols > 8192):
        raise ValueError("Invalid token block size or vector tile")
    cores = _cores(h.device)
    vocab = weight.shape[0]
    rows = world * len(h)
    step = min(rows, block_size)
    if not vocab or ((step + tile_rows - 1) // tile_rows * tile_rows * vocab + tile_cols) >= 2**31:
        raise ValueError("Reduce the vocabulary token block to keep device indexing within int32")
    x = _gather(h, world)
    target = _gather(targets.to(torch.int32), world)
    losses = x.new_empty(rows, dtype=torch.float32)
    ds = x.new_empty((rows, vocab))
    for first in range(0, rows, step):
        sl = slice(first, min(first + step, rows))
        logits, t = ds[sl], target[sl]
        torch.mm(x[sl], weight.t(), out=logits)
        stats = _stats(logits, t, rank * vocab, cores, tile_rows, tile_cols)
        gathered = _gather(stats, world)
        _finish(logits, t, gathered, losses[sl], rank * vocab, count, world, cores, tile_rows, tile_cols)
        del stats, gathered, logits
    # Schedule reduce-scatter before dW so HCCL can overlap the second GEMM.
    dx = (ds @ weight).float()
    local = dx.new_empty(h.shape)
    work = dist.reduce_scatter_tensor(local, dx, group=group, async_op=True)
    head.weight.grad = (ds.t() @ x).mul_(1.0 / world)
    local_loss = losses.view(world, -1)[rank].sum() / count
    work.wait()
    return local_loss, local.to(h.dtype).view(shape)
