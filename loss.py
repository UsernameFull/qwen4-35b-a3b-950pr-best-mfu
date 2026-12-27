"""Full-vocabulary causal cross-entropy without retaining a full FP32 softmax."""
import torch
import torch.distributed as dist
import torch.nn.functional as F


@torch.no_grad()
def language_loss_backward(hidden, head, labels, block_size, mode="torch", kernel=None, tile_rows=4, tile_cols=1024):
    """Block over tokens, then issue a single weight gradient GEMM for the whole batch."""
    b, t, width = hidden.shape
    n = b*t
    h = hidden.detach().reshape(n, width)
    targets = F.pad(labels[:, 1:], (0, 1), value=-100).reshape(-1)
    if kernel is not None:
        if mode != "vocab" or kernel != "triton":
            raise ValueError("Only the vocabulary-parallel Triton CE kernel is supported")
        from blocks import vocab_backward
        return vocab_backward(h, head, targets, block_size, n-b, hidden.shape,
                              tile_rows=tile_rows, tile_cols=tile_cols)
    if mode == "vocab":
        if not getattr(head, "_vocab_parallel", False):
            raise RuntimeError("Output projection must be sharded over vocabulary rows")
        return _vocab_backward(h, head, targets, block_size, n-b, hidden.shape)
    if mode not in ("torch", "npu", "manual") or getattr(head, "_vocab_parallel", False):
        raise ValueError(f"Incompatible loss mode {mode}")
    vocab = head.weight.size(0)
    dx_logits = torch.empty((n, vocab), device=h.device, dtype=h.dtype)
    values = []
    for first in range(0, n, block_size):
        sl = slice(first, min(first+block_size, n))
        scores = F.linear(h[sl], head.weight)
        if mode == "manual":
            term, grad = _local(scores, targets[sl], n-b)
        else:
            with torch.enable_grad():
                scores.requires_grad_(True)
                if mode == "npu":
                    import torch_npu
                    term = torch_npu.npu_cross_entropy_loss(
                        scores.float(), targets[sl], reduction="sum", ignore_index=-100)[0] / (n-b)
                else:
                    term = F.cross_entropy(scores.float(), targets[sl], reduction="sum") / (n-b)
                grad, = torch.autograd.grad(term, scores)
        values.append(term.detach())
        dx_logits[sl].copy_(grad)
        del scores, grad, term
    head.weight.grad = dx_logits.t() @ h
    dh = dx_logits @ head.weight
    return torch.stack(values).sum(), dh.view_as(hidden)


def _local(scores, targets, count):
    """Compute FP32 logsumexp and overwrite the buffer with the softmax gradient."""
    active = targets.ne(-100).float()
    ids = targets.clamp_min(0).unsqueeze(1)
    p = scores.float().contiguous()
    p.sub_(p.amax(1, keepdim=True))
    chosen = p.gather(1, ids).flatten()
    denominator = p.exp_().sum(1)
    value = ((denominator.log() - chosen) * active).sum() / count
    p.div_(denominator.unsqueeze(1))
    p.scatter_(1, ids, p.gather(1, ids) - 1.)
    p.mul_((active / count).unsqueeze(1))
    return value, p.to(scores.dtype)


def _gather(x, world):
    out = x.new_empty((x.size(0) * world, *x.shape[1:]))
    dist.all_gather_into_tensor(out, x.contiguous())
    return out


def _vocab_backward(h, head, targets, block_size, count, shape):
    """Full distributed softmax. Communicate hidden activations instead of dense head gradients.

    Each owner receives all tokens and retains its own vocabulary rows. dH has
    the same per-rank normalization as ordinary CE. Only the head dW averages
    over ranks here, so later reducing the dense trunk still divides once.
    """
    rank, world = dist.get_rank(), dist.get_world_size()
    weight = head.weight
    vocab = weight.size(0)
    x = _gather(h, world)
    target = _gather(targets, world)
    rows = target.numel()
    ds = x.new_empty(rows, vocab)
    losses = torch.empty(rows, device=x.device, dtype=torch.float32)
    for first in range(0, rows, block_size):
        sl = slice(first, min(first + block_size, rows))
        t = target[sl]
        owns = (t >= rank * vocab) & (t < (rank + 1) * vocab)
        active = t.ne(-100).float()
        ids = (t - rank * vocab).clamp(0, vocab - 1).unsqueeze(1)
        logits = F.linear(x[sl], weight)
        top = logits.amax(1).float()
        dist.all_reduce(top, op=dist.ReduceOp.MAX)
        p = logits.float()
        del logits
        p.sub_(top.unsqueeze(1))
        chosen = p.gather(1, ids).flatten() * owns.float()
        stats = torch.stack((p.exp_().sum(1), chosen))
        dist.all_reduce(stats)
        denom, gold = stats.unbind(0)
        losses[sl].copy_((denom.log() - gold) * active)
        p.div_(denom.unsqueeze(1))
        p.scatter_(1, ids, p.gather(1, ids) - owns.float().unsqueeze(1))
        p.mul_((active / count).unsqueeze(1))
        ds[sl].copy_(p)
        del p
    head.weight.grad = (ds.t() @ x).mul_(1. / world)
    dx = (ds @ weight).float()
    local = dx.new_empty(h.shape)
    dist.reduce_scatter_tensor(local, dx)
    local_loss = losses.view(world, -1)[rank].sum() / count
    return local_loss, local.to(h.dtype).view(shape)
