"""Two contiguous 4-rank expert groups with partitioned optimizer ownership.

Construct EP4 on every rank in the same order after world initialization.
Load experts for grid.ep_rank of grid.ep_size and dispatch on grid.group.
All remaining parallel domains keep the original eight-rank WORLD.

Use pair_opt = grid.shard(model.model.language_model.layers) exactly once.
Register only pair_opt.local as the expert parameters of the normal AdamW.
Call pair_opt.finish_backward() instead of the old expert gradient scaling,
then run global clipping, AdamW, zero_grad(set_to_none=True), pair_opt.publish().
One non-reentrant checkpointed forward and one backward per training update.
"""
from collections import deque

import torch
from torch import nn
import torch.distributed as dist


class EP4:
    """EP on ranks 0..3 and 4..7. Each vertical pair owns two equal row ranges."""

    ep_size = 4

    def __init__(self, rank, world, depth=2):
        if world != 8 or world != dist.get_world_size() or rank != dist.get_rank():
            raise ValueError("EP4 expects the original eight ranks in global order")
        if type(depth) is not int or not 1 <= depth <= 4:
            raise ValueError("Expected 1..4 in-flight parameter collectives")
        self.rank, self.world, self.depth = rank, world, depth
        self.replica, self.ep_rank = divmod(rank, self.ep_size)
        # All ranks create all groups, including groups to which they do not
        # belong. Do not construct groups lazily inside autograd hooks.
        for ranks in ((0, 1, 2, 3), (4, 5, 6, 7)):
            group = dist.new_group(ranks=list(ranks))
            if rank in ranks:
                self.group = group
        for left in range(self.ep_size):
            pair = dist.new_group(ranks=[left, left + self.ep_size])
            if rank % self.ep_size == left:
                self.pair = pair
        if dist.get_rank(self.group) != self.ep_rank or dist.get_rank(self.pair) != self.replica:
            raise RuntimeError("Unexpected process group rank order")
        self._active = False

    def shard(self, layers):
        if self._active:
            raise RuntimeError("A single expert owner must manage the parameter hooks")
        pairs = ExpertShards(self, layers)
        self._active = True
        return pairs


class ExpertShards:
    """Reduce FP32 per matrix on each pair while earlier layers backpropagate.

    A post-accumulate hook detaches the full BF16 gradient immediately. The
    scheduler issues collectives in reverse layer order, down then gate/up,
    independent of autograd's leaf order. Only sharded BF16 gradients survive
    to global clipping. Neither router gradients nor dX pass through this path.
    """

    def __init__(self, grid, layers):
        self.grid = grid
        self._params, self.local = [], []
        for layer in layers:
            experts = layer.mlp.experts
            for p in (experts.gate_up_proj, experts.down_proj):
                if (not p.is_leaf or not p.requires_grad or p.dtype != torch.bfloat16
                        or p.ndim != 3 or not p.is_contiguous() or p.size(0) % 2
                        or p.size(0) * grid.ep_size != experts.num_experts or p.grad is not None):
                    raise ValueError("Expected fresh, contiguous BF16 EP4 expert matrices")
                self._params.append(p)
                # q is a separate autograd leaf sharing only this owner's data
                # segment. Do not register it on the model as a second weight.
                local = p.detach().chunk(2, dim=0)[grid.replica]
                self.local.append(nn.Parameter(local))
        if not self.local or len(set(self._params)) != len(self._params):
            raise ValueError("Expected distinct gate/up and down parameters per layer")
        # Initialize the SYS pair communicator before any checkpoint all-to-all
        # or backward callback. Topology checks run entirely outside timing.
        warmup = torch.full((1,), float(grid.rank), device=self.local[0].device,
                            dtype=torch.float32)
        dist.all_reduce(warmup, group=grid.pair)
        if warmup.item() != 2 * grid.ep_rank + grid.ep_size:
            raise RuntimeError("Expert pair did not initialize correctly")
        self._ready = {}
        self._flight = deque()
        self._cursor = len(self._params) - 1
        self._updating = False
        self.steps = 0
        self._handles = [p.register_post_accumulate_grad_hook(self._callback(i))
                         for i, p in enumerate(self._params)]

    def _callback(self, index):
        @torch.no_grad()
        def collect(p):
            if self._updating or index > self._cursor or index in self._ready:
                raise RuntimeError("Repeated expert gradient or missing publish")
            if p.grad is None or self.local[index].grad is not None:
                raise RuntimeError("Expected exactly one fresh gradient per expert matrix")
            self._ready[index] = p.grad.detach()
            p.grad = None
            while self._cursor in self._ready:
                idx = self._cursor
                if len(self._flight) >= self.grid.depth:
                    self._retire()
                full = self._ready.pop(idx).to(torch.float32, memory_format=torch.contiguous_format)
                out = torch.empty_like(self.local[idx], dtype=torch.float32)
                # Separate communicator from the horizontal EP4 all-to-alls.
                # Keep both buffers alive until the consumer stream has waited.
                work = dist.reduce_scatter_tensor(
                    out, full, op=dist.ReduceOp.SUM, group=self.grid.pair, async_op=True)
                self._flight.append((work, full, out, idx))
                self._cursor -= 1
        return collect

    @torch.no_grad()
    def _retire(self):
        work, full, out, idx = self._flight.popleft()
        work.wait()
        # World denominator: each partial includes four source ranks, not one.
        self.local[idx].grad = out.mul_(1. / self.grid.world).to(torch.bfloat16)

    @torch.no_grad()
    def finish_backward(self):
        if self._updating or self._ready or self._cursor != -1:
            raise RuntimeError(f"Missing or out-of-phase expert gradients at {self._cursor}")
        while self._flight:
            self._retire()
        if any(p.grad is not None for p in self._params) or any(q.grad is None for q in self.local):
            raise RuntimeError("Inconsistent expert gradient ownership")
        self._updating = True

    @torch.no_grad()
    def publish(self):
        if not self._updating or any(q.grad is not None for q in self.local):
            raise RuntimeError("Publish after AdamW and zero_grad(set_to_none=True)")
        sends = deque()
        for p, q in zip(self._params, self.local):
            if len(sends) >= self.grid.depth:
                work, payload = sends.popleft()
                work.wait()
            # q aliases one half of p. Explicitly copy the send buffer so
            # the collective never has overlapping input and output.
            send = q.detach().clone()
            work = dist.all_gather_into_tensor(p.detach(), send, group=self.grid.pair, async_op=True)
            sends.append((work, send))
        while sends:
            work, payload = sends.popleft()
            work.wait()
        self.steps += 1
        self._cursor = len(self._params) - 1
        self._updating = False
