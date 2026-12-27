"""Flat optimizer shards for the data-parallel part of a Qwen4 text graph."""
from collections import deque

import torch
from torch import nn
import torch.distributed as dist


class FlatBucket:
    """Keep module weights as contiguous views and update only one world shard."""

    @torch.no_grad()
    def __init__(self, params, rank, world):
        if not params or any(p.dtype != params[0].dtype or not p.is_leaf or
                             not p.is_contiguous() or not p.requires_grad for p in params):
            raise ValueError("Flat optimizer buckets need contiguous trainable leaves")
        self.params = list(params)
        self.width = world
        self.buffer = torch.cat([p.detach().view(-1) for p in self.params])
        assert self.buffer.numel() % world == 0
        self.size = self.buffer.numel() // world
        start = 0
        for p in self.params:
            p.set_(self.buffer.narrow(0, start, p.numel()).view_as(p))
            start += p.numel()
        self.local = [nn.Parameter(self.buffer.chunk(world)[rank])]
        self.launched, self.reduced = 0, 0

    @torch.no_grad()
    def launch(self, group):
        if self.launched != self.reduced or self.local[0].grad is not None:
            raise RuntimeError("Unconsumed bucket or stale gradient")
        grads = [p.grad for p in self.params]
        if any(g is None for g in grads):
            raise RuntimeError("Missing dense gradient")
        if any(g.dtype != torch.bfloat16 for g in grads):
            raise TypeError("BF16 dense reduce-scatter requires BF16 parameter gradients")
        packed = (torch.cat([g.reshape(-1) for g in grads]) if len(grads) > 1
                  else grads[0].reshape(-1))
        out = torch.empty(self.size, dtype=torch.bfloat16, device=packed.device)
        work = dist.reduce_scatter_tensor(out, packed, group=group, async_op=True)
        self.launched += 1
        for p in self.params:
            p.grad = None
        return work, packed, out

    @torch.no_grad()
    def retire(self, pending):
        work, packed, out = pending
        work.wait()
        self.local[0].grad = out.float().mul_(1. / self.width).to(self.local[0].dtype)
        self.reduced += 1

    def reduce(self):
        self.retire(self.launch(dist.group.WORLD))

    @torch.no_grad()
    def publish(self):
        # The rank's local view aliases the destination of the all-gather.
        send = self.local[0].detach().clone()
        dist.all_gather_into_tensor(self.buffer, send)


class AsyncDense:
    """Use one extra HCCL group with a fixed rank-independent reduction order.

    Gradients are released after enqueuing the BF16 reduction. At most depth
    pairs of full BF16 input/output buckets remain referenced while backward
    continues.
    The output projection has a manual weight gradient, so it must use the
    independent vocabulary shards when overlap is enabled.
    """

    def __init__(self, buckets, depth):
        if type(depth) is not int or not 1 <= depth <= 5:
            raise ValueError("Choose a positive async depth of at most 5")
        self.depth = depth
        self.group = dist.new_group(ranks=list(range(dist.get_world_size())))
        warm = torch.ones(1, device=buckets[0].buffer.device)
        dist.all_reduce(warm, group=self.group)
        if warm.item() != dist.get_world_size():
            raise RuntimeError("Invalid dense reduction domain")
        self.order = list(reversed(buckets))
        self.left = [len(b.params) for b in self.order]
        self.cursor = 0
        self.steps = 0
        self.pending = deque()
        self.hooks = [p.register_post_accumulate_grad_hook(self._hook(i))
                      for i, b in enumerate(self.order) for p in b.params]

    def _hook(self, i):
        def receive(p):
            if self.left[i] <= 0 or p.grad is None:
                raise RuntimeError("Duplicate or missing parameter gradient")
            self.left[i] -= 1
            while self.cursor < len(self.order) and self.left[self.cursor] == 0:
                if len(self.pending) >= self.depth:
                    self._drain()
                b = self.order[self.cursor]
                self.pending.append((b, b.launch(self.group)))
                self.cursor += 1
        return receive

    def _drain(self):
        b, pending = self.pending.popleft()
        b.retire(pending)

    def finish(self):
        if self.cursor != len(self.order) or any(self.left):
            raise RuntimeError(f"Incomplete asynchronous gradients {self.left}")
        while self.pending:
            self._drain()
        self.steps += 1
        for b in self.order:
            assert b.launched == b.reduced == self.steps
            assert b.local[0].grad is not None and all(p.grad is None for p in b.params)
        self.cursor = 0
        self.left = [len(b.params) for b in self.order]


class DensePrefetch:
    """Publish updated FlatBuckets at their first use in the next measured forward.

    Construct after ShardedAdam (and EP4 scheduling), before the first forward.
    Call start(step) just inside meter.begin() to overlap the first payload
    with input transfers. The embedding hook also works without that hint.
    In ShardedAdam.update call publish(self.steps) after AdamW and zero_grad
    instead of the loop over FlatBucket.publish. Call audit() after training.
    No gather is allowed between the meter's end and the next meter's start.
    """

    def __init__(self, model, adam, last_step, lookahead=2, extra_flush=()):
        if (type(lookahead) is not int or not 1 <= lookahead <= 8 or
                type(last_step) is not int or last_step < 1 or adam.steps or not adam.buckets):
            raise ValueError("Expected a fresh optimizer, positive length and 1..8 buckets of lookahead")
        world = dist.get_world_size()
        buckets = list(adam.buckets)
        if any(not isinstance(b, FlatBucket) or b.width != world or len(b.local) != 1
               or b.reduced or b.launched for b in buckets):
            raise ValueError("Dense prefetch requires fresh flat_dense WORLD buckets")
        self.adam = adam
        self.last_step = last_step
        self.boundaries = {1, 5, 30, 35, last_step}.union(extra_flush)
        if last_step == 8:
            self.boundaries.add(7)
        self.boundaries = sorted(t for t in self.boundaries if 1 <= t <= last_step)
        self.drains = []
        self.steps = self.active = self.next_stage = 0
        self.deferred = False
        self.queue = deque()
        self.issued = self.waited = 0
        self.issued_at = [0] * (last_step + 1)
        self.waited_at = [0] * (last_step + 1)
        stack = model.model.language_model
        stages = [stack.embed_tokens, *stack.layers, stack.hyper_connection_mixer]
        if len({id(m) for m in stages}) != len(stages):
            raise ValueError("The dense publisher requires distinct Qwen4 execution stages")
        # A bucket can straddle two or more layers. Its entire destination
        # must be ready before the earliest reader of any constituent tensor.
        first = {}
        for i, stage in enumerate(stages):
            for p in stage.parameters():
                first.setdefault(id(p), i)
        # The unsharded fallback CE reads lm_head.weight directly, bypassing
        # nn.Module.forward. Make it ready at the final mixer in that layout.
        for p in model.lm_head.parameters():
            first.setdefault(id(p), len(stages) - 1)
        owners = [id(p) for b in buckets for p in b.params]
        if len(set(owners)) != len(owners) or any(q not in first for q in owners):
            raise ValueError("Repeated or unmapped dense parameter")
        plan = sorted((min(first[id(p)] for p in b.params), j, b) for j, b in enumerate(buckets))
        if plan[0][0] != 0:
            raise ValueError("Expected a dense token embedding")
        self.order = [b for _, _, b in plan]
        self.end = [sum(s <= i for s, _, _ in plan) for i in range(len(stages))]
        self.depth = min(len(plan), lookahead)
        device = self.order[0].buffer.device
        dtype = self.order[0].buffer.dtype
        if (device.type not in ("cpu", "npu") or
                any(b.buffer.device != device or b.buffer.dtype != dtype for b in self.order)):
            raise ValueError("Use one dense dtype and one CPU/Gloo or NPU/HCCL device")
        # AsyncDense's communicator is idle from finish() until backward.
        # This phase exclusion also avoids paying for a second HCCL workspace.
        self.rs = adam.async_dense
        if self.rs is not None:
            if list(reversed(self.rs.order)) != buckets or self.rs.steps or self.rs.pending:
                raise ValueError("Unexpected AsyncDense ownership or pending reductions")
            self.group = self.rs.group
        else:
            self.group = dist.new_group(ranks=list(range(world)))
            warm = torch.ones(1, device=device)
            dist.all_reduce(warm, group=self.group)
            if warm.item() != world:
                raise RuntimeError("Failed to initialize the dense publication group")
        if dist.get_world_size(self.group) != world or dist.get_rank(self.group) != dist.get_rank():
            raise RuntimeError("Dense publication must preserve global rank ordering")
        self.stream = torch.npu.Stream(device=device) if device.type == "npu" else None
        # Every in-flight source must be distinct from its all-gather output.
        # Keep a bounded source ring sized by the actual bucket order. Avoid
        # retaining the oversized embedding's 121 MiB send through backward.
        capacities = [max((b.size for k, b in enumerate(self.order)
                           if k >= self.end[0] and k % self.depth == i), default=0)
                      for i in range(self.depth)]
        with self._context():
            self.ring = [torch.empty(n, dtype=dtype, device=device) for n in capacities]
        self.hooks = [stage.register_forward_pre_hook(self._hook(i), prepend=True)
                      for i, stage in enumerate(stages)]

    def _context(self):
        from contextlib import nullcontext
        return torch.npu.stream(self.stream) if self.stream is not None else nullcontext()

    def _check_idle(self, update):
        if (self.queue or self.issued != self.waited or
                self.rs is not None and (self.rs.steps != update or self.rs.pending or self.rs.cursor)):
            raise RuntimeError("Overlapping dense publication and gradient reduction")

    def _fence_source(self):
        # Called once per publication, before any owner shard is read.
        if self.stream is not None:
            self.stream.wait_stream(torch.npu.current_stream())

    @torch.no_grad()
    def _fill(self):
        # Called with the publication stream current. A ring slot can only
        # be reused after the preceding work.wait() on this very stream.
        while len(self.queue) < self.depth and self.issued < len(self.order):
            i = self.issued
            b = self.order[i]
            local = b.local[0].detach()
            ring = self.ring[i % self.depth]
            if b.size <= ring.numel():
                send = ring.narrow(0, 0, b.size)
                send.copy_(local)
            else:
                if i >= self.end[0]:
                    raise RuntimeError("Undersized dense prefetch ring")
                send = local.clone()
            work = dist.all_gather_into_tensor(b.buffer, send, group=self.group, async_op=True)
            self.queue.append((i, work, send))
            self.issued += 1
            self.issued_at[self.active] += 1

    @torch.no_grad()
    def _consume(self, end):
        if not self.deferred or end <= self.waited:
            return
        with self._context():
            while self.waited < end:
                if not self.queue:
                    self._fill()
                index, work, send = self.queue.popleft()
                if index != self.waited:
                    raise RuntimeError("Unexpected dense collective order")
                work.wait()
                self.waited += 1
                self.waited_at[self.active] += 1
        if self.stream is not None:
            # Place the consumer dependency before copying any future sends.
            torch.npu.current_stream().wait_stream(self.stream)
        if self.waited == len(self.order):
            if self.queue or self.issued != self.waited:
                raise RuntimeError("Incomplete dense publication")
            self.deferred = False
        else:
            with self._context():
                self._fill()

    def start(self, step):
        if (step != self.steps + 1 or self.active != self.steps or step > self.last_step
                or self.adam.steps != self.steps or self.next_stage):
            raise RuntimeError("Duplicate or out-of-order dense forward")
        self._check_idle(self.steps)
        self.active = step
        if self.deferred:
            self._fence_source()
            with self._context():
                self._fill()

    def _hook(self, stage):
        def ready(module, inputs):
            if torch._C._current_graph_task_id() != -1:
                if self.deferred or self.queue or self.next_stage != len(self.end):
                    raise RuntimeError("Dense parameters were not ready before checkpoint replay")
                return
            if stage == 0 and self.active == self.steps:
                self.start(self.steps + 1)
            if self.active != self.steps + 1 or self.next_stage != stage:
                raise RuntimeError("Unexpected dense forward order")
            self._consume(self.end[stage])
            self.next_stage += 1
            if self.next_stage == len(self.end) and (self.deferred or self.queue):
                raise RuntimeError("At least one dense bucket was never consumed")
        return ready

    def publish(self, step):
        if (self.next_stage != len(self.end) or self.deferred or step != self.active
                or step != self.steps + 1 or self.adam.steps != step or step > self.last_step
                or any(b.launched != step or b.reduced != step or b.local[0].grad is not None
                       for b in self.order)):
            raise RuntimeError("Expected complete backward, AdamW and zero_grad before publishing")
        self._check_idle(step)
        self.steps = step
        self.issued = self.waited = self.next_stage = 0
        self.deferred = True
        if step in self.boundaries:
            self.flush()

    def flush(self):
        """Drain a publication inside its measured update, e.g. before saving."""
        if not self.steps or self.active != self.steps or self.next_stage:
            raise RuntimeError("Flush must follow a completed optimizer update")
        if self.deferred:
            self._check_idle(self.steps)
            self._fence_source()
            self._consume(len(self.order))
        if self.stream is not None:
            torch.npu.current_stream().synchronize()
        target = self.steps * len(self.order)
        if (self.deferred or self.queue or sum(self.issued_at) != target
                or sum(self.waited_at) != target):
            raise RuntimeError("Missing dense all-gather at timing boundary")
        if not self.drains or self.drains[-1] != self.steps:
            self.drains.append(self.steps)

    def audit(self):
        """Pure host-side verification. No final synchronization or communication."""
        if (self.deferred or self.queue or self.next_stage or self.steps != self.last_step
                or self.active != self.steps or self.adam.steps != self.steps
                or self.issued_at != self.waited_at or self.waited_at[0]):
            raise RuntimeError("Incomplete dense prefetch accounting")
        for t in self.boundaries:
            if t not in self.drains or sum(self.waited_at[1:t+1]) != t * len(self.order):
                raise RuntimeError("Dense publication crossed a measurement boundary")
        return dict(steps=self.steps, buckets=len(self.order), gathers=sum(self.waited_at),
                    lookahead=self.depth, flushed=list(self.drains),
                    per_step=self.waited_at[1:], timed_6_30=sum(self.waited_at[6:31]),
                    ring_bytes=sum(t.numel() * t.element_size() for t in self.ring),
                    shared_rs_group=self.rs is not None, stage_end=list(self.end))
