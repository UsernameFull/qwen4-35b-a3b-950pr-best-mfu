"""Publish the previous EP4 update during the next forward, before first use.

After ShardedAdam construction in engine.train, before any forward:

    adam.pair = staged(adam.pair, model.model.language_model.layers, len(batches))

The same owner Parameters and AdamW stay in place. The optimizer continues
to call finish_backward() and publish() once per step. There is no prefetch
for the initial checkpoint. Steps 1, 5, 30, 35 and the actual last step
fully publish before the meter ends, so steps 6..30 own exactly 25 complete
publications. An eight-step diagnostic also drains the profiler boundary 7.
For other explicit boundaries pass extra_flush, or call flush() before that
step's end timestamp. After the final step audit() checks without doing I/O.

transport="exchange" sends each BF16 owner half directly to its peer and
receives into the disjoint missing half via two-rank AlltoAllV. "p2p" does
the same via batched isend/irecv. The default "gather" is the original AG.
Optionally call pair.start(step) immediately after meter.begin() to overlap
the first few expert transfers with input preparation and embedding.
"""
from collections import deque
from contextlib import nullcontext

import torch
import torch.distributed as dist


class _Staged:
    def __init__(self, pair, layers, last_step, lookahead, extra_flush, transport):
        if (type(last_step) is not int or last_step < 1 or type(lookahead) is not int
                or not 1 <= lookahead <= 12):
            raise ValueError("Expected an explicit training length and lookahead of 1..12 layers")
        if pair is None or pair.steps or pair._updating or pair._flight or pair._ready:
            raise ValueError("Attach to a fresh EP4 ExpertShards instance only")
        self.pair, self.local = pair, pair.local
        self.transport = transport
        if transport not in ("gather", "exchange", "p2p"):
            raise ValueError("Choose gather, exchange or p2p for EP4 publication")
        self.group = pair.grid.pair
        self.replica = pair.grid.replica
        if (dist.get_world_size(self.group) != 2 or dist.get_rank(self.group) != self.replica
                or self.replica not in (0, 1)):
            raise ValueError("Expected precisely two EP4 optimizer owners in rank order")
        self.peer = dist.get_global_rank(self.group, 1 - self.replica)
        self.layers = len(layers)
        if self.layers < 1 or len(self.local) != 2*self.layers:
            raise ValueError("Expected two matrices for each decoder layer")
        for i, layer in enumerate(layers):
            experts = layer.mlp.experts
            for j, p in enumerate((experts.gate_up_proj, experts.down_proj)):
                if p is not pair._params[2*i+j] or self.local[2*i+j].shape != self.local[j].shape:
                    raise ValueError("Expected fixed-shape EP4 parameters in decoder order")
        self.last_step = last_step
        self.boundaries = {1, 5, 30, 35, last_step}.union(extra_flush)
        if last_step == 8:
            self.boundaries.add(7)
        self.lookahead = min(self.layers, lookahead)
        self.steps = 0
        self.issued = self.consumed = 0
        self.deferred = False
        self.drain_steps = []
        self.queue = deque()
        self.matrix_count = 0
        self.waited = 0
        self.completed = [0] * (last_step + 1)
        self.active = 0
        self.prepared = False
        self.outgoing, self.incoming, self.splits = [], [], []
        for p, q in zip(pair._params, pair.local):
            outgoing = q.detach()
            halves = p.detach().chunk(2, dim=0)
            incoming = halves[1 - self.replica]
            if (p.dtype != torch.bfloat16 or q.dtype != p.dtype or p.device != q.device
                    or not p.is_contiguous() or not outgoing.is_contiguous()
                    or not incoming.is_contiguous() or q.shape != incoming.shape
                    or outgoing.data_ptr() != halves[self.replica].data_ptr()
                    or abs(outgoing.data_ptr() - incoming.data_ptr()) != q.numel() * q.element_size()):
                raise ValueError("EP4 needs adjacent, disjoint BF16 halves with the owner view intact")
            self.outgoing.append(outgoing)
            self.incoming.append(incoming)
            split = [0, 0]
            split[1 - self.replica] = outgoing.shape[0]
            self.splits.append(split)
        device = self.local[0].device
        if device.type not in ("cpu", "npu"):
            raise ValueError("Only CPU/Gloo tests or Ascend/HCCL are supported")
        self.stream = torch.npu.Stream(device=device) if device.type == "npu" else None
        # AG needs disjoint send buffers. Direct peer transport uses the
        # original non-overlapping halves and needs no explicit send copy.
        with self._context():
            self.buffers = [[torch.empty_like(q) for q in self.local[:2]]
                            for _ in range(self.lookahead)] if transport == "gather" else []
        self.handles = [layer.register_forward_pre_hook(self._before(i), prepend=True)
                        for i, layer in enumerate(layers)]

    def _context(self):
        return torch.npu.stream(self.stream) if self.stream is not None else nullcontext()

    def _before(self, index):
        def ready(layer, inputs):
            if self.deferred:
                if torch._C._current_graph_task_id() != -1:
                    raise RuntimeError("Weights were not published before checkpoint replay")
                self._next(index)
        return ready

    def _launch(self, i):
        works = []
        for j in range(2):
            k = 2 * i + j
            src, dst = self.outgoing[k], self.incoming[k]
            if self.transport == "exchange":
                split = self.splits[k]
                works.append(dist.all_to_all_single(
                    dst, src, output_split_sizes=split, input_split_sizes=split,
                    group=self.group, async_op=True))
            elif self.transport == "p2p":
                # P2POp expects a global rank with a subgroup. Keep one
                # send and one receive per peer in each HCCL batch.
                send = dist.P2POp(dist.isend, src, self.peer, group=self.group)
                recv = dist.P2POp(dist.irecv, dst, self.peer, group=self.group)
                requests = dist.batch_isend_irecv([send, recv] if self.replica == 0 else [recv, send])
                if not requests:
                    raise RuntimeError("No P2P handle for a non-empty EP4 exchange")
                works.extend(requests)
            else:
                send = self.buffers[i % self.lookahead][j]
                send.copy_(src)
                works.append(dist.all_gather_into_tensor(
                    self.pair._params[k].detach(), send, group=self.group, async_op=True))
        self.queue.append((i, works))
        self.issued += 1
        self.matrix_count += 2

    def _fill(self):
        while self.issued < self.layers and len(self.queue) < self.lookahead:
            self._launch(self.issued)

    @torch.no_grad()
    def _prepare(self, measured_step):
        if (self.prepared or self.issued or self.consumed or self.queue
                or not self.deferred or not 1 <= measured_step <= self.last_step):
            raise RuntimeError("Duplicate or out-of-order EP4 preparation")
        self.active = measured_step
        self.prepared = True
        if self.stream is not None:
            self.stream.wait_stream(torch.npu.current_stream())
        with self._context():
            self._fill()

    def start(self, step):
        """Optional early launch inside the next measured step."""
        if step != self.steps + 1 or step > self.last_step:
            raise RuntimeError("Expected the next measured EP4 step")
        if self.deferred:
            self._prepare(step)

    @torch.no_grad()
    def _next(self, index):
        if index != self.consumed or not self.deferred:
            raise RuntimeError("EP4 forward departed from the registered decoder order")
        if not self.prepared:
            self._prepare(self.steps + 1)
        with self._context():
            self._fill()
            i, works = self.queue.popleft()
            if i != index:
                raise RuntimeError("EP4 gather was issued out of order")
            # Wait only for this layer's two collectives. Other HCCL work
            # remains in flight while the main stream executes the layer.
            for work in works:
                work.wait()
        if self.stream is not None:
            torch.npu.current_stream().wait_stream(self.stream)
        self.completed[self.active] += 2
        self.waited += 2
        self.consumed += 1
        # Queue the next peer payload *after* recording the consumer fence.
        # Even lookahead=1 can then overlap layer i+1 with layer i compute.
        # No peer transfer reads a layer already executing on the main stream.
        if self.transport != "gather" and self.issued < self.layers:
            with self._context():
                self._fill()
        if self.consumed == self.layers:
            if self.queue or self.issued != self.layers:
                raise RuntimeError("Incomplete EP4 publication")
            # Same postconditions as mesh.ExpertShards.publish(), after the
            # last matrix has established its consumer dependency.
            self.pair.steps += 1
            self.pair._cursor = len(self.pair._params) - 1
            self.pair._updating = False
            self.deferred = False
            self.prepared = False

    def finish_backward(self):
        if self.deferred or self.steps != self.pair.steps or self.steps >= self.last_step:
            raise RuntimeError("Missing EP4 publication or extra training step")
        self.pair.finish_backward()

    def publish(self):
        if (self.deferred or not self.pair._updating or self.steps >= self.last_step
                or any(q.grad is not None for q in self.local)):
            raise RuntimeError("Expected one AdamW and zero_grad before publishing")
        self.steps += 1
        self.issued = self.consumed = 0
        self.deferred = True
        if self.steps in self.boundaries:
            self.flush()

    @torch.no_grad()
    def flush(self):
        """Call inside the measured step, before a checkpoint or early exit."""
        if self.deferred and not self.prepared:
            self._prepare(self.steps)
        while self.deferred:
            self._next(self.consumed)
        if self.stream is not None:
            torch.npu.current_stream().synchronize()
        if (self.pair.steps != self.steps or self.queue or self.waited != self.matrix_count
                or self.matrix_count != 2 * self.layers * self.steps):
            raise RuntimeError("EP4 publication audit failed")
        if self.steps and (not self.drain_steps or self.drain_steps[-1] != self.steps):
            self.drain_steps.append(self.steps)

    def audit(self):
        """No implicit final communication outside the timing window."""
        if (self.deferred or self.queue or self.prepared or self.steps != self.last_step
                or self.steps != self.pair.steps or self.pair._updating
                or self.waited != self.matrix_count or sum(self.completed) != self.waited
                or self.matrix_count != 2 * self.layers * self.steps
                or any(s not in self.drain_steps or sum(self.completed[1:s+1]) != 2 * self.layers * s
                       for s in self.boundaries if 1 <= s <= self.steps)):
            raise RuntimeError("Missing a measured EP4 publication or boundary")
        return dict(steps=self.steps, matrices=self.matrix_count, flushed=list(self.drain_steps),
                    transport=self.transport, per_step=self.completed[1:],
                    timed_6_30=sum(self.completed[6:31]),
                    logical_peer_bytes_per_step=sum(p.numel() * p.element_size() for p in self.local),
                    lookahead=self.lookahead, send_bytes=sum(
                        t.numel()*t.element_size() for row in self.buffers for t in row))


def staged(pair, layers, last_step, lookahead=4, extra_flush=(), transport="gather"):
    return _Staged(pair, layers, last_step, lookahead, extra_flush, transport)


def bf16_shard(grid, layers):
    """Optional two-rank BF16 SUM in place of grid.shard(layers).

    Each dW is already BF16. For exactly two terms, rounding the sum to
    BF16 then scaling by 2**-3 commutes with scaling and then rounding
    in the normal range. Subnormal or overflowing values, or a different
    collective backend, require a separate audit. Do not generalize this
    optimization to more ranks, nonbinary divisors, or FP32 input grads.
    """
    from mesh import ExpertShards

    if grid._active or grid.world != 8 or dist.get_world_size(grid.pair) != 2:
        raise ValueError("Expected a fresh EP4 grid and exactly two partial gradients")

    class PairedBF16(ExpertShards):
        def _callback(self, index):
            @torch.no_grad()
            def collect(p):
                if self._updating or index > self._cursor or index in self._ready:
                    raise RuntimeError("Repeated expert gradient or missing publish")
                if p.grad is None or p.grad.dtype != torch.bfloat16 or self.local[index].grad is not None:
                    raise RuntimeError("Expected one fresh BF16 expert gradient")
                self._ready[index] = p.grad.detach()
                p.grad = None
                while self._cursor in self._ready:
                    idx = self._cursor
                    if len(self._flight) >= self.grid.depth:
                        self._retire()
                    full = self._ready.pop(idx).contiguous()
                    out = torch.empty_like(self.local[idx])
                    work = dist.reduce_scatter_tensor(
                        out, full, op=dist.ReduceOp.SUM, group=self.grid.pair, async_op=True)
                    self._flight.append((work, full, out, idx))
                    self._cursor -= 1
                # ExpertShards._retire consumes the same queue, divides by 8
                # exactly once and assigns the owner's BF16 gradient.
            return collect

    shards = PairedBF16(grid, layers)
    grid._active = True
    return shards
