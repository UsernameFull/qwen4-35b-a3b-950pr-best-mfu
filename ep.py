"""Exact BF16 expert dispatch and an optional MXFP8 transport for Qwen4 PT.

Call install(model, options) after TextPT.prepare. Supply context_fn=route_context
to each non-reentrant block checkpoint. Call verify(model) after the complete
backward and before any optimizer or parameter update.

ep='cached' preserves all BF16 routes. 'compact' sends one activation per
(source token, destination rank) and reconstructs the full route tensor before
the local expert permutation. The same destination may own several selected
experts. They all get the same BF16 vector. Gradients are returned separately
per route, in the original order, to the unchanged fused source permutation.
'direct' sends the same compact BF16 payload without constructing the full
source activation permutation. It expands received data directly in local
expert order. Native NPU permutation backward still reduces each token.
'mx', 'compact_mx' and 'direct_mx' opt into E4M3 dispatch with E8M0 scales.
The combine, routing weights, expert GEMMs and all backward traffic stay BF16.

With BF16 dispatch only, ep_save='dispatch', 'combine' or 'both' skips the
selected all-to-all on checkpoint replay. ep_save_layers selects a subset of
ep_layers. ep_save_mib bounds retained payloads across all live checkpoints
of this model and rank, at most 10240 MiB. Over-budget runs fail explicitly.
The combine cache stores a weighted output per token. Its adjoint computes
the full routing gradient on the expert owners from recomputed expert outputs.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MethodType

import torch
import torch.distributed as dist


_ACTIVE = ContextVar("qwen4_pt_expert_replay", default=None)


@dataclass
class _Slot:
    owner: object = None
    route: object = None
    saved: object = None


@contextmanager
def _phase(slot, replay):
    token = _ACTIVE.set((slot, replay))
    complete = False
    try:
        yield
        complete = True
    finally:
        # Non-reentrant checkpointing may interrupt the recomputed forward.
        _ACTIVE.reset(token)
        if replay or not complete:
            if slot.saved is not None:
                slot.saved.close()
                slot.saved = None
            slot.route = None
            slot.owner = None


def route_context():
    """Each checkpoint owns its own cache, even with multiple live graphs."""
    slot = _Slot()
    return _phase(slot, False), _phase(slot, True)


@dataclass
class _Budget:
    limit: int
    used: int = 0
    peak: int = 0
    vjp_checked: bool = False

    def acquire(self, charge):
        if self.used + charge > self.limit:
            raise RuntimeError(
                f"ep_save needs {self.used + charge} bytes for live checkpoints, "
                f"exceeding {self.limit}. Reduce ep_save_layers or concurrent checkpoints."
            )
        self.used += charge
        self.peak = max(self.peak, self.used)

    def release(self, charge):
        if not 0 <= charge <= self.used:
            raise RuntimeError("Invalid ep_save checkpoint accounting")
        self.used -= charge


@dataclass
class _Binding:
    group: object
    world: int
    rank: int
    compact: bool
    mx: bool
    immediate: bool
    direct: bool = False
    budget: _Budget | None = None
    save_dispatch: bool = False
    save_combine: bool = False
    dispatch_hits: int = 0
    combine_hits: int = 0
    checks: list = field(default_factory=list)
    forwards: int = 0
    replays: int = 0
    logical_rows: int = 0
    wire_rows: int = 0


@dataclass
class _Route:
    indices: torch.Tensor
    local_counts: torch.Tensor
    local_labels: torch.Tensor
    send: list[int]
    recv: list[int]
    wire_send: list[int]
    wire_recv: list[int]
    take: torch.Tensor | None = None
    expand: torch.Tensor | None = None
    inverse: torch.Tensor | None = None
    owner_inverse: torch.Tensor | None = None
    max_source_rows: int = 0
    max_wire_rows: int = 0


def _versions(owner):
    return tuple((id(p), p._version) for p in (owner.gate_up_proj, owner.down_proj))


class _Retained:
    """Owned only by one checkpoint, never by an expert or optimizer."""

    def __init__(self, owner, x, prob, route, inverse):
        binding = owner._ep_binding
        self.budget = binding.budget
        # Every rank reserves the same upper bound, derived from the counts
        # already gathered by all ranks. Even a skewed expert distribution
        # trips the limit on every rank before the next collective.
        tokens = route.max_source_rows // prob.shape[1]
        row_bytes = x.shape[1] * x.element_size()
        charge = tokens * row_bytes * (1 + int(binding.save_combine))
        charge += route.max_source_rows * prob.element_size()
        if route.inverse is None:
            charge += route.max_source_rows * 4
        if binding.save_dispatch:
            charge += route.max_wire_rows * row_bytes
        self.charge = charge
        self.budget.acquire(charge)
        try:
            self.versions = _versions(owner)
            self.x = x.detach().clone(memory_format=torch.contiguous_format)
            self.prob = prob.detach().clone(memory_format=torch.contiguous_format)
            if route.inverse is None:
                route.inverse = inverse.detach().flatten().to(dtype=torch.int32, copy=True)
            self.remote = None
            self.weighted = None
        except BaseException:
            self.budget.release(charge)
            raise

    def matches(self, owner, x, prob):
        if (self.versions != _versions(owner) or x.shape != self.x.shape
                or x.dtype != self.x.dtype or prob.dtype != self.prob.dtype):
            return self.x.new_zeros((), dtype=torch.bool)
        return (x.detach() == self.x).all() & (prob.detach() == self.prob).all()

    def close(self):
        self.x = self.prob = self.remote = self.weighted = None
        self.budget.release(self.charge)


def _ops():
    from fsdp_turbo.ops.moe import permute, unpermute
    from fsdp_turbo.distributed.expert_parallel.dispatcher import experts_computation

    return permute, unpermute, experts_computation


def _exchange(data, send, recv, group):
    result = data.new_empty((sum(recv), *data.shape[1:]))
    dist.all_to_all_single(result, data.contiguous(), output_split_sizes=recv,
                           input_split_sizes=send, group=group)
    return result


def _pack_mx(data):
    import torch_npu

    if data.dtype != torch.bfloat16 or data.shape[1] % 64:
        raise ValueError("MX dispatch expects BF16 and hidden size divisible by 64")
    # Transfer one complete scaled row as bytes in one collective. The last
    # 64 bytes of a 2048-wide row carry the shared exponents for its 32s.
    payload, scales = torch_npu.npu_dynamic_mx_quant(
        data.contiguous(), axis=-1, block_size=32, dst_type=torch.float8_e4m3fn,
        round_mode="rint", scale_alg=1,
    )
    if payload.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise RuntimeError("Unexpected MXFP8 dispatch data type")
    if scales.shape != (data.shape[0], data.shape[1] // 64, 2) or scales.element_size() != 1:
        raise RuntimeError("Unexpected MXFP8 dispatch scale layout")
    packed = torch.cat((payload.view(torch.uint8), scales.view(torch.uint8).flatten(1)), 1)
    return packed, payload.dtype, scales.dtype


def _unpack_mx(wire, width, dtype, scale_dtype):
    import torch_npu

    if wire.shape[0] == 0:
        return wire.new_empty((0, width), dtype=torch.bfloat16)
    payload = wire[:, :width].contiguous().view(dtype)
    scales = wire[:, width:].contiguous().view(scale_dtype).reshape(-1, width // 64, 2)
    result = torch_npu.npu_anti_mx_quant(
        payload, scales, axis=-1, dst_type=torch.bfloat16, src_type=torch.float8_e4m3fn,
    )
    if result.dtype != torch.bfloat16 or result.shape != (wire.shape[0], width):
        raise RuntimeError("Invalid dequantized expert input")
    return result


class _Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, permuted, route, binding):
        # The autograd input represents all routes. Compress only the bytes
        # in transit. No probability, output or gradient is combined here.
        ctx.group = binding.group
        ctx.send, ctx.recv = route.send, route.recv
        rows = permuted if route.take is None else permuted.index_select(0, route.take)
        if binding.mx:
            rows, dtype, scale_dtype = _pack_mx(rows)
        remote = _exchange(rows, route.wire_send, route.wire_recv, binding.group)
        if binding.mx:
            remote = _unpack_mx(remote, permuted.shape[-1], dtype, scale_dtype)
        if route.expand is not None:
            remote = remote.index_select(0, route.expand)
        return remote

    @staticmethod
    def backward(ctx, grad):
        # Route-wise VJP preserves the NPU permutation backward's reduction
        # order. For opt-in MX, the quantizer uses a straight-through gradient.
        return _exchange(grad, ctx.recv, ctx.send, ctx.group), None, None


def _source_gradient(grad, inverse, tokens, dtype, k):
    # Use the native adjoint of npu_moe_token_permute. Summing a compact
    # gradient per destination first would change BF16 reduction order.
    return torch.ops.npu.npu_moe_token_permute_grad_v2(
        grad, inverse, tokens, dtype, k, False,
    )


class _DirectDispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, route, binding):
        ctx.group = binding.group
        ctx.send, ctx.recv = route.send, route.recv
        ctx.tokens, ctx.k, ctx.dtype = x.shape[0], route.indices.shape[1], x.dtype
        ctx.save_for_backward(route.inverse, route.owner_inverse)
        # Quantization is row-local. Quantize only the original token rows,
        # even when a token is sent to several destination ranks.
        if binding.mx:
            packed, dtype, scale_dtype = _pack_mx(x)
            rows = packed.index_select(0, route.take)
            del packed
        else:
            rows = x.index_select(0, route.take)
        remote = _exchange(rows, route.wire_send, route.wire_recv, binding.group)
        del rows
        if binding.mx:
            remote = _unpack_mx(remote, x.shape[1], dtype, scale_dtype)
        if route.owner_inverse is None:
            return remote
        # The map already includes the owner-side expert sort.
        return remote.index_select(0, route.expand)

    @staticmethod
    def backward(ctx, grad):
        inverse, owner_inverse = ctx.saved_tensors
        if owner_inverse is not None:
            grad = grad.index_select(0, owner_inverse)
        full = _exchange(grad, ctx.recv, ctx.send, ctx.group)
        del grad
        dx = _source_gradient(full, inverse, ctx.tokens, ctx.dtype, ctx.k)
        return dx, None, None


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, owner_outputs, route, group):
        ctx.group, ctx.send, ctx.recv = group, route.send, route.recv
        return _exchange(owner_outputs, ctx.recv, ctx.send, group)

    @staticmethod
    def backward(ctx, grad):
        return _exchange(grad, ctx.send, ctx.recv, ctx.group), None, None


class _RetainedDispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, route, binding, saved, replay):
        ctx.group, ctx.send, ctx.recv = binding.group, route.send, route.recv
        ctx.direct = binding.direct
        if binding.direct:
            ctx.tokens, ctx.k, ctx.dtype = source.shape[0], route.indices.shape[1], source.dtype
            ctx.save_for_backward(route.inverse, route.owner_inverse)
        if replay:
            if saved.remote is None:
                raise RuntimeError("Missing ep_save dispatch in this checkpoint")
            binding.dispatch_hits += 1
            remote = saved.remote
        else:
            rows = source if route.take is None else source.index_select(0, route.take)
            remote = _exchange(rows, route.wire_send, route.wire_recv, binding.group)
            # Keep the received wire payload before duplicate expansion.
            saved.remote = remote.detach()
        if route.expand is not None and remote.shape[0]:
            remote = remote.index_select(0, route.expand)
        return remote

    @staticmethod
    def backward(ctx, grad):
        # Preserve the original route-wise adjoint and its BF16 reduction order.
        impl = _DirectDispatch if ctx.direct else _Dispatch
        dx, _, _ = impl.backward(ctx, grad)
        return dx, None, None, None, None


def _owner_vjp(grad, outputs, prob):
    """One independent native unpermute VJP per route on its expert owner."""
    count, width = outputs.shape
    if grad.shape != (count, width) or prob.shape != (count,):
        raise RuntimeError("Invalid ep_save owner-side routing gradients")
    if not count:
        return torch.empty_like(outputs), torch.empty_like(prob)
    identity = torch.arange(count, device=outputs.device, dtype=torch.int32)
    dy, dp = torch.ops.npu.npu_moe_token_unpermute_grad_v2(
        grad, identity, count, outputs.dtype, prob[:, None], False, None, outputs,
    )
    if (dy.shape != outputs.shape or dy.dtype != outputs.dtype or
            dp.shape != (count, 1) or dp.dtype != prob.dtype):
        raise RuntimeError("Unsupported NPU one-route unpermute gradient contract")
    return dy, dp.flatten()


def _check_owner_vjp(grad, outputs, prob, group):
    """Compare native top-k and one-route adjoints once, before any update."""
    k = prob.shape[1]
    n = min(64, grad.shape[0], outputs.shape[0] // k)
    ok = grad.new_ones((), dtype=torch.int32)
    if n:
        dz = grad[:n].contiguous()
        y = outputs[:n * k].contiguous()
        p = prob[:n].contiguous()
        identity = torch.arange(n * k, device=y.device, dtype=torch.int32)
        native_dy, native_dp = torch.ops.npu.npu_moe_token_unpermute_grad_v2(
            dz, identity, n * k, y.dtype, p, False, None, y,
        )
        dy, dp = _owner_vjp(dz.repeat_interleave(k, dim=0), y, p.flatten())
        ok = ((dy == native_dy).all() & (dp == native_dp.flatten()).all()).int()
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
    if not ok.item():
        raise RuntimeError("ep_save one-route unpermute differs from native top-k gradients")


class _RetainedCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, outputs, inverse, prob, route, binding, saved, replay):
        ctx.group, ctx.send, ctx.recv = binding.group, route.send, route.recv
        ctx.budget = binding.budget
        # Checkpointing evicts the owner outputs and recreates them on demand.
        # Never keep a strong reference to the original [routes, hidden] tensor.
        ctx.save_for_backward(outputs, inverse, prob)
        if replay:
            if saved.weighted is None:
                raise RuntimeError("Missing ep_save combine in this checkpoint")
            binding.combine_hits += 1
            return saved.weighted
        remote = _exchange(outputs, route.recv, route.send, binding.group)
        _, unpermute, _ = _ops()
        weighted = unpermute(remote, inverse, prob)
        if weighted.shape != saved.x.shape or weighted.dtype != saved.x.dtype:
            raise RuntimeError("Unexpected ep_save weighted activation layout")
        saved.weighted = weighted.detach().clone(memory_format=torch.contiguous_format)
        return weighted

    @staticmethod
    def backward(ctx, grad):
        outputs, inverse, prob = ctx.saved_tensors
        if not ctx.budget.vjp_checked:
            _check_owner_vjp(grad, outputs, prob, ctx.group)
            ctx.budget.vjp_checked = True
        # For z_i = sum_j p_ij * y_ij the source has dz_i and p_ij,
        # whereas the expert owns y_ij after recomputation. Send dz_i in
        # the usual backward all-to-all plus one scalar p per route. Return
        # one scalar dp_ij per route. There is no division by p, including
        # for exactly zero or underflowed routing probabilities.
        inv = inverse.flatten().int()
        raw = torch.arange(inv.numel(), device=inv.device, dtype=torch.int32)
        order = torch.empty_like(inv).scatter_(0, inv.long(), raw)
        ordered_prob = prob.flatten().index_select(0, order)
        owner_prob = _exchange(ordered_prob, ctx.send, ctx.recv, ctx.group)
        tokens = torch.div(order, prob.shape[1], rounding_mode="floor")
        expanded = grad.index_select(0, tokens)
        owner_grad = _exchange(expanded, ctx.send, ctx.recv, ctx.group)
        del expanded
        dy, owner_dp = _owner_vjp(owner_grad, outputs, owner_prob)
        del owner_grad
        source_dp = _exchange(owner_dp, ctx.recv, ctx.send, ctx.group)
        dp = source_dp.index_select(0, inv).view_as(prob)
        return dy, None, dp, None, None, None, None


def _begin_counts(index, experts, binding):
    # Integral IDs up to 255 and local counts up to 65536 are exact in FP32.
    counts = torch.histc(index.flatten().float(), bins=experts, min=0, max=experts).to(torch.int32)
    membership = None
    if binding.compact:
        owner = torch.div(index, experts // binding.world, rounding_mode="floor")
        ranks = torch.arange(binding.world, device=index.device, dtype=torch.int32)
        membership = owner.unsqueeze(-1) == ranks
        unique_counts = membership.any(1).sum(0, dtype=torch.int32)
        counts = torch.cat((counts, unique_counts))
    gathered = counts.new_empty(binding.world, counts.numel())
    handle = dist.all_gather_into_tensor(gathered.flatten(), counts, group=binding.group, async_op=True)
    return counts, gathered, handle, membership


def _compact_indices(route, membership, inverse, wire_sizes, receive_sizes, group, direct=False):
    # membership[token, slot, destination]. Pick the last matching slot
    # deterministically. This is only an activation representative. All slots
    # retain their separate outputs, routing probabilities and gradients.
    m, k, world = membership.shape
    device = inverse.device
    positions = torch.arange(1, k + 1, device=device, dtype=torch.int32)
    last = (membership.to(torch.int32) * positions[None, :, None]).amax(1).t().contiguous()
    present = last > 0
    ordinal = present.cumsum(1, dtype=torch.int32) - 1
    sizes_tx, sizes_rx = wire_sizes
    tx_prefix = sizes_tx.cumsum(0, dtype=torch.int32) - sizes_tx
    global_slot = torch.where(present, ordinal + tx_prefix[:, None] + 1, 0)
    token_base = torch.arange(m, device=device, dtype=torch.int32) * k
    representative = torch.where(present, last + token_base - 1, 0)
    # Destination-major unique rows. All missing entries write zero to an
    # unused sentinel, while each real slot is written exactly once.
    raw_rows = torch.empty(sum(route.wire_send) + 1, device=device, dtype=torch.int32)
    raw_rows.scatter_(0, global_slot.flatten().long(), representative.flatten())
    inv = inverse.flatten().to(torch.int32)
    route.take = (torch.div(raw_rows[1:], k, rounding_mode="floor")
                  if direct else inv.index_select(0, raw_rows[1:]))

    # Map each native source-permuted row to its within-destination ordinal.
    # Send only this small Int32 tensor once, during the original forward.
    raw_ordinal = (ordinal.t().unsqueeze(1) * membership.to(torch.int32)).sum(2, dtype=torch.int32)
    ordered = torch.empty_like(inv).scatter_(0, inv.long(), raw_ordinal.flatten())
    remote = _exchange(ordered, route.send, route.recv, group)
    rx_prefix = sizes_rx.cumsum(0, dtype=torch.int32) - sizes_rx
    route.expand = remote + torch.repeat_interleave(rx_prefix, receive_sizes, output_size=sum(route.recv))
    route.inverse = inv


@torch.no_grad()
def _small_permutation(x, indices, permute):
    # Only the inverse row IDs are needed. A small, aligned BF16 tag
    # matrix stays far below the full [65536, 2048] activation buffer.
    tags = x.new_zeros((indices.shape[0], 64))
    _, inverse = permute(tags, indices)
    return inverse.flatten().int()


@torch.no_grad()
def _owner_order(x, route, permute):
    if route.local_labels.numel():
        inv = _small_permutation(x, route.local_labels, permute)
        route.expand = torch.empty_like(route.expand).scatter_(0, inv.long(), route.expand)
        route.owner_inverse = inv


def _finish_counts(index, local_ids, inverse, experts, binding, pending):
    counts, gathered, handle, membership = pending
    handle.wait()
    world, rank = binding.world, binding.rank
    local = experts // world
    by_source = gathered[:, rank * local:(rank + 1) * local].contiguous()
    sends = counts[:experts].view(world, local).sum(1, dtype=torch.int32)
    receives = by_source.sum(1, dtype=torch.int32)
    sizes = [sends, receives]
    if binding.compact:
        sizes.extend((counts[experts:], gathered[:, experts + rank].contiguous()))
    if binding.budget is not None:
        if binding.save_dispatch:
            all_wire = (gathered[:, experts:] if binding.compact else
                        gathered[:, :experts].view(world, world, local).sum(2, dtype=torch.int32))
            sizes.append(all_wire.sum(0, dtype=torch.int32))
        sizes.append(gathered[:, :experts].sum(1, dtype=torch.int32))
    # One D2H for variable-split HCCL. Avoid a dynamic repeat_interleave
    # output-size sync and the old separate "(counts == 0).all()" sync.
    host = torch.stack(sizes).cpu().tolist()
    send, recv = host[:2]
    if sum(send) != index.numel():
        raise RuntimeError("Out-of-range or missing expert assignment")
    wire_send, wire_recv = host[2:4] if binding.compact else (send, recv)
    labels = torch.repeat_interleave(local_ids, by_source.flatten(), output_size=sum(recv))
    route = _Route(index, by_source.sum(0, dtype=torch.int64), labels, send, recv, wire_send, wire_recv)
    if binding.budget is not None:
        route.max_source_rows = max(host[-1])
        route.max_wire_rows = max(host[-2]) if binding.save_dispatch else 0
    if binding.compact:
        _compact_indices(route, membership, inverse, sizes[2:4], receives, binding.group, binding.direct)
    return route


def _check(values, group):
    # Every rank takes the same decision, including on a one-rank mismatch.
    ok = torch.stack(values).all().to(torch.int32)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
    if not ok.item():
        raise RuntimeError("Expert routing changed on checkpoint replay or retained inputs changed. "
                           "Refusing the training update.")


def expert_forward(self, x, indices, prob):
    """Same input and output contract as framework/model.py:expert_forward."""
    binding = self._ep_binding
    permute, unpermute, compute = _ops()
    scope = _ACTIVE.get()
    if scope is None:
        raise RuntimeError("Pass context_fn=ep.route_context to the non-reentrant block checkpoint")
    slot, replay = scope
    if x.ndim != 2 or indices.ndim != 2 or indices.shape != prob.shape or x.shape[0] != indices.shape[0]:
        raise ValueError("Expected flattened tokens and matching [tokens, topk] assignments")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("Expected integral routing indices")
    if binding.budget is not None and (x.dtype != torch.bfloat16 or prob.dtype != torch.bfloat16):
        raise TypeError("ep_save expects BF16 hidden states and routing probabilities")
    if replay:
        route = slot.route
        if slot.owner is not self or route is None or route.indices.shape != indices.shape:
            raise RuntimeError("Expert checkpoint does not own this layer and input")
        # Always dispatch according to the same graph's original assignment,
        # never the shape of an unrelated forward. A changed replay is fatal.
        same = (indices.int() == route.indices).all()
        if binding.budget is not None:
            if slot.saved is None:
                raise RuntimeError("ep_save checkpoint was already released")
            same = same & slot.saved.matches(self, x, prob)
        if binding.direct:
            inv = route.inverse
        else:
            rows, inv = permute(x, route.indices)
            if route.inverse is not None:
                same = same & (inv.flatten().int() == route.inverse).all()
        if binding.immediate:
            _check([same], binding.group)
        else:
            binding.checks.append(same)
        binding.replays += 1
    else:
        if slot.owner is not None:
            raise RuntimeError("Each expert block must have a distinct checkpoint context")
        index = indices.to(dtype=torch.int32, copy=True).contiguous()
        pending = _begin_counts(index, self.num_experts, binding)
        # Enqueue the local token permutation while HCCL exchanges the counts.
        if binding.direct:
            inv = _small_permutation(x, index, permute)
        else:
            rows, inv = permute(x, index)
        route = _finish_counts(index, self.local_ids, inv, self.num_experts, binding, pending)
        if binding.direct:
            _owner_order(x, route, permute)
        slot.owner, slot.route = self, route
        if binding.budget is not None:
            slot.saved = _Retained(self, x, prob, route, inv)
        binding.forwards += 1
        binding.logical_rows += sum(route.send)
        binding.wire_rows += sum(route.wire_send)

    if binding.save_dispatch:
        source = x if binding.direct else rows
        received = _RetainedDispatch.apply(source, route, binding, slot.saved, replay)
        del source
        if not binding.direct:
            del rows
    if binding.direct:
        grouped = received if binding.save_dispatch else _DirectDispatch.apply(x, route, binding)
        if binding.save_dispatch:
            del received
        restore = route.owner_inverse
    else:
        if not binding.save_dispatch:
            received = _Dispatch.apply(rows, route, binding)
            del rows
        if received.size(0):
            grouped, restore = permute(received, route.local_labels)
        else:
            grouped, restore = received, None
        del received
    # Retain FSDPTurbo's NPU grouped GEMM, SwiGLU and empty-owner behavior.
    result = compute(grouped, route.local_counts, self.gate_up_proj, self.down_proj,
                     fused=True, weight_owner=self)
    if restore is not None:
        result = unpermute(result, restore)
    if binding.save_combine:
        return _RetainedCombine.apply(result, inv, prob, route, binding, slot.saved, replay)
    result = _Combine.apply(result, route, binding.group)
    return unpermute(result, inv, prob)


def install(model, options):
    """Install once on the selected expert modules after TextPT.prepare."""
    mode = options.get("ep", "off")
    save = options.get("ep_save", "off")
    if save not in ("off", "dispatch", "combine", "both"):
        raise ValueError("ep_save must be 'off', 'dispatch', 'combine' or 'both'")
    if save != "off" and mode not in ("cached", "compact", "direct"):
        raise ValueError("ep_save requires a BF16 ep mode of cached, compact or direct")
    if save == "off" and ("ep_save_layers" in options or "ep_save_mib" in options):
        raise ValueError("ep_save_layers and ep_save_mib require ep_save")
    if mode == "off":
        return 0
    if mode not in ("cached", "compact", "mx", "compact_mx", "direct", "direct_mx"):
        raise ValueError(f"Unsupported expert dispatch {mode!r}")
    verification = options.get("ep_check", "deferred")
    if verification not in ("deferred", "immediate"):
        raise ValueError("ep_check must be 'deferred' or 'immediate'")
    layers = model.model.language_model.layers
    targets = options.get("ep_layers", list(range(len(layers))))
    if (not isinstance(targets, (list, tuple)) or not targets or
            any(type(i) is not int or not 0 <= i < len(layers) for i in targets)
            or len(set(targets)) != len(targets)):
        raise ValueError("Invalid zero-based expert layer indices")
    retained = ()
    budget = None
    if save != "off":
        retained = options.get("ep_save_layers", targets)
        if (not isinstance(retained, (list, tuple)) or not retained or
                any(type(i) is not int or i not in targets for i in retained)
                or len(set(retained)) != len(retained)):
            raise ValueError("ep_save_layers must be a nonempty subset of ep_layers")
        mib = options.get("ep_save_mib", 10240)
        if type(mib) is not int or not 1 <= mib <= 10240:
            raise ValueError("ep_save_mib must be an integer from 1 through 10240")
        budget = _Budget(mib * 1024**2)
    group = getattr(model, "_dispatch_group", dist.group.WORLD)
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    selected = [layers[i].mlp.experts for i in targets]
    for owner in selected:
        if (owner.num_experts % world or owner.local_ids.numel() != owner.num_experts or
                owner.gate_up_proj.shape[0] != owner.num_experts // world or
                owner.down_proj.shape[0] != owner.num_experts // world):
            raise RuntimeError("Expected equal contiguous shards of global experts")
        if hasattr(owner, "_ep_binding"):
            raise RuntimeError("Cannot change an active expert dispatch")
    for index, owner in zip(targets, selected):
        owner._ep_binding = _Binding(group, world, rank, mode.startswith(("compact", "direct")),
                                     mode.endswith("mx"), verification == "immediate",
                                     direct=mode.startswith("direct"),
                                     budget=budget if index in retained else None,
                                     save_dispatch=index in retained and save in ("dispatch", "both"),
                                     save_combine=index in retained and save in ("combine", "both"))
        owner.forward = MethodType(expert_forward, owner)
    return len(selected)


def verify(model):
    """Collect all per-route replay checks into one sync before optimizer.step."""
    bindings = [m._ep_binding for m in model.modules() if hasattr(m, "_ep_binding")]
    if not bindings or any(not b.forwards or b.forwards != b.replays for b in bindings):
        raise RuntimeError("Incomplete expert replay. Call verify after the full backward.")
    checks = [proof for b in bindings for proof in b.checks]
    if checks:
        _check(checks, dist.group.WORLD)
        for b in bindings:
            b.checks.clear()
    report = {key: sum(getattr(b, key) for b in bindings)
              for key in ("forwards", "replays", "logical_rows", "wire_rows")}
    retained = [b for b in bindings if b.budget is not None]
    if retained:
        budget = retained[0].budget
        if any(b.save_combine for b in retained) and not budget.vjp_checked:
            raise RuntimeError("ep_save native combine gradients were never verified")
        if budget.used or any(b.budget is not budget or
                              b.dispatch_hits != int(b.save_dispatch) * b.forwards or
                              b.combine_hits != int(b.save_combine) * b.forwards
                              for b in retained):
            raise RuntimeError("ep_save retained an incomplete checkpoint or missed a selected exchange")
        report.update(ep_save_peak_bytes=budget.peak, ep_save_live_bytes=budget.used,
                      ep_save_dispatch=sum(b.dispatch_hits for b in retained),
                      ep_save_combine=sum(b.combine_hits for b in retained),
                      ep_save_vjp_checked=budget.vjp_checked)
    return report
