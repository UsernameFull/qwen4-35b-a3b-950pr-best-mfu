"""Expert parallelism with dense token AllGather and per-token ReduceScatter.

Only selected (token, expert) pairs enter grouped GEMMs. Segment reductions are
local to expert owners. These reductions can change BF16 rounding relative to
AllToAllV. The top-k probabilities have one gradient per original route.

collective_segment="triton" uses one writer per token in original top8 order.
collective_segment="ascendc_weighted" uses AscendC for weighted owner forward and
retains the AscendC plain path for OwnerInput's unweighted backward reduction.
collective_vjp="triton" fuses gradient lookup and per-route dP and dY.
Both default to "off". "cpu" is an explicit arithmetic oracle for tests.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from types import MethodType, SimpleNamespace

import torch
import torch.distributed as dist

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as error:
    if error.name != "triton":
        raise
    triton = None

_ACTIVE = ContextVar("collective_ep", default=None)


@contextmanager
def _using(slot, replay):
    old = _ACTIVE.set((slot, replay))
    try:
        yield
    finally:
        if replay:
            slot.route = None
        _ACTIVE.reset(old)


def context():
    slot = SimpleNamespace(route=None)
    return _using(slot, False), _using(slot, True)


def _gather(x, group, world, async_op=False):
    y = x.new_empty(x.shape[0] * world, *x.shape[1:])
    work = dist.all_gather_into_tensor(y, x.contiguous(), group=group, async_op=async_op)
    return (y, work) if async_op else y


def _reduce(x, group, world):
    result = x.new_empty(x.shape[0] // world, *x.shape[1:])
    dist.reduce_scatter_tensor(result, x.contiguous(), group=group)
    return result


def _transport(x, b, backward=False):
    use_mx = b.mx_dy if backward else b.mx_x
    if use_mx:
        from ep import _pack_mx, _unpack_mx
        packed, dtype, scale_dtype = _pack_mx(x)
        return _unpack_mx(_gather(packed, b.group, b.world), x.size(-1), dtype, scale_dtype)
    return _gather(x, b.group, b.world)


if triton is not None:

    @triton.jit
    def _token_sum(X, SCORE, INV, OUT, n, D: tl.constexpr, WEIGHTED: tl.constexpr,
                   BF_PRODUCT: tl.constexpr, BF_ACCUM: tl.constexpr, BF_WIRE: tl.constexpr):
        col = tl.arange(0, D)
        for token in range(tl.program_id(0), n, tl.num_programs(0)):
            total = tl.zeros((D,), dtype=tl.float32)
            # INV holds an owner-local expert row, or -1 for another owner.
            # Branch before dereferencing X or SCORE. Even an inactive slot
            # whose row zero contains NaNs cannot contaminate this token.
            for slot in range(8):
                row = tl.load(INV + token * 8 + slot)
                if row >= 0:
                    v = tl.load(X + row * D + col).to(tl.float32)
                    if WEIGHTED:
                        scale = tl.load(SCORE + row).to(tl.float32)
                        v = v * scale
                        if BF_PRODUCT:
                            v = tl.cast(v, tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
                    total = total + v
                    if BF_ACCUM:
                        total = tl.cast(total, tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
            if BF_WIRE:
                tl.store(OUT + token * D + col, tl.cast(total, tl.bfloat16, fp_downcast_rounding="rtne"))
            else:
                tl.store(OUT + token * D + col, total)

    @triton.jit
    def _route_vjp(Y, GRAD, SCORE, SLOTS, DY, DP, n, D: tl.constexpr,
                   BF_SCORE: tl.constexpr, BF_GRAD: tl.constexpr):
        col = tl.arange(0, D)
        for row in range(tl.program_id(0), n, tl.num_programs(0)):
            slot = tl.load(SLOTS + row).to(tl.int32)
            scale = tl.load(SCORE + row).to(tl.float32)
            dy = tl.load(GRAD + (slot // 8) * D + col).to(tl.float32)
            y = tl.load(Y + row * D + col).to(tl.float32)
            # The stock backward first multiplies two BF16 vectors and only
            # then converts to FP32 for the reduction.
            prod = y * dy
            if BF_GRAD:
                prod = tl.cast(prod, tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
            dp = tl.sum(prod, axis=0)
            weighted = dy * scale
            if BF_SCORE and BF_GRAD:
                tl.store(DY + row * D + col,
                         tl.cast(weighted, tl.bfloat16, fp_downcast_rounding="rtne"))
            else:
                tl.store(DY + row * D + col, weighted)
            if BF_SCORE:
                tl.store(DP + slot, tl.cast(dp, tl.bfloat16, fp_downcast_rounding="rtne"))
            else:
                tl.store(DP + slot, dp)


@lru_cache(maxsize=8)
def _cores(device):
    if triton is None or device.type not in ("npu", "privateuseone"):
        raise RuntimeError("Collective Triton kernels require triton-ascend and NPU tensors")
    cores = int(triton.runtime.driver.active.utils.get_device_properties(device.index)["num_vectorcore"])
    if cores < 1:
        raise RuntimeError("No vector cores available for collective routing")
    return cores


def _owner_map(slots, n):
    # slots is a contiguous slice of argsort(global_experts), hence injective.
    # Its inverse is shared across forward, replay and the input gradient.
    result = torch.full((n * 8,), -1, dtype=torch.int32, device=slots.device)
    if slots.numel():
        result.scatter_(0, slots, torch.arange(slots.numel(), dtype=torch.int32, device=slots.device))
    return result.view(n, 8)


def _geometry(x, route, mode):
    n, rows = route.tokens * route.binding.world, route.slots.numel()
    if (route.topk != 8 or x.ndim != 2 or x.dtype != torch.bfloat16 or x.size(0) != rows
            or route.scores.shape != (rows,) or route.scores.dtype != route.prob.dtype
            or route.scores.dtype not in (torch.bfloat16, torch.float32)
            or x.device != route.slots.device or x.device != route.scores.device
            or not route.scores.is_contiguous() or not route.slots.is_contiguous()):
        raise ValueError("Expected BF16 expert rows and a contiguous top8 owner plan")
    d = x.size(1)
    if min(n, d) <= 0 or d > 2048 or d & (d - 1) or max(rows * d, n * d, n * 8) >= 2**31:
        raise ValueError("Invalid token count, hidden width or 32-bit offset")
    if mode in ("triton", "ascendc_plain", "ascendc_weighted"):
        return n, rows, d, _cores(x.device)
    if mode != "cpu" or x.device.type != "cpu":
        raise ValueError("The CPU operator oracle only accepts CPU tensors")
    return n, rows, d, 0


def _local_segment(x, route, weighted):
    """Return only the dense local contribution, in the existing wire dtype."""
    b = route.binding
    n, rows, d, cores = _geometry(x, route, b.segment)
    result_dtype = route.scores.dtype if weighted else x.dtype
    accum_dtype = torch.float32 if b.fp32_accum else x.dtype
    wire_dtype = accum_dtype if b.fp32_wire else result_dtype
    if b.segment == "ascendc_weighted" and weighted:
        _validate_ascendc_weighted_contract(x, route.scores, wire_dtype)
    if not rows:
        return x.new_zeros((n, d), dtype=wire_dtype)
    inv = route.inverse
    if inv.shape != (n, 8) or inv.dtype != torch.int32 or inv.device != x.device or not inv.is_contiguous():
        raise ValueError("Bad top8 owner inverse")
    if b.segment == "cpu":
        out = x.new_zeros((n, d), dtype=accum_dtype)
        for slot in range(8):
            active = inv[:, slot] >= 0
            row = inv[active, slot].long()
            v = x[row]
            if weighted:
                v = v * route.scores[row, None]
            out[active] = out[active] + v.to(accum_dtype)
        return out.to(wire_dtype)
    if b.segment in ("ascendc_plain", "ascendc_weighted") and not weighted:
        if wire_dtype != torch.bfloat16:
            raise ValueError("AscendC plain segment requires BF16 accumulation and wire output")
        from native import segment_plain
        return segment_plain(x, inv, blocks=56, tile=4, depth=1)
    if b.segment == "ascendc_weighted" and weighted:
        from native import segment_weighted
        return segment_weighted(x, route.scores, inv, blocks=56, tile=4, depth=1)
    out = x.new_empty((n, d), dtype=wire_dtype)
    _token_sum[(min(n, cores),)](
        x.contiguous(), route.scores, inv, out, n, d, weighted,
        result_dtype == torch.bfloat16 or not b.fp32_accum, not b.fp32_accum,
        wire_dtype == torch.bfloat16, multibuffer=False)
    return out


def _validate_ascendc_weighted_contract(x, scores, wire_dtype):
    if (x.ndim != 2 or x.size(1) != 2048 or x.dtype != torch.bfloat16
            or scores.dtype != torch.bfloat16 or wire_dtype != torch.bfloat16):
        raise ValueError(
            "AscendC weighted segment requires hidden 2048 and BF16 scores/wire output")


def _local_vjp(y, grad, route):
    """Per-route dY and the owners' dense, disjoint contributions to dP."""
    n, rows, d, cores = _geometry(y, route, route.binding.vjp)
    if (grad.shape != (n, d) or grad.dtype not in (torch.float32, torch.bfloat16)
            or grad.device != y.device):
        raise ValueError("Invalid gathered top8 gradient")
    dp = route.scores.new_zeros((n * 8,))
    dy_dtype = torch.promote_types(grad.dtype, dp.dtype)
    if not rows:
        return y.new_empty((0, d), dtype=dy_dtype), dp
    if route.binding.vjp == "cpu":
        dy = grad.index_select(0, route.slots // 8)
        dots = (y * dy).sum(dim=1, dtype=torch.float32).to(dp.dtype)
        dp[route.slots] = dots
        return dy * route.scores[:, None], dp
    out = y.new_empty((rows, d), dtype=dy_dtype)
    _route_vjp[(min(rows, cores),)](
        y.contiguous(), grad.contiguous(), route.scores, route.slots, out, dp, rows,
        d, dp.dtype == torch.bfloat16, grad.dtype == torch.bfloat16, multibuffer=False)
    return out, dp


@torch.no_grad()
def _plan(owner, x, index, p, b):
    # Indices <256 and the BF16 probabilities are exactly representable in FP32.
    if p.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("Unexpected routing precision")
    if (b.segment != "off" or b.vjp != "off") and index.shape[1] != 8:
        raise ValueError("Collective routing kernels require top8")
    meta = torch.stack((index.float(), p.float()), -1)
    early = None
    if b.early:
        # Both collectives use one fixed EP sequence. Only the metadata is
        # required for the histogram, sort and variable owner extent.
        global_meta, meta_work = _gather(meta, b.group, b.world, async_op=True)
        data = x.detach().contiguous()
        full, work = _gather(data, b.group, b.world, async_op=True)
        early = (data, full, work)
        meta_work.wait()
    else:
        global_meta = _gather(meta, b.group, b.world)
    experts = owner.num_experts
    flat = global_meta[..., 0].reshape(-1).contiguous()
    counts = torch.histc(flat, bins=experts, min=0, max=experts).long()
    width = experts // b.world
    lo, hi = b.rank * width, (b.rank + 1) * width
    bounds = torch.stack((counts[:lo].sum(), counts[:hi].sum(), counts.sum()))
    order = torch.argsort(flat)
    first, stop, total = bounds.tolist()
    if total != flat.numel():
        if early is not None:
            early[2].wait()
        raise ValueError("Invalid expert ids")
    slots = order[first:stop].long().contiguous()
    rows = torch.div(slots, index.size(1), rounding_mode="floor")
    scores = global_meta[..., 1].reshape(-1).index_select(0, slots).to(p.dtype)
    b.forward += 1
    b.owner_routes += slots.numel()
    b.logical += index.numel()
    return SimpleNamespace(
        index=index.detach().clone(), prob=p.detach().clone(),
        counts=counts[lo:hi].contiguous(), slots=slots, rows=rows, scores=scores,
        inverse=_owner_map(slots, x.shape[0] * b.world) if b.segment != "off" else None,
        tokens=x.shape[0], topk=index.size(1), binding=b, owner=owner,
        versions=(owner.gate_up_proj._version, owner.down_proj._version),
        x_full=None, output=None, early=early, original=x.detach().clone() if b.keep else None)


def _segment(tensor, route, *, weighted):
    b = route.binding
    if b.segment != "off":
        local = _local_segment(tensor, route, weighted)
        result_dtype = route.scores.dtype if weighted else tensor.dtype
        return _reduce(local, b.group, b.world).to(result_dtype)
    out = torch.zeros(route.tokens * b.world, tensor.size(1),
                      dtype=torch.float32 if b.fp32_accum else tensor.dtype, device=tensor.device)
    if weighted:
        tensor = tensor * route.scores[:, None]
    if route.rows.numel():
        out.index_add_(0, route.rows, tensor.to(out.dtype))
    return _reduce(out if b.fp32_wire else out.to(tensor.dtype), b.group, b.world).to(tensor.dtype)


class OwnerInput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, route, replay):
        ctx.route = route
        b = route.binding
        if replay and b.keep_x:
            full = route.x_full
            route.x_full = None
            b.x_hits += 1
        else:
            if not replay and route.early is not None:
                data, full, work = route.early
                work.wait()
                route.early = None
                b.early_calls += 1
            else:
                full = _transport(x, b)
            if b.keep_x:
                route.x_full = full
        return full.index_select(0, route.rows)

    @staticmethod
    def backward(ctx, grad):
        return _segment(grad, ctx.route, weighted=False), None, None


class OwnerCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local_outputs, prob, route, replay):
        ctx.route = route
        ctx.save_for_backward(local_outputs)
        if replay and route.binding.keep_y:
            y = route.output
            route.output = None
            route.binding.y_hits += 1
            return y
        y = _segment(local_outputs, route, weighted=True)
        if route.binding.keep_y:
            route.output = y.detach()
        return y

    @staticmethod
    def backward(ctx, grad):
        local_outputs, = ctx.saved_tensors
        route = ctx.route
        b = route.binding
        gathered = _transport(grad, b, backward=True)
        if b.vjp != "off":
            dy, all_dp = _local_vjp(local_outputs, gathered, route)
            prob_grad = _reduce(all_dp.view(-1, route.topk), b.group, b.world)
            return dy, prob_grad, None, None
        dy = gathered.index_select(0, route.rows)
        del gathered
        # The backward of the probability multiply is a per-route dot.
        dp = (local_outputs * dy).sum(dim=1, dtype=torch.float32).to(route.prob.dtype)
        all_dp = dp.new_zeros(route.tokens * b.world * route.topk)
        if route.slots.numel():
            all_dp.scatter_(0, route.slots, dp)
        prob_grad = _reduce(all_dp.view(-1, route.topk), b.group, b.world)
        return dy * route.scores[:, None], prob_grad, None, None


def _experts(m, x, counts):
    if m._gather_binding.gmm != "reference":
        from moe import experts
        return experts(m, x, counts)
    from fsdp_turbo.distributed.expert_parallel.dispatcher import experts_computation
    return experts_computation(x, counts, m.gate_up_proj, m.down_proj, fused=True, weight_owner=m)


def _forward(self, x, index, prob):
    b = self._gather_binding
    slot, replay = _ACTIVE.get()
    if not replay:
        if slot.route is not None or x.ndim != 2 or index.shape != prob.shape or len(x) != len(index):
            raise RuntimeError("Unexpected expert checkpoint context or routing dimensions")
        route = slot.route = _plan(self, x, index, prob, b)
    else:
        route = slot.route
        if route is None or route.owner is not self:
            raise RuntimeError("Missing expert route on checkpoint replay")
        valid = (route.index == index).all() & (route.prob == prob).all()
        if route.original is not None:
            valid = valid & (route.original == x).all()
            route.original = None
        if route.versions != (self.gate_up_proj._version, self.down_proj._version):
            raise RuntimeError("Expert weights modified during checkpoint replay")
        b.checks.append(valid)
        b.replay += 1
    source = OwnerInput.apply(x, route, replay)
    local = _experts(self, source, route.counts)
    return OwnerCombine.apply(local, prob, route, replay)


def install(model, options):
    group = model._dispatch_group
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    layers = model.model.language_model.layers
    mode = options.get("collective_cache", "y")
    mx = options.get("collective_mx", "off")
    early = options.get("collective_prefetch", False)
    gmm = options.get("gmm", "reference")
    if gmm not in ("reference", "direct", "mx_dw"):
        raise ValueError("Unknown expert projection mode")
    if type(early) is not bool or (early and mx in ("x", "both")):
        raise ValueError("Early token gathering requires unquantized activations")
    segment = options.get("collective_segment", "off")
    vjp = options.get("collective_vjp", "off")
    if segment not in ("off", "triton", "ascendc_plain", "ascendc_weighted", "cpu") or vjp not in ("off", "triton", "cpu"):
        raise ValueError("Invalid collective segment or VJP backend")
    if mode not in ("off", "x", "y", "xy") or mx not in ("off", "x", "dy", "both"):
        raise ValueError("Invalid expert gather mode")
    cache_layers = set(options.get("collective_cache_layers", range(len(layers))))
    if not cache_layers <= set(range(len(layers))):
        raise ValueError("Invalid collective cache layer")
    for i, block in enumerate(layers):
        owner = block.mlp.experts
        assert owner.gate_up_proj.size(0) * world == owner.num_experts
        active = mode if i in cache_layers else "off"
        owner._gather_binding = SimpleNamespace(
            rank=rank, world=world, group=group, checks=[], forward=0, replay=0,
            keep=active != "off", keep_x="x" in active, keep_y="y" in active,
            x_hits=0, y_hits=0, logical=0, owner_routes=0,
            segment=segment, vjp=vjp, early=early, early_calls=0,
            gmm=gmm, direct_grad=0, empty_grad=0, mx_dw_calls=0,
            mx_x=mx in ("x", "both"), mx_dy=mx in ("dy", "both"),
            fp32_accum=options.get("collective_fp32", False),
            fp32_wire=options.get("collective_fp32_wire", False))
        owner.forward = MethodType(_forward, owner)
    return len(layers)


def verify(model):
    bindings = [block.mlp.experts._gather_binding for block in model.model.language_model.layers]
    valid = []
    for b in bindings:
        if b.gmm != "reference" and (b.direct_grad + b.empty_grad != 2*b.forward or
                                       b.mx_dw_calls != b.direct_grad*int(b.gmm=="mx_dw")):
            raise RuntimeError("Expert dW coverage mismatch")
        if b.early_calls != b.forward * int(b.early):
            raise RuntimeError("Incomplete overlapped token exchange")
        if b.forward != b.replay or len(b.checks) != 1:
            raise RuntimeError("Not exactly one recompute per expert layer")
        valid.extend(b.checks)
        b.checks.clear()
    passed = torch.stack(valid).all().int()
    dist.all_reduce(passed, op=dist.ReduceOp.MIN)
    if not passed.item():
        raise RuntimeError("Changed expert routing or activations on replay")
    return {name: sum(getattr(b, name) for b in bindings)
            for name in ("forward", "replay", "x_hits", "y_hits", "logical", "owner_routes", "early_calls",
                         "direct_grad", "empty_grad", "mx_dw_calls")}
