"""Qwen4 hyper-connections with per-stream RMSNorm and BF16 rounding.

Qwen4MoeTextGatedResidual has four channels with separate RMS statistics and
8192 learned offsets, including on the final mixer. The decoder is patched
only when hc_inject is requested explicitly.

hc_norm = npu           FP32 per-stream CANN RMSNorm, then FP32 scaling
          replay        original FP32 statistics, compact activation replay
          triton        original FP32 statistics, fused scale and backward
          triton_fast   fused statistics too, separate numerical experiment
          ascendc       four independent streams in one AIV forward pass and
                        a four-row Triton residual VJP on decoder layers
          eager         retain the original norm
hc_mix  = triton        fuse the BF16 product, mean and their backward
          triton_sigmoid also fuse BF16 sigmoid, recomputing it in backward
          eager         retain the original gate and mean
hc_inject = triton      fuse residual addition after attention and MLP
            eager       restore the original decoder
hc_merge_inject=True    fuse the 4-way projection input gradient and Add into
                        triton_sigmoid backward (independent of hc_inject)
hc_skip_grad=True       return the skip path through the Triton norm so its
                        backward can add both BF16 gradients before storing
"""

from functools import lru_cache, wraps

import torch
from torch import nn

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as error:
    if error.name != "triton":
        raise
    triton = None


if triton is not None:

    @triton.jit
    def _norm_fwd(X, W, R, Y, rows, eps, D: tl.constexpr, TILE: tl.constexpr, STATS: tl.constexpr):
        # Each program owns one stream. Its gain vector can stay in UB.
        pid = tl.program_id(0)
        group = pid % 4
        col = tl.arange(0, D)
        gamma = 1.0 + tl.load(W + group * D + col).to(tl.float32)
        for base in range((pid // 4) * TILE, rows, (tl.num_programs(0) // 4) * TILE):
            row = base + tl.arange(0, TILE)
            stream = row * 4 + group
            off = stream[:, None] * D + col[None, :]
            active = row < rows
            z = tl.load(X + off, active[:, None], other=0.0).to(tl.float32)
            if STATS:
                r = tl.rsqrt(tl.sum(z * z, axis=1) / D + eps)
                tl.store(R + stream, r, active)
            else:
                r = tl.load(R + stream, active, other=0.0)
            value = (z * r[:, None]) * gamma[None, :]
            tl.store(Y + off, tl.cast(value, tl.bfloat16, fp_downcast_rounding="rtne"), active[:, None])

    @triton.jit
    def _norm_bwd(X, W, R, DY, DX, PART, SKIP, rows, D: tl.constexpr, TILE: tl.constexpr, ADD: tl.constexpr):
        pid = tl.program_id(0)
        group = pid % 4
        col = tl.arange(0, D)
        gamma = 1.0 + tl.load(W + group * D + col).to(tl.float32)
        accum = tl.zeros((D,), dtype=tl.float32)
        for base in range((pid // 4) * TILE, rows, (tl.num_programs(0) // 4) * TILE):
            row = base + tl.arange(0, TILE)
            stream = row * 4 + group
            off = stream[:, None] * D + col[None, :]
            active = row < rows
            x = tl.load(X + off, active[:, None], other=0.0).to(tl.float32)
            dy = tl.load(DY + off, active[:, None], other=0.0).to(tl.float32)
            r = tl.load(R + stream, active, other=0.0)
            dz = dy * gamma[None, :]
            dr = tl.sum(dz * x, axis=1)
            dvar = (-0.5 * dr) * (r * r * r)
            dx = dz * r[:, None] + (dvar / D)[:, None] * (2.0 * x)
            accum += tl.sum(dy * (x * r[:, None]), axis=0)
            if ADD:
                residual = tl.load(SKIP + off, active[:, None], other=0.0).to(tl.float32)
                rounded = tl.cast(dx, tl.bfloat16, fp_downcast_rounding="rtne")
                dx = rounded.to(tl.float32) + residual
            tl.store(DX + off, tl.cast(dx, tl.bfloat16, fp_downcast_rounding="rtne"), active[:, None])
        # Every program writes a private row, without atomic updates.
        tl.store(PART + pid * D + col, accum)

    @triton.jit
    def _mix_fwd(GATE, NORM, OUT, rows, D: tl.constexpr, TILE: tl.constexpr, SIGMOID: tl.constexpr):
        col = tl.arange(0, D)
        for base in range(tl.program_id(0) * TILE, rows, tl.num_programs(0) * TILE):
            row = base + tl.arange(0, TILE)
            active = row[:, None] < rows
            total = tl.zeros((TILE, D), dtype=tl.float32)
            for channel in tl.static_range(4):
                off = (row * 4 + channel)[:, None] * D + col[None, :]
                gate = tl.load(GATE + off, active, other=0.0).to(tl.float32)
                value = tl.load(NORM + off, active, other=0.0).to(tl.float32)
                if SIGMOID:
                    gate = tl.cast(tl.sigmoid(gate), tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
                # Eager multiplies in BF16 *before* reducing four channels.
                product = tl.cast(gate * value, tl.bfloat16, fp_downcast_rounding="rtne")
                total += product.to(tl.float32)
            dst = row[:, None] * D + col[None, :]
            tl.store(OUT + dst, tl.cast(total * 0.25, tl.bfloat16, fp_downcast_rounding="rtne"), active)

    @triton.jit
    def _mix_bwd(GATE, NORM, DY, DG, DX, rows, D: tl.constexpr, TILE: tl.constexpr):
        col = tl.arange(0, D)
        for base in range(tl.program_id(0) * TILE, rows, tl.num_programs(0) * TILE):
            row = base + tl.arange(0, TILE)
            active = row[:, None] < rows
            dy = tl.load(DY + row[:, None] * D + col[None, :], active, other=0.0).to(tl.float32)
            du = tl.cast(dy * 0.25, tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
            for channel in tl.static_range(4):
                off = (row * 4 + channel)[:, None] * D + col[None, :]
                gate = tl.load(GATE + off, active, other=0.0).to(tl.float32)
                value = tl.load(NORM + off, active, other=0.0).to(tl.float32)
                tl.store(DG + off, tl.cast(du * value, tl.bfloat16, fp_downcast_rounding="rtne"), active)
                tl.store(DX + off, tl.cast(du * gate, tl.bfloat16, fp_downcast_rounding="rtne"), active)

    @triton.jit
    def _sigmoid_mix_bwd(LOGIT, NORM, DY, DG, DX, W, DP, rows,
                         D: tl.constexpr, TILE: tl.constexpr, MERGE: tl.constexpr):
        # One program owns one stream. A small four-column projection VJP
        # then needs only four persistent vectors in the vector core's UB.
        pid = tl.program_id(0)
        stream = pid % 4
        col = tl.arange(0, D)
        if MERGE:
            woff = stream * D + col
            w0 = tl.load(W + woff).to(tl.float32)
            w1 = tl.load(W + 4 * D + woff).to(tl.float32)
            w2 = tl.load(W + 8 * D + woff).to(tl.float32)
            w3 = tl.load(W + 12 * D + woff).to(tl.float32)
        for base in range((pid // 4) * TILE, rows, (tl.num_programs(0) // 4) * TILE):
            row = base + tl.arange(0, TILE)
            active = row < rows
            off = (row * 4 + stream)[:, None] * D + col[None, :]
            logit = tl.load(LOGIT + off, active[:, None], other=0.0).to(tl.float32)
            norm = tl.load(NORM + off, active[:, None], other=0.0).to(tl.float32)
            dy = tl.load(DY + row[:, None] * D + col[None, :], active[:, None], other=0.0).to(tl.float32)
            du = tl.cast(dy * 0.25, tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
            gate = tl.cast(tl.sigmoid(logit), tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
            dgate = tl.cast(du * norm, tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
            # BF16 SigmoidBackward widens the stored BF16 output and dGate.
            # Differentiating through the unrounded sigmoid changes gradients.
            dlogit = dgate * (1.0 - gate) * gate
            tl.store(DG + off, tl.cast(dlogit, tl.bfloat16, fp_downcast_rounding="rtne"), active[:, None])
            direct = tl.cast(du * gate, tl.bfloat16, fp_downcast_rounding="rtne")
            if MERGE:
                d0 = tl.load(DP + row * 4, active, other=0.0).to(tl.float32)
                d1 = tl.load(DP + row * 4 + 1, active, other=0.0).to(tl.float32)
                d2 = tl.load(DP + row * 4 + 2, active, other=0.0).to(tl.float32)
                d3 = tl.load(DP + row * 4 + 3, active, other=0.0).to(tl.float32)
                projection = d0[:, None] * w0[None, :] + d1[:, None] * w1[None, :]
                projection += d2[:, None] * w2[None, :]
                projection += d3[:, None] * w3[None, :]
                projection_bf = tl.cast(projection, tl.bfloat16, fp_downcast_rounding="rtne")
                direct = tl.cast(direct.to(tl.float32) + projection_bf.to(tl.float32),
                                 tl.bfloat16, fp_downcast_rounding="rtne")
            tl.store(DX + off, direct, active[:, None])

    @triton.jit
    def _inject_fwd(SKIP, X, W, Y, rows, D: tl.constexpr, TILE: tl.constexpr):
        col = tl.arange(0, D)
        for base in range(tl.program_id(0) * TILE, rows, tl.num_programs(0) * TILE):
            row = base + tl.arange(0, TILE)
            active = row < rows
            data = row[:, None] * D + col[None, :]
            x = tl.load(X + data, active[:, None], other=0.0).to(tl.float32)
            for channel in tl.static_range(4):
                stream = row * 4 + channel
                off = stream[:, None] * D + col[None, :]
                skip = tl.load(SKIP + off, active[:, None], other=0.0).to(tl.float32)
                w = tl.load(W + stream, active, other=0.0).to(tl.float32)
                inc = tl.cast(x * w[:, None], tl.bfloat16, fp_downcast_rounding="rtne")
                result = skip + inc.to(tl.float32)
                tl.store(Y + off, tl.cast(result, tl.bfloat16, fp_downcast_rounding="rtne"), active[:, None])

    @triton.jit
    def _inject_bwd(X, W, DY, DX, DW, rows, D: tl.constexpr, TILE: tl.constexpr):
        col = tl.arange(0, D)
        for base in range(tl.program_id(0) * TILE, rows, tl.num_programs(0) * TILE):
            row = base + tl.arange(0, TILE)
            active = row < rows
            data = row[:, None] * D + col[None, :]
            x = tl.load(X + data, active[:, None], other=0.0).to(tl.float32)
            dx = tl.zeros((TILE, D), dtype=tl.float32)
            for channel in tl.static_range(4):
                stream = row * 4 + channel
                off = stream[:, None] * D + col[None, :]
                dy = tl.load(DY + off, active[:, None], other=0.0).to(tl.float32)
                w = tl.load(W + stream, active, other=0.0).to(tl.float32)
                weighted = tl.cast(dy * w[:, None], tl.bfloat16, fp_downcast_rounding="rtne")
                dx += weighted.to(tl.float32)
                product = tl.cast(dy * x, tl.bfloat16, fp_downcast_rounding="rtne")
                dw = tl.sum(product.to(tl.float32), axis=1)
                tl.store(DW + stream, tl.cast(dw, tl.bfloat16, fp_downcast_rounding="rtne"), active)
            tl.store(DX + data, tl.cast(dx, tl.bfloat16, fp_downcast_rounding="rtne"), active[:, None])


@lru_cache(maxsize=8)
def _cores(device):
    if triton is None or device.type not in ("npu", "privateuseone"):
        raise RuntimeError("Requested HC Triton kernels require triton-ascend and NPU tensors")
    prop = triton.runtime.driver.active.utils.get_device_properties(device.index)
    return int(prop["num_vectorcore"])


def _plan(x, width):
    if (x.dtype != torch.bfloat16 or x.size(-1) != 4 * width or x.numel() == 0
            or width > 2048 or width & (width - 1)):
        raise ValueError("HC Triton expects four BF16 streams of power-of-two width up to 2048")
    rows = x.numel() // x.size(-1)
    return rows, _cores(x.device)


class _TritonNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, width, eps, fused_stats):
        rows, cores = _plan(x, width)
        programs = 4 * min(max(1, cores // 4), (rows + 1) // 2)
        x, weight = x.contiguous(), weight.contiguous()
        y = torch.empty_like(x)
        if fused_stats:
            r = torch.empty(rows * 4, device=x.device, dtype=torch.float32)
        else:
            r = torch.rsqrt(x.reshape(-1, width).float().pow(2).mean(-1, keepdim=True) + eps)
        _norm_fwd[(programs,)](x, weight, r, y, rows, eps, width, 2, fused_stats, multibuffer=False)
        ctx.save_for_backward(x, weight, r)
        ctx.shape = (rows, programs, width)
        return y

    @staticmethod
    def backward(ctx, dy, dskip=None):
        x, weight, r = ctx.saved_tensors
        rows, programs, width = ctx.shape
        dx = torch.empty_like(x)
        part = torch.empty((programs // 4, 4 * width), device=x.device, dtype=torch.float32)
        skip = x if dskip is None else dskip.contiguous()
        _norm_bwd[(programs,)](x, weight, r, dy.contiguous(), dx, part, skip,
                              rows, width, getattr(ctx,"bwd_tile",2), dskip is not None, multibuffer=False)
        return dx, part.sum(0).to(weight.dtype), None, None, None


class _TritonResidualNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, width, eps, fused_stats):
        # A read-only alias lets the residual gradient reach this very same
        # VJP. No activation or gradient buffer is modified in place.
        return _TritonNorm.forward(ctx, x, weight, width, eps, fused_stats), x

    @staticmethod
    def backward(ctx, dy, dskip):
        return _TritonNorm.backward(ctx, dy, dskip)


class _AscendResidualNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, width, eps, tile):
        from native import rms_forward
        rows,cores=_plan(x,width)
        if (width!=2048 or cores!=56 or weight.shape!=(8192,) or
                type(tile) is not int or tile not in (1,2)):
            raise ValueError("Requires four 2048-wide HC streams on 950PR")
        x,weight=x.contiguous(),weight.contiguous()
        y,r=rms_forward(x,weight,eps,tile)
        ctx.save_for_backward(x,weight,r)
        ctx.shape=(rows,cores,width)
        ctx.bwd_tile=4
        return y,x

    @staticmethod
    def backward(ctx,dy,dskip):
        return _TritonNorm.backward(ctx,dy,dskip)


class _AscendSplitNorm(torch.autograd.Function):
    """Two views of the same normalized values give us distinct adjoints.

    The mix and low-rank branches read identical BF16 values. Autograd
    supplies the contributions separately so the AIV kernel can add them
    in UB instead of materializing a third full-size gradient tensor.
    """
    @staticmethod
    def forward(ctx,x,weight,width,eps,tile):
        y,skip=_AscendResidualNorm.forward(ctx,x,weight,width,eps,tile)
        return y,y.view_as(y),skip

    @staticmethod
    def backward(ctx,direct,down,dskip):
        from native import rms_vjp
        x,weight,r=ctx.saved_tensors
        dx,dw=rms_vjp(x,direct.contiguous(),down.contiguous(),dskip.contiguous(),r,weight)
        return dx,dw,None,None,None


class _TritonMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, norm, width):
        rows, cores = _plan(norm, width)
        if gate.shape != norm.shape or gate.dtype != norm.dtype:
            raise ValueError("HC gate shape and precision must match the four streams")
        programs = min(cores, (rows + 1) // 2)
        gate, norm = gate.contiguous(), norm.contiguous()
        mixed = norm.new_empty((*norm.shape[:-1], width))
        _mix_fwd[(programs,)](gate, norm, mixed, rows, width, 2, False, multibuffer=False)
        ctx.save_for_backward(gate, norm)
        ctx.shape = (rows, programs, width)
        return mixed

    @staticmethod
    def backward(ctx, dy):
        gate, norm = ctx.saved_tensors
        rows, programs, width = ctx.shape
        dg, dx = torch.empty_like(gate), torch.empty_like(norm)
        _mix_bwd[(programs,)](gate, norm, dy.contiguous(), dg, dx, rows, width, 2, multibuffer=False)
        return dg, dx, None


class _TritonSigmoidMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, norm, width, inject_weight, tile):
        rows, cores = _plan(norm, width)
        if logits.shape != norm.shape or logits.dtype != norm.dtype or logits.device != norm.device:
            raise ValueError("HC gate logits must match the normalized streams")
        merge = inject_weight is not None
        if merge and (inject_weight.shape != (4, 4 * width) or inject_weight.dtype != norm.dtype
                      or inject_weight.device != norm.device or not inject_weight.is_contiguous()):
            raise ValueError("HC injection expects a contiguous BF16 [4, 4 * width] projection")
        if type(tile) is not int or tile not in (1, 2):
            raise ValueError("Expected hc_mix_tile of 1 or 2")
        programs = min(cores, (rows + tile - 1) // tile)
        logits, norm = logits.contiguous(), norm.contiguous()
        mixed = norm.new_empty((*norm.shape[:-1], width))
        _mix_fwd[(programs,)](logits, norm, mixed, rows, width, tile, True, multibuffer=False)
        # Keep the FP32 sigmoid out of HBM. Checkpointing can evict both
        # BF16 tensors and recompute them using the original projection.
        ctx.save_for_backward(logits, norm, inject_weight)
        ctx.meta = rows, cores, width, tile
        if merge:
            return mixed, nn.functional.linear(norm, inject_weight)
        return mixed

    @staticmethod
    def backward(ctx, dy, dp=None):
        logits, norm, inject_weight = ctx.saved_tensors
        rows, cores, width, tile = ctx.meta
        merge = inject_weight is not None
        programs = 4 * min(max(1, cores // 4), (rows + tile - 1) // tile)
        dg, dx = torch.empty_like(logits), torch.empty_like(norm)
        if merge:
            dp = dp.contiguous()
            weight = inject_weight
        else:
            dp, weight = dy, norm
        _sigmoid_mix_bwd[(programs,)](logits, norm, dy.contiguous(), dg, dx, weight, dp,
                                      rows, width, tile, merge, multibuffer=False)
        dw = dp.view(rows, 4).t() @ norm.view(rows, 4 * width) if merge else None
        return dg, dx, None, dw, None


class _TritonInject(torch.autograd.Function):
    @staticmethod
    def forward(ctx, skip, branch, weights):
        width = branch.size(-1)
        rows, cores = _plan(skip, width)
        if (skip.shape[:-1] != branch.shape[:-1] or weights.shape != (*skip.shape[:-1], 4)
                or skip.dtype != weights.dtype or skip.dtype != branch.dtype):
            raise ValueError("Incompatible residual, branch or injection weights")
        programs = min(cores, (rows + 1) // 2)
        branch, weights = branch.contiguous(), weights.contiguous()
        out = torch.empty_like(skip, memory_format=torch.contiguous_format)
        _inject_fwd[(programs,)](skip.contiguous(), branch, weights, out, rows, width, 2, multibuffer=False)
        ctx.save_for_backward(branch, weights)
        ctx.shape = (rows, programs, width)
        return out

    @staticmethod
    def backward(ctx, dy):
        branch, weights = ctx.saved_tensors
        rows, programs, width = ctx.shape
        dx, dw = torch.empty_like(branch), torch.empty_like(weights)
        _inject_bwd[(programs,)](branch, weights, dy.contiguous(), dx, dw, rows, width, 2, multibuffer=False)
        return dy, dx, dw


def inject(skip, branch, weights):
    """Use directly from a custom decoder without installing a decoder patch."""
    return _TritonInject.apply(skip, branch, weights)


@lru_cache(maxsize=8)
def _unit_weight(device, width):
    return torch.ones(width, device=device, dtype=torch.float32)


def _native(x, weight, width, eps):
    import torch_npu

    # Normalization axes follow gamma's shape in npu_rms_norm. Passing
    # [4,2048] or [8192] directly would incorrectly pool all four streams.
    z = x.reshape(-1, width).float()
    unit = _unit_weight(x.device, width)
    norm = torch_npu.npu_rms_norm(z, unit, epsilon=eps)[0]
    return (norm.reshape_as(x) * (1.0 + weight.float())).to(x.dtype)


class _Replay(torch.autograd.Function):
    """Keep one rstd per stream and token, instead of large FP32 activations."""

    @staticmethod
    def forward(ctx, x, weight, width, eps):
        z = x.reshape(-1, width).float()
        r = torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + eps)
        ctx.save_for_backward(x, weight, r)
        ctx.width = width
        return ((z * r).reshape_as(x) * (1.0 + weight.float())).to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        x, weight, r = ctx.saved_tensors
        z = x.reshape(-1, ctx.width).float()
        dy = dy.float()
        dw = (dy * (z * r).reshape_as(x)).sum_to_size(weight.shape)
        dz = (dy * (1.0 + weight.float())).reshape_as(z)
        # Respect the original mean -> rsqrt -> scale chain rule. A fused
        # equivalent with different FP32 reduction order can change routing.
        dr = (dz * z).sum(dim=-1, keepdim=True)
        dvar = (-0.5 * dr) * r.pow(3)
        dx = dz * r + (dvar / ctx.width) * (2.0 * z)
        return dx.reshape_as(x).to(x.dtype), dw.to(weight.dtype), None, None


def grouped_rms(x, weight, width, eps, mode):
    if x.size(-1) != weight.numel() or x.size(-1) % width:
        raise ValueError("Invalid HC width, offset length or number of groups")
    if mode == "npu":
        return _native(x, weight, width, eps)
    if mode == "replay":
        return _Replay.apply(x, weight, width, eps)
    if mode in ("triton", "triton_fast"):
        return _TritonNorm.apply(x, weight, width, eps, mode == "triton_fast")
    raise ValueError(f"Unknown hc_norm mode {mode!r}")


def forward(self, hyper_input, *, mode="npu", mix="eager", merge_inject=False,
            skip_grad=False, mix_tile=2, asc_mix=False):
    """Retain the trained modules, parameter shapes and projection order."""
    count, width = self.hc_count, self.hidden_size
    if hyper_input.size(-1) != count * width or self.hc_norm.group_size != width:
        raise ValueError("Qwen4 HC expects a separate normalization for each hidden-size stream")
    is_split = mode=="ascendc_split" and self.block_inject_weight is not None
    if is_split:
        if not (skip_grad and merge_inject and mix=="triton_sigmoid"):
            raise ValueError("Split adjoints require both the skip and merged projection paths")
        norm,down_input,hyper_input=_AscendSplitNorm.apply(
            hyper_input,self.hc_norm.weight,width,self.hc_norm.eps,2)
    elif mode=="ascendc" and self.block_inject_weight is not None:
        norm,hyper_input=_AscendResidualNorm.apply(
            hyper_input,self.hc_norm.weight,width,self.hc_norm.eps,2)
    elif skip_grad and self.block_inject_weight is not None:
        if mode not in ("triton", "triton_fast"):
            raise ValueError("hc_skip_grad requires a Triton HC norm")
        norm, hyper_input = _TritonResidualNorm.apply(
            hyper_input, self.hc_norm.weight, width, self.hc_norm.eps, mode == "triton_fast")
    else:
        norm = (self.hc_norm(hyper_input) if mode == "eager"
                else grouped_rms(hyper_input, self.hc_norm.weight, width, self.hc_norm.eps,
                                 "triton_fast" if mode in ("ascendc","ascendc_split") else mode))
    if not is_split:
        down_input=norm
    if hasattr(self, "_hc_replay"):
        if mix != "triton_sigmoid" or not merge_inject:
            raise ValueError("HC retention requires the merged sigmoid mix")
        fn=_TritonSigmoidMix
        if asc_mix:
            from native import AscendMix
            fn=AscendMix
        return replay_projection(self,hyper_input,norm,down_input,mode,fn,mix_tile)
    low = nn.functional.silu(self.input_mix_weight_down(down_input) / count)
    logits = self.input_mix_weight_up(low)
    if mix == "triton_sigmoid":
        fn = _TritonSigmoidMix
        if asc_mix:
            from native import AscendMix
            fn = AscendMix
        if merge_inject and self.block_inject_weight is not None:
            projection = self.block_inject_weight
            if type(projection) is not nn.Linear or projection.bias is not None or "forward" in vars(projection):
                raise ValueError("hc_merge_inject requires an unmodified bias-free linear projection")
            mixed, raw = fn.apply(logits, norm, width, projection.weight, mix_tile)
            return mixed, hyper_input, 2 * torch.sigmoid(raw / count)
        mixed = fn.apply(logits, norm, width, None, mix_tile)
    else:
        if merge_inject:
            raise ValueError("hc_merge_inject requires hc_mix='triton_sigmoid'")
        gate = torch.sigmoid(logits)
        if mix == "triton":
            mixed = _TritonMix.apply(gate, norm, width)
        elif mix == "eager":
            mixed = (gate * norm).unflatten(-1, (count, width)).mean(dim=-2)
        else:
            raise ValueError(f"Unknown hc_mix mode {mix!r}")
    if self.block_inject_weight is None:
        return mixed
    injection = 2 * torch.sigmoid(self.block_inject_weight(norm) / count)
    return mixed, hyper_input, injection


def _install_injection(mode, asc_inject=False):
    from fsdp_turbo.models.qwen.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

    cls = Qwen4MoeTextDecoderLayer
    original = getattr(cls, "_rsi_inject_original", cls.forward)
    if mode in ("eager", "off", False, None):
        cls.forward = original
        return
    if mode != "triton":
        raise ValueError(f"Unknown hc_inject mode {mode!r}")

    def combine(skip, x, weight):
        if asc_inject:
            from native import AscendInject
            return AscendInject.apply(skip,x,weight,2)
        return inject(skip,x,weight)

    @wraps(original)
    def patched(self, hidden_states, position_embeddings, attention_mask=None,
                conv_mask=None, cache=None, ple_input_ids=None, **kwargs):
        if not self.training or cache is not None or kwargs.get("past_key_values") is not None:
            return original(self, hidden_states, position_embeddings, attention_mask=attention_mask,
                            conv_mask=conv_mask, cache=cache, ple_input_ids=ple_input_ids, **kwargs)
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs)
        x, skip, w = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            x = self.linear_attn(x, cache=cache, attention_mask=conv_mask, **kwargs)
        else:
            x, _ = self.self_attn(x, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
        x, skip, w = self.mlp_hyper_connection(combine(skip, x, w))
        return combine(skip, self.mlp(x), w)

    cls._rsi_inject_original = original
    cls.forward = patched


def install(options: dict):
    from fsdp_turbo.models.qwen.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual

    cls = Qwen4MoeTextGatedResidual
    original = getattr(cls, "_rsi_hc_original", cls.forward)
    mode, mix = options.get("hc_norm", "npu"), options.get("hc_mix", "eager")
    if mode in (False, None, "off"):
        mode = "eager"
    if mix in (False, None, "off"):
        mix = "eager"
    if mode is True:
        mode = "npu"
    if mode not in ("eager", "npu", "replay", "triton", "triton_fast","ascendc","ascendc_split") or mix not in ("eager", "triton", "triton_sigmoid"):
        raise ValueError(f"Invalid hc_norm/hc_mix options {mode!r}/{mix!r}")
    merge = options.get("hc_merge_inject", False)
    skip = options.get("hc_skip_grad", False)
    tile = options.get("hc_mix_tile", 2)
    if type(merge) is not bool or type(skip) is not bool:
        raise TypeError("hc_merge_inject and hc_skip_grad must be boolean")
    if (merge or "hc_mix_tile" in options) and mix != "triton_sigmoid":
        raise ValueError("hc_merge_inject and hc_mix_tile require hc_mix='triton_sigmoid'")
    if mode in ("ascendc","ascendc_split") and not skip:
        raise ValueError("AscendC RMSNorm expects the residual VJP")
    if skip and mode not in ("triton", "triton_fast","ascendc","ascendc_split"):
        raise ValueError("hc_skip_grad requires a Triton HC norm")
    if type(tile) is not int or tile not in (1, 2):
        raise ValueError("hc_mix_tile must be 1 or 2")
    asc=options.get("hc_ascendc","off")
    if asc not in ("off","inject","mix","both") or (asc!="off" and
            (options.get("hc_inject")!="triton" or mix!="triton_sigmoid")):
        raise ValueError("HC AscendC requires the fused HC mix and injection gradients")
    if "hc_inject" in options:
        _install_injection(options["hc_inject"],asc in ("inject","both"))
    if mode == "eager" and mix == "eager":
        cls.forward = original
        return

    @wraps(original)
    def patched(self, hyper_input):
        return forward(self, hyper_input, mode=mode, mix=mix, merge_inject=merge,
                       skip_grad=skip, mix_tile=tile,asc_mix=asc in ("mix","both"))

    cls._rsi_hc_original = original
    cls.forward = patched


"""Retain only 256 + 4 BF16 lanes on a decoder checkpoint boundary.

The eligible attention HC immediately consumes the exact decoder checkpoint
input, with no PLE or other transformation. The MLP HC has a recomputed
input, so it is deliberately outside this policy. No tensors are cached
across checkpoints or updates.
"""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


_ACTIVE = ContextVar("hc_low_projection", default=None)


@dataclass
class _Budget:
    limit: int = 192 * 1024**2
    used: int = 0
    peak: int = 0
    step: int = 0


@dataclass
class _Binding:
    index: int
    budget: _Budget
    forward: int = 0
    replay: int = 0
    down_vjp: int = 0
    mix_vjp: int = 0
    verified: int = 0


def _signature(x):
    # Storage identity and version of the live boundary, no copy of x.
    return x.data_ptr(), x._version, x.device, x.dtype, x.shape, x.stride()


def _key(owner, mode, mixer, tile):
    weights = (owner.hc_norm.weight, owner.input_mix_weight_down.weight,
               owner.input_mix_weight_up.weight, owner.block_inject_weight.weight)
    params = tuple((id(p), _signature(p)) for p in weights)
    return params, owner.hc_norm.eps, owner.hidden_size, mode, mixer, tile


class _Frame:
    """The two context managers and their compact original share this slot."""

    def __init__(self, binding, source):
        self.binding = binding
        self.source = source
        self.step = binding.budget.step
        self.saved = None
        self.bytes = 0
        self.used = False

    def record(self, key, pre, raw):
        if self.saved is not None or self.used:
            raise RuntimeError("Duplicate attention HC in a checkpoint")
        pre, raw = pre.detach(), raw.detach()
        charge = sum(t.untyped_storage().nbytes() for t in (pre, raw))
        b = self.binding
        if charge > (1 << 23) or b.budget.used + charge > b.budget.limit:
            raise RuntimeError("Unexpectedly large HC projection storage")
        self.saved = key, pre, raw, pre._version, raw._version
        self.bytes = charge
        b.budget.used += charge
        b.budget.peak = max(b.budget.peak, b.budget.used)
        b.forward += 1

    def restore(self, key):
        if self.saved is None or self.used or self.step != self.binding.budget.step:
            raise RuntimeError("Missing or stale HC checkpoint")
        original, pre, raw, vp, vr = self.saved
        if key != original or pre._version != vp or raw._version != vr:
            raise RuntimeError("HC configuration, parameters or projections changed")
        self.used = True
        self.binding.replay += 1
        return pre, raw

    def release(self):
        self.binding.budget.used -= self.bytes
        self.bytes = 0
        self.saved = None


@contextmanager
def _phase(peer, frame, replay):
    token = _ACTIVE.set((frame, replay))
    complete = False
    try:
        with peer:
            yield
        if frame.saved is None or (replay and not frame.used):
            raise RuntimeError("Missing HC invocation on a selected block")
        complete = True
    finally:
        _ACTIVE.reset(token)
        # This also covers non-reentrant checkpoint early stop.
        if replay or not complete:
            frame.release()


def hc_checkpoint_args(block, x, previous):
    binding = getattr(block.attn_hyper_connection, "_hc_replay", None)
    if binding is None:
        return previous
    if block.ple is not None:
        raise RuntimeError("Cannot retain HC projections after PLE")
    parent = previous.get("context_fn")
    source = _signature(x)

    def factory():
        a, b = parent() if parent is not None else (nullcontext(), nullcontext())
        frame = _Frame(binding, source)
        return _phase(a, frame, False), _phase(b, frame, True)

    return {**previous, "context_fn": factory}


def bind_hc_cache(model, options):
    if (options.get("hc_replay") is not True or options.get("hc_merge_inject") is not True
            or options.get("hc_mix") != "triton_sigmoid" or options.get("hc_pair_pad") is not None
            or hasattr(model, "_hc_bindings")):
        raise ValueError("hc_replay needs independent triton_sigmoid projections with merged dX")
    owners = [(i, layer.attn_hyper_connection) for i, layer in enumerate(model.model.language_model.layers)
              if layer.ple is None]
    if (not owners or len({id(o) for _, o in owners}) != len(owners)
            or any(hasattr(o, "_hc_replay") for _, o in owners)):
        raise ValueError("Expected unique, unbound attention HCs before any block operation")
    budget = _Budget()
    bindings = []
    for i, owner in owners:
        owner._hc_replay = _Binding(i, budget)
        bindings.append(owner._hc_replay)
    model._hc_bindings = tuple(bindings)
    return len(bindings)


def verify_hc_cache(model):
    bindings = model._hc_bindings
    budget = bindings[0].budget
    count = bindings[0].forward - bindings[0].verified
    for b in bindings:
        if (budget.used or budget is not b.budget or count <= 0 or b.forward - b.verified != count
                or not b.forward == b.replay == b.down_vjp == b.mix_vjp):
            raise RuntimeError(f"Incomplete HC forward, replay, backward or release at layer {b.index}")
    for b in bindings:
        b.verified = b.forward
    budget.step += 1
    return dict(steps=budget.step, layers=[b.index for b in bindings],
                peak_bytes=budget.peak, live_bytes=budget.used, limit_bytes=budget.limit,
                **{s: sum(getattr(b, s) for b in bindings) for s in ("forward", "replay", "down_vjp", "mix_vjp")})


class _Down(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, saved, binding):
        ctx.save_for_backward(x, w)
        ctx.binding = binding
        return F.linear(x, w) / 4 if saved is None else saved

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        d = (grad / 4).reshape(-1, w.size(0))
        dx = (d @ w).view_as(x)
        dw = d.t() @ x.view(-1, x.size(-1))
        ctx.binding.down_vjp += 1
        return dx, dw, None, None


class _MixState:
    """Attach the live injection weight even on the projection-free replay."""
    def save_for_backward(self, logits, x, weight):
        self.logits, self.x = logits, x


class _Mix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, x, width, w, tile, mixer, saved, binding):
        state = _MixState()
        if saved is None:
            y, raw = mixer.forward(state, logits, x, width, w, tile)
        else:
            y, raw = mixer.forward(state, logits, x, width, None, tile), saved
        ctx.save_for_backward(state.logits, state.x, w)
        ctx.meta = state.meta
        ctx.binding = binding
        return y, raw

    @staticmethod
    def backward(ctx, dy, dp):
        grad = _TritonSigmoidMix.backward(ctx, dy, dp)
        ctx.binding.mix_vjp += 1
        return *grad, None, None, None


def replay_projection(owner, residual, x, down_x, mode, mixer, tile):
    active = _ACTIVE.get()
    if active is None or not torch.is_grad_enabled() or not owner.training:
        raise RuntimeError("hc_replay requires a non-reentrant training checkpoint")
    frame, replay = active
    b = owner._hc_replay
    if (frame.binding is not b or _signature(residual) != frame.source or x.shape != residual.shape
            or owner.hc_count != 4 or x.dtype != torch.bfloat16 or not x.is_contiguous()):
        raise RuntimeError("HC replay must consume the unchanged decoder checkpoint input")
    down, inject = owner.input_mix_weight_down, owner.block_inject_weight
    if any(type(p) is not nn.Linear or p.bias is not None or "forward" in vars(p)
           or p._forward_hooks or p._forward_pre_hooks or p._backward_hooks
           or p._backward_pre_hooks for p in (down, inject)):
        raise ValueError("HC replay requires ordinary bias-free down and injection projections")
    key = _key(owner, mode, mixer, tile)
    pre, raw = frame.restore(key) if replay else (None, None)
    pre = _Down.apply(down_x, down.weight, pre, b)
    logits = owner.input_mix_weight_up(F.silu(pre))
    mixed, raw = _Mix.apply(logits, x, owner.hidden_size, inject.weight, tile, mixer, raw, b)
    if not replay:
        frame.record(key, pre, raw)
    return mixed, residual, 2 * torch.sigmoid(raw / 4)
