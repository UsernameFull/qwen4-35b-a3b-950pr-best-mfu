"""Optional, independent postprocessing for the AscendC GDN convolution.

Call install(gdn, options) immediately after gdn.install(options). With
gdn_conv="ascendc" and gdn_conv_split="triton" the convolution remains the
same. The next operation applies SiLU and writes three contiguous BSND
tensors. Its backward directly returns a contiguous BNSD dConv.

gdn_conv4="off" keeps this original path unchanged. "staged" retains its
SiLU VJP and replaces only the convolution VJP. "bwd" retains the original
forward and fuses the SiLU/split and convolution VJPs. "full" additionally
replaces the convolution forward and writes BSND Q/K/V directly. All modes
keep the same four-tap weight and independent zero history per batch row.
"""

from functools import lru_cache, wraps

import torch

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as error:
    if error.name != "triton":
        raise
    triton = None


if triton is not None:
    try:
        from triton.language.extra.cann.extension import extract_slice
    except ImportError:
        extract_slice = getattr(tl, "extract_slice", None)

    @triton.jit
    def _forward(X, Q, K, V, batch, length, HK: tl.constexpr, HV: tl.constexpr,
                 D: tl.constexpr, R: tl.constexpr):
        blocks = (length + R - 1) // R
        c = tl.arange(0, D)
        for tile in range(tl.program_id(0), batch * (2 * HK + HV) * blocks, tl.num_programs(0)):
            bh = tile // blocks
            b = bh // (2 * HK + HV)
            h = bh % (2 * HK + HV)
            s = (tile % blocks) * R + tl.arange(0, R)
            active = s[:, None] < length
            src = (bh * length + s)[:, None] * D + c[None, :]
            x = tl.load(X + src, active, other=0.0).to(tl.float32)
            y = tl.cast(x * tl.sigmoid(x), tl.bfloat16, fp_downcast_rounding="rtne")
            bs = b * length + s
            # Each tile owns exactly one head. The branch is uniform across
            # its entire vector, and no strided output view survives.
            if h < HK:
                dest = (bs * HK + h)[:, None] * D + c[None, :]
                tl.store(Q + dest, y, active)
            elif h < 2 * HK:
                dest = (bs * HK + h - HK)[:, None] * D + c[None, :]
                tl.store(K + dest, y, active)
            else:
                dest = (bs * HV + h - 2 * HK)[:, None] * D + c[None, :]
                tl.store(V + dest, y, active)

    @triton.jit
    def _backward(X, DQ, DK, DV, DX, batch, length, HK: tl.constexpr, HV: tl.constexpr,
                  D: tl.constexpr, R: tl.constexpr):
        blocks = (length + R - 1) // R
        c = tl.arange(0, D)
        for tile in range(tl.program_id(0), batch * (2 * HK + HV) * blocks, tl.num_programs(0)):
            bh = tile // blocks
            b = bh // (2 * HK + HV)
            h = bh % (2 * HK + HV)
            s = (tile % blocks) * R + tl.arange(0, R)
            active = s[:, None] < length
            bs = b * length + s
            if h < HK:
                src = (bs * HK + h)[:, None] * D + c[None, :]
                grad = tl.load(DQ + src, active, other=0.0).to(tl.float32)
            elif h < 2 * HK:
                src = (bs * HK + h - HK)[:, None] * D + c[None, :]
                grad = tl.load(DK + src, active, other=0.0).to(tl.float32)
            else:
                src = (bs * HV + h - 2 * HK)[:, None] * D + c[None, :]
                grad = tl.load(DV + src, active, other=0.0).to(tl.float32)
            dest = (bh * length + s)[:, None] * D + c[None, :]
            x = tl.load(X + dest, active, other=0.0).to(tl.float32)
            sig = tl.sigmoid(x)
            dx = grad * sig * (1.0 + x * (1.0 - sig))
            tl.store(DX + dest, tl.cast(dx, tl.bfloat16, fp_downcast_rounding="rtne"), active)

    @triton.jit
    def _conv4_forward(X, W, Y, Q, K, V, length, HK: tl.constexpr, HV: tl.constexpr,
                       D: tl.constexpr, R: tl.constexpr, PARTS: tl.constexpr):
        # Work is distributed over (sequence, time segment, head). All taps
        # and the complete 128-channel head are local to one vector program.
        group = tl.program_id(0)
        heads = 2 * HK + HV
        h = group % heads
        block = group // heads
        b = block // PARTS
        part = block % PARTS
        c = tl.arange(0, D)
        width = heads * D
        wc = h * D + c
        w0 = tl.load(W + wc).to(tl.float32)
        w1 = tl.load(W + width + wc).to(tl.float32)
        w2 = tl.load(W + 2 * width + wc).to(tl.float32)
        w3 = tl.load(W + 3 * width + wc).to(tl.float32)
        tiles = (length + R - 1) // R
        start = (tiles * part // PARTS) * R
        stop = (tiles * (part + 1) // PARTS) * R
        for base in range(start, stop, R):
            span = tl.arange(0, 2 * R)
            s = base + span - 3
            valid = (s >= 0) & (s < length) & (span < R + 3)
            src = (b * length + s)[:, None] * width + wc[None, :]
            slab = tl.load(X + src, valid[:, None], other=0.0)
            # W[0] is the oldest tap. Multiply and accumulate in FP32,
            # then round the preactivation to BF16 before applying SiLU.
            value = extract_slice(slab, [0, 0], [R, D], [1, 1]).to(tl.float32) * w0[None, :]
            value += extract_slice(slab, [1, 0], [R, D], [1, 1]).to(tl.float32) * w1[None, :]
            value += extract_slice(slab, [2, 0], [R, D], [1, 1]).to(tl.float32) * w2[None, :]
            value += extract_slice(slab, [3, 0], [R, D], [1, 1]).to(tl.float32) * w3[None, :]
            y = tl.cast(value, tl.bfloat16, fp_downcast_rounding="rtne")
            t = base + tl.arange(0, R)
            active = t[:, None] < length
            yoff = ((b * heads + h) * length + t)[:, None] * D + c[None, :]
            tl.store(Y + yoff, y, active)
            p = y.to(tl.float32)
            activated = tl.cast(p * tl.sigmoid(p), tl.bfloat16, fp_downcast_rounding="rtne")
            row = b * length + t
            if h < HK:
                off = (row * HK + h)[:, None] * D + c[None, :]
                tl.store(Q + off, activated, active)
            elif h < 2 * HK:
                off = (row * HK + h - HK)[:, None] * D + c[None, :]
                tl.store(K + off, activated, active)
            else:
                off = (row * HV + h - 2 * HK)[:, None] * D + c[None, :]
                tl.store(V + off, activated, active)

    @triton.jit
    def _conv4_backward(X, W, Y, DQ, DK, DV, DX, PARTIAL, length, HK: tl.constexpr,
                        HV: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
                        PARTS: tl.constexpr, FUSED: tl.constexpr):
        group = tl.program_id(0)
        heads = 2 * HK + HV
        h = group % heads
        block = group // heads
        b = block // PARTS
        part = block % PARTS
        c = tl.arange(0, D)
        width = heads * D
        wc = h * D + c
        w0 = tl.load(W + wc).to(tl.float32)
        w1 = tl.load(W + width + wc).to(tl.float32)
        w2 = tl.load(W + 2 * width + wc).to(tl.float32)
        w3 = tl.load(W + 3 * width + wc).to(tl.float32)
        dw0 = tl.zeros((D,), dtype=tl.float32)
        dw1 = tl.zeros((D,), dtype=tl.float32)
        dw2 = tl.zeros((D,), dtype=tl.float32)
        dw3 = tl.zeros((D,), dtype=tl.float32)
        tiles = (length + R - 1) // R
        start = (tiles * part // PARTS) * R
        stop = (tiles * (part + 1) // PARTS) * R
        for base in range(start, stop, R):
            t = base + tl.arange(0, R)
            valid = t[:, None] < length
            pos = ((b * heads + h) * length + t)[:, None] * D + c[None, :]
            if FUSED:
                # A halo of three future outputs in the *same sequence*.
                # The extra rows within this power-of-two vector are masked.
                span = tl.arange(0, 2 * R)
                s = base + span
                mask = ((s < length) & (span < R + 3))[:, None]
                row = b * length + s
                if h < HK:
                    off = (row * HK + h)[:, None] * D + c[None, :]
                    grad = tl.load(DQ + off, mask, other=0.0).to(tl.float32)
                elif h < 2 * HK:
                    off = (row * HK + h - HK)[:, None] * D + c[None, :]
                    grad = tl.load(DK + off, mask, other=0.0).to(tl.float32)
                else:
                    off = (row * HV + h - 2 * HK)[:, None] * D + c[None, :]
                    grad = tl.load(DV + off, mask, other=0.0).to(tl.float32)
                src = ((b * heads + h) * length + s)[:, None] * D + c[None, :]
                y = tl.load(Y + src, mask, other=0.0).to(tl.float32)
                sig = tl.sigmoid(y)
                dy = grad * sig * (1.0 + y * (1.0 - sig))
                slab = tl.cast(dy, tl.bfloat16, fp_downcast_rounding="rtne")
                g3 = extract_slice(slab, [0, 0], [R, D], [1, 1]).to(tl.float32)
                g2 = extract_slice(slab, [1, 0], [R, D], [1, 1]).to(tl.float32)
                g1 = extract_slice(slab, [2, 0], [R, D], [1, 1]).to(tl.float32)
                g0 = extract_slice(slab, [3, 0], [R, D], [1, 1]).to(tl.float32)
            else:
                # Independent staged experiment. Y already contains the
                # contiguous BNSD dConv from the original SiLU VJP.
                g3 = tl.load(Y + pos, valid, other=0.0).to(tl.float32)
                g2 = tl.load(Y + pos + D, (t + 1 < length)[:, None], other=0.0).to(tl.float32)
                g1 = tl.load(Y + pos + 2 * D, (t + 2 < length)[:, None], other=0.0).to(tl.float32)
                g0 = tl.load(Y + pos + 3 * D, (t + 3 < length)[:, None], other=0.0).to(tl.float32)
            dst = (b * length + t)[:, None] * width + wc[None, :]
            x = tl.load(X + dst, valid, other=0.0).to(tl.float32)
            # Index by input time. Its contribution to W[k] is exactly
            # X[t] * dConv[t + 3 - k]. No atomics or cross-batch history.
            # Visit the weight taps in storage order, as in the independent
            # grouped convolution adjoint. Each product is exact in FP32.
            dx = g0 * w0[None, :]
            dw0 += tl.sum(g0 * x, axis=0)
            dx += g1 * w1[None, :]
            dw1 += tl.sum(g1 * x, axis=0)
            dx += g2 * w2[None, :]
            dw2 += tl.sum(g2 * x, axis=0)
            dx += g3 * w3[None, :]
            dw3 += tl.sum(g3 * x, axis=0)
            tl.store(DX + dst, tl.cast(dx, tl.bfloat16, fp_downcast_rounding="rtne"), valid)
        out = block * 4 * width + wc
        tl.store(PARTIAL + out, dw0)
        tl.store(PARTIAL + out + width, dw1)
        tl.store(PARTIAL + out + 2 * width, dw2)
        tl.store(PARTIAL + out + 3 * width, dw3)


@lru_cache(maxsize=8)
def _cores(device):
    if triton is None or device.type not in ("npu", "privateuseone"):
        raise RuntimeError("GDN convolution split requires triton-ascend and NPU tensors")
    prop = triton.runtime.driver.active.utils.get_device_properties(device.index)
    return int(prop["num_vectorcore"])


class _SiluSplit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, hk, hv, tile):
        b, heads, length, width = x.shape
        programs = min(_cores(x.device), b * heads * ((length + tile - 1) // tile))
        q = x.new_empty((b, length, hk, width))
        k = torch.empty_like(q)
        v = x.new_empty((b, length, hv, width))
        _forward[(programs,)](x, q, k, v, b, length, hk, hv, width, tile, multibuffer=False)
        ctx.save_for_backward(x)
        ctx.meta = programs, b, length, hk, hv, width, tile
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        x, = ctx.saved_tensors
        programs, b, length, hk, hv, width, tile = ctx.meta
        dx = torch.empty_like(x)
        _backward[(programs,)](x, dq.contiguous(), dk.contiguous(), dv.contiguous(), dx,
                               b, length, hk, hv, width, tile, multibuffer=False)
        return dx, None, None, None


def silu_split(x, key_heads, value_heads, tile=16):
    """Transform [B, 2*HK+HV, S, 128] to contiguous Q/K/V in BSND."""
    if (type(key_heads) is not int or type(value_heads) is not int or min(key_heads, value_heads) < 1
            or x.ndim != 4 or x.size(1) != 2 * key_heads + value_heads or x.size(-1) != 128
            or not x.numel() or x.numel() >= 2**31):
        raise ValueError("Expected a nonempty GDN BNSD tensor and matching head counts")
    if x.dtype != torch.bfloat16:
        raise TypeError("SiLU split expects a BF16 convolution output")
    if type(tile) is not int or tile not in (8, 16, 32):
        raise ValueError("gdn_conv_split_tile must be 8, 16 or 32")
    return _SiluSplit.apply(x.contiguous(), key_heads, value_heads, tile)


class _Conv4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, hk, hv, mode, tile, parts, split_tile, original):
        b, length, width = x.shape
        heads = 2 * hk + hv
        cores = _cores(x.device)
        parts = min(parts, (length + tile - 1) // tile)
        jobs = b * heads * parts
        if mode in ("bwd", "full") and extract_slice is None:
            raise RuntimeError("gdn_conv4=bwd/full requires the CANN Triton extract_slice operation")
        if mode == "full":
            q = x.new_empty((b, length, hk, 128))
            k = torch.empty_like(q)
            v = x.new_empty((b, length, hv, 128))
            y = x.new_empty((b, heads, length, 128))
            _conv4_forward[(jobs,)](x, weight, y, q, k, v, length, hk, hv, 128, tile, parts, multibuffer=False)
        else:
            # The surrounding autograd.Function owns the VJP. Run the actual
            # AscendC kernel without retaining its custom backward graph.
            y = original(x.detach(), weight.detach(), heads)
            if y.shape != (b, heads, length, 128) or y.dtype != x.dtype:
                raise RuntimeError("Expected a BF16 BNSD preactivation from AscendC")
            y = y.contiguous()
            q, k, v = silu_split(y, hk, hv, split_tile)
        ctx.save_for_backward(x, weight, y)
        ctx.meta = b, length, width, hk, hv, mode, tile, parts, split_tile, jobs, cores
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        x, weight, y = ctx.saved_tensors
        b, length, width, hk, hv, mode, tile, parts, split_tile, jobs, cores = ctx.meta
        dx = torch.empty_like(x)
        partial = torch.empty((b * parts, 4, width), device=x.device, dtype=torch.float32)
        dq, dk, dv = dq.contiguous(), dk.contiguous(), dv.contiguous()
        fused = mode != "staged"
        if not fused:
            dy = torch.empty_like(y)
            programs = min(cores, b * (2 * hk + hv) * ((length + split_tile - 1) // split_tile))
            _backward[(programs,)](y, dq, dk, dv, dy, b, length, hk, hv, 128, split_tile, multibuffer=False)
            y = dy
        _conv4_backward[(jobs,)](x, weight, y, dq, dk, dv, dx, partial, length, hk, hv, 128,
                                  tile, parts, fused, multibuffer=False)
        dw = partial.sum(0).to(weight.dtype)
        return dx, dw, None, None, None, None, None, None, None


def conv4(x, weight, hk, hv, *, mode, tile=16, parts=4, split_tile=16, original=None):
    """Use BSH input, [4, hidden] BF16 weights and a fixed zero-history boundary."""
    if mode not in ("staged", "bwd", "full") or (mode != "full" and not callable(original)):
        raise ValueError("Expected an explicit conv4 mode with its required forward implementation")
    if (type(hk) is not int or type(hv) is not int or min(hk, hv) <= 0
            or x.ndim != 3 or x.size(-1) != (2 * hk + hv) * 128
            or weight.shape != (4, x.size(-1)) or not x.numel() or x.numel() >= 2**31 - 64 * x.size(-1)):
        raise ValueError("Expected nonempty BSH activations and four matching 128-wide head taps")
    if x.dtype != torch.bfloat16 or weight.dtype != x.dtype or weight.device != x.device:
        raise TypeError("Both GDN convolution inputs must be BF16 tensors on one device")
    if (type(tile) is not int or tile not in (8, 16, 32) or type(parts) is not int or
            parts not in (1, 2, 4, 8, 16) or type(split_tile) is not int or split_tile not in (8, 16, 32)):
        raise ValueError("Invalid GDN convolution tile or time partition count")
    return _Conv4.apply(x.contiguous(), weight.contiguous(), hk, hv, mode, tile, parts, split_tile, original)


def install(gdn, options):
    """Enable only for the existing FLA AscendC convolution in framework/gdn.py."""
    mode = options.get("gdn_conv_split", "eager")
    conv4_mode = options.get("gdn_conv4", "off")
    aiv = options.get("gdn_ascendc", "off")
    aiv_rows = options.get("gdn_aiv_rows", 128)
    if (aiv not in ("off","grad","full","fused") or type(aiv_rows) is not int or
            aiv_rows not in (64,128) or (aiv=="off" and "gdn_aiv_rows" in options)):
        raise ValueError("Unsupported GDN AscendC variant")
    if aiv!="off" and (mode!="triton" or conv4_mode!="off" or options.get("gdn_conv_split_tile",16)!=16):
        raise ValueError("Use one GDN training convolution with the 16-row reference split")
    if conv4_mode not in ("off", "staged", "bwd", "full"):
        raise ValueError("gdn_conv4 must be off, staged, bwd or full")
    if conv4_mode != "off" and mode != "triton":
        raise ValueError("gdn_conv4 requires gdn_conv_split='triton'")
    if conv4_mode == "off" and ("gdn_conv4_tile" in options or "gdn_conv4_parts" in options):
        raise ValueError("gdn_conv4_tile and gdn_conv4_parts require an enabled gdn_conv4 mode")
    conv4_tile = options.get("gdn_conv4_tile", 16)
    conv4_parts = options.get("gdn_conv4_parts", 4)
    if (type(conv4_tile) is not int or conv4_tile not in (8, 16, 32)
            or type(conv4_parts) is not int or conv4_parts not in (1, 2, 4, 8, 16)):
        raise ValueError("gdn_conv4_tile must be 8/16/32 and gdn_conv4_parts must be 1/2/4/8/16")
    if mode == "eager":
        if "gdn_conv_split_tile" in options:
            raise ValueError("gdn_conv_split_tile requires gdn_conv_split='triton'")
        return False
    if mode != "triton" or options.get("gdn_conv") != "ascendc":
        raise ValueError("Expected gdn_conv_split='triton' with gdn_conv='ascendc'")
    tile = options.get("gdn_conv_split_tile", 16)
    if type(tile) is not int or tile not in (8, 16, 32):
        raise ValueError("gdn_conv_split_tile must be 8, 16 or 32")
    if hasattr(gdn._qkv, "_gdn_conv_split"):
        raise RuntimeError("Cannot change GDN postprocessing during checkpoint replay")

    @wraps(gdn._qkv)
    def qkv(layer, x, conv):
        if (conv != "ascendc" or layer.activation not in ("silu", "swish") or layer.conv1d.bias is not None
                or layer.head_k_dim != 128 or layer.head_v_dim != 128 or layer.conv_kernel_size != 4):
            raise ValueError("Expected the bias-free 4-tap AscendC GDN convolution with SiLU")
        hk, hv = layer.num_k_heads, layer.num_v_heads
        weight = layer.conv1d.weight.squeeze(1).t().to(x.dtype).contiguous()
        if aiv!="off":
            if (hk,hv)!=(16,32) or x.ndim!=3 or x.size(1)%aiv_rows or x.size(2)!=8192:
                raise ValueError("GDN AIV requires complete time tiles and 16/32 aligned heads")
            import native as kernels
            cls={"grad":kernels.AscendConv4,"full":kernels.AscendFullConv,
                 "fused":kernels.AscendFusedConv}[aiv]
            return cls.apply(x,weight,aiv_rows)
        if conv4_mode != "off":
            return conv4(x, weight, hk, hv, mode=conv4_mode, tile=conv4_tile, parts=conv4_parts,
                         split_tile=tile, original=gdn._AscendConv.apply)
        x = gdn._AscendConv.apply(x.contiguous(), weight, 2 * hk + hv)
        return silu_split(x, hk, hv, tile)

    qkv._gdn_conv_split = tile
    gdn._qkv = qkv
    return True
