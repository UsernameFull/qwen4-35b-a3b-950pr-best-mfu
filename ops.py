"""GDN output norm for Qwen4 with a BF16 parameter and an FP32 sigmoid.

Call install(model, options) after loading weights and preparing the text stack.
gdn_norm="triton" accumulates per-core partials for dWeight. "triton_exact"
keeps the reference BF16 product tensor and uses PyTorch's native reduction.
Both preserve all explicit BF16 rounding points. The reference is the default.
"""

from functools import lru_cache
from math import isfinite
from types import MethodType

import torch

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as error:
    if error.name != "triton":
        raise
    triton = None


if triton is not None:

    @triton.jit
    def _forward(X, G, W, OUT, RSTD, rows, eps, D: tl.constexpr, R: tl.constexpr):
        c = tl.arange(0, D)
        weight = tl.load(W + c).to(tl.float32)
        for base in range(tl.program_id(0) * R, rows, tl.num_programs(0) * R):
            r = base + tl.arange(0, R)
            valid = r < rows
            offsets = r[:, None] * D + c[None, :]
            x = tl.load(X + offsets, valid[:, None], other=0.0).to(tl.float32)
            gate = tl.load(G + offsets, valid[:, None], other=0.0).to(tl.float32)
            rs = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
            # The reference casts normalized activations before the learned
            # multiplication. Autocast also leaves its two BF16 operands BF16.
            norm = tl.cast(x * rs[:, None], tl.bfloat16, fp_downcast_rounding="rtne")
            scaled = tl.cast(norm.to(tl.float32) * weight[None, :], tl.bfloat16,
                             fp_downcast_rounding="rtne")
            y = scaled.to(tl.float32) * tl.sigmoid(gate)
            tl.store(OUT + offsets, tl.cast(y, tl.bfloat16, fp_downcast_rounding="rtne"), valid[:, None])
            tl.store(RSTD + r, rs, valid)

    @triton.jit
    def _backward(X, G, W, RSTD, DY, DX, DG, DW, rows, D: tl.constexpr, R: tl.constexpr,
                  FULL_DW: tl.constexpr):
        pid = tl.program_id(0)
        c = tl.arange(0, D)
        weight = tl.load(W + c).to(tl.float32)
        partial = tl.zeros((D,), dtype=tl.float32)
        for base in range(pid * R, rows, tl.num_programs(0) * R):
            r = base + tl.arange(0, R)
            valid = r < rows
            offsets = r[:, None] * D + c[None, :]
            x = tl.load(X + offsets, valid[:, None], other=0.0).to(tl.float32)
            dy = tl.load(DY + offsets, valid[:, None], other=0.0).to(tl.float32)
            gate = tl.load(G + offsets, valid[:, None], other=0.0).to(tl.float32)
            rs = tl.load(RSTD + r, valid, other=0.0)
            norm = tl.cast(x * rs[:, None], tl.bfloat16, fp_downcast_rounding="rtne")
            scaled = tl.cast(norm.to(tl.float32) * weight[None, :], tl.bfloat16,
                             fp_downcast_rounding="rtne")
            sig = tl.sigmoid(gate)
            dsig = dy * scaled.to(tl.float32)
            dg = dsig * (1.0 - sig) * sig
            tl.store(DG + offsets, tl.cast(dg, tl.bfloat16, fp_downcast_rounding="rtne"), valid[:, None])
            # The gate multiplication promotes to FP32. Its gradient entering
            # the BF16 scale multiplication is first rounded back to BF16.
            dscaled = tl.cast(dy * sig, tl.bfloat16, fp_downcast_rounding="rtne")
            dw = tl.cast(dscaled.to(tl.float32) * norm.to(tl.float32), tl.bfloat16,
                         fp_downcast_rounding="rtne")
            if FULL_DW:
                tl.store(DW + offsets, dw, valid[:, None])
            else:
                partial += tl.sum(dw.to(tl.float32), axis=0)
            dnorm = tl.cast(dscaled.to(tl.float32) * weight[None, :], tl.bfloat16,
                            fp_downcast_rounding="rtne").to(tl.float32)
            # Reverse rsqrt(mean(x^2) + eps) using the saved FP32 statistic.
            dr = tl.sum(dnorm * x, axis=1)
            dvar = (-0.5 * dr) * (rs * rs * rs)
            dx = dnorm * rs[:, None] + (dvar / D)[:, None] * (2.0 * x)
            tl.store(DX + offsets, tl.cast(dx, tl.bfloat16, fp_downcast_rounding="rtne"), valid[:, None])
        if not FULL_DW:
            tl.store(DW + pid * D + c, partial)


@lru_cache(maxsize=8)
def _cores(device):
    if triton is None or device.type not in ("npu", "privateuseone"):
        raise RuntimeError("GDN Triton norm requires triton-ascend and NPU tensors")
    prop = triton.runtime.driver.active.utils.get_device_properties(device.index)
    return int(prop["num_vectorcore"])


class _GatedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps, tile, full_dw):
        rows, width = x.shape
        programs = min(_cores(x.device), (rows + tile - 1) // tile)
        out = torch.empty_like(x)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        _forward[(programs,)](x, gate, weight, out, rstd, rows, eps, width, tile, multibuffer=False)
        # Checkpoint replay rehydrates all three inputs and the statistic.
        # No object stored on the module retains a previous batch's tensors.
        ctx.save_for_backward(x, gate, weight, rstd)
        ctx.meta = programs, tile, full_dw
        return out

    @staticmethod
    def backward(ctx, dy):
        x, gate, weight, rstd = ctx.saved_tensors
        programs, tile, full_dw = ctx.meta
        rows, width = x.shape
        dx, dg = torch.empty_like(x), torch.empty_like(gate)
        dw = torch.empty_like(x) if full_dw else x.new_empty((programs, width), dtype=torch.float32)
        _backward[(programs,)](x, gate, weight, rstd, dy.contiguous(), dx, dg, dw,
                              rows, width, tile, full_dw, multibuffer=False)
        return dx, dg, dw.sum(0).to(weight.dtype), None, None, None


def gated_norm(x, gate, weight, eps, *, tile=16, full_dw=False):
    """Apply to flattened [tokens * value_heads, 128] BF16 tensors."""
    if x.ndim != 2 or x.size(1) != 128 or x.size(0) == 0 or gate.shape != x.shape or weight.shape != (128,):
        raise ValueError("GDN requires matching nonempty [rows, 128] activations and a [128] weight")
    if x.dtype != torch.bfloat16 or weight.dtype != x.dtype or gate.dtype != x.dtype:
        raise TypeError("GDN activation, gate and parameter must be BF16")
    if x.device != weight.device or x.device != gate.device:
        raise ValueError("GDN activation, gate and weight must be on one device")
    if type(tile) is not int or tile not in (8, 16, 32) or type(full_dw) is not bool:
        raise ValueError("GDN norm expects tile=8, 16 or 32 and a boolean full_dw")
    if not isinstance(eps, (int, float)) or not isfinite(eps) or eps <= 0:
        raise ValueError("GDN norm requires a positive finite epsilon")
    return _GatedNorm.apply(x.contiguous(), gate.contiguous(), weight.contiguous(), float(eps), tile, full_dw)


def _module_forward(self, hidden_states, gate):
    tile, full_dw = self._gdn_norm_settings
    return gated_norm(hidden_states, gate, self.weight, self.variance_epsilon, tile=tile, full_dw=full_dw)


def install(model, options):
    """Bind only the sigmoid norm of each GDN. Parameter identities stay fixed."""
    mode = options.get("gdn_norm", "eager")
    if mode == "eager":
        if "gdn_norm_tile" in options:
            raise ValueError("gdn_norm_tile requires gdn_norm='triton' or 'triton_exact'")
        return 0
    if mode not in ("triton", "triton_exact"):
        raise ValueError("gdn_norm must be eager, triton or triton_exact")
    tile = options.get("gdn_norm_tile", 16)
    if type(tile) is not int or tile not in (8, 16, 32):
        raise ValueError("gdn_norm_tile must be 8, 16 or 32")
    modules = []
    for block in model.model.language_model.layers:
        linear = getattr(block, "linear_attn", None)
        if linear is None:
            continue
        norm = linear.norm
        if (linear.head_v_dim != 128 or norm.activation != "sigmoid"
                or norm.weight.shape != (128,) or norm.weight.dtype != torch.bfloat16):
            raise ValueError("Only the 128-wide BF16 Qwen4 sigmoid GDN norm is supported")
        if "forward" in vars(norm) or hasattr(norm, "_gdn_norm_settings"):
            raise RuntimeError("GDN norm already has a custom forward")
        modules.append(norm)
    if not modules or len({id(m) for m in modules}) != len(modules):
        raise RuntimeError("Expected distinct linear-attention GDN norms")
    for norm in modules:
        norm._gdn_norm_settings = (tile, mode == "triton_exact")
        norm.forward = MethodType(_module_forward, norm)
    return len(modules)
