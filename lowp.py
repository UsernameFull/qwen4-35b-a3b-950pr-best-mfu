"""Per-projection MXFP8 training on Ascend 950PR.

    names = apply(model, {"lowp": "dx", "lowp_targets": ["linear_attn.in_proj_qkv"],
                          "lowp_layers": [0]})
    # ... perform the normal forward, backward and optimizer update ...
    counts = audit(model)

Run apply once after building the model and before FSDP wrapping. Layer numbers
are zero-based. No module or parameter is replaced. Quantization lives inside
one autograd call and uses the current BF16 tensors after all-gather. The
optimizer, master parameters and gradient reduction retain their normal dtypes.

The default is off. Select any comma-separated subset of fwd,dx,dw. This
module requires the torch_npu MXFP8 kernels, with no emulated runtime path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from types import MethodType

import torch
import torch.nn.functional as F


_ALL = frozenset(("fwd", "dx", "dw"))
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_WRAPPERS = {"_checkpoint_wrapped_module", "_fsdp_wrapped_module", "_orig_mod"}


@dataclass(frozen=True)
class Recipe:
    stages: frozenset[str]
    scale_alg: int = 1
    dual: bool = False
    layout: str = "native"

    @classmethod
    def parse(cls, options):
        phases = options.get("lowp", "off")
        if phases == "off":
            return cls(frozenset())
        if not isinstance(phases, str):
            raise TypeError("lowp must be 'off' or a comma-separated subset of fwd,dx,dw")
        stages = frozenset(s.strip() for s in phases.split(","))
        if not stages or not stages.issubset(_ALL):
            raise ValueError(f"Invalid MXFP8 phases: {phases!r}")
        alg = options.get("lowp_scale_alg", 1)
        dual = options.get("lowp_dual", False)
        layout = options.get("lowp_layout", "native")
        if type(alg) is not int or alg not in (0, 1):
            raise ValueError("lowp_scale_alg must be 0 or 1")
        if layout not in ("native", "row"):
            raise ValueError("lowp_layout must be 'native' or 'row'")
        if type(dual) is not bool:
            raise TypeError("lowp_dual must be a bool")
        if dual and (layout != "native" or len(stages) < 2):
            raise ValueError("Dual-axis MX quantization requires native layout and at least two phases")
        return cls(stages, alg, dual, layout)


@dataclass
class _Binding:
    recipe: Recipe
    name: str
    counts: dict[str, int] = field(default_factory=lambda: {"fwd": 0, "dx": 0, "dw": 0})


def _backend(x):
    if x.device.type != "npu":
        raise RuntimeError("MXFP8 requires a real Ascend NPU")
    import torch_npu
    return torch_npu


def _transpose(pair):
    # The last dimension packs two E8M0 exponents. Swap only matrix axes.
    data, scales = pair
    return data.t(), scales.transpose(0, 1)


def _quant(op, tensor, axis, recipe):
    if recipe.layout == "row" and axis == -2:
        # Alternative for kernels that only accept row quantization. Pay the
        # cost of the transpose explicitly, never reuse scales from another axis.
        return _transpose(_quant(op, tensor.t(), -1, recipe))
    return op.npu_dynamic_mx_quant(
        tensor.contiguous(), axis=axis, dst_type=torch.float8_e4m3fn,
        block_size=32, round_mode="rint", scale_alg=recipe.scale_alg,
    )


def _dual(op, tensor, recipe):
    """The two directions of a tensor use different block scales."""
    row, row_s, col, col_s = op.npu_dynamic_mx_quant_with_dual_axis(
        tensor.contiguous(), dst_type=torch.float8_e4m3fn, scale_alg=recipe.scale_alg,
        round_mode="rint",
    )
    return (row, row_s), (col, col_s)


def _gemm(op, lhs, rhs, binding, stage):
    a, a_s = lhs
    b, b_s = rhs
    m, k = a.shape
    n = b.shape[1]
    if b.shape[0] != k or k % 64 or a_s.shape != (m, k // 64, 2) or b_s.shape != (k // 64, n, 2):
        raise ValueError(f"{binding.name} {stage}: invalid MX block layout "
                         f"{a.shape}, {a_s.shape}, {b.shape}, {b_s.shape}")
    if a.dtype != b.dtype or a.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise TypeError(f"Expected E4M3 operands, received {a.dtype} and {b.dtype}")
    overrides = {}
    if a.dtype == torch.uint8:
        overrides = {"x1_dtype": op.float8_e4m3fn, "x2_dtype": op.float8_e4m3fn}
    y = op.npu_quant_matmul(
        a, b, b_s, pertoken_scale=a_s, output_dtype=torch.bfloat16,
        scale_dtype=op.float8_e8m0fnu, pertoken_scale_dtype=op.float8_e8m0fnu,
        group_sizes=[1, 1, 32], **overrides,
    )
    if y.shape != (m, n) or y.dtype != torch.bfloat16:
        raise RuntimeError(f"{binding.name} {stage}: invalid MXFP8 output {y.shape}, {y.dtype}")
    binding.counts[stage] += 1
    return y


class _MXLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, binding):
        recipe = binding.recipe
        active = recipe.stages
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.device != weight.device:
            raise TypeError(f"{binding.name} needs BF16 activations and BF16 weight on the same device")
        if x.ndim < 2 or weight.ndim != 2 or x.shape[-1] != weight.shape[-1]:
            raise ValueError("Expected [...,K] input and [N,K] weight")
        if any(d % 64 for d in weight.shape) or ("dw" in active and x.numel() // x.shape[-1] % 64):
            raise ValueError(f"{binding.name}: MX reduction dimensions must be multiples of 64")
        op = _backend(x)
        ctx.binding = binding
        ctx.shape = x.shape
        need_x, need_w = ctx.needs_input_grad[:2]
        # Save only what is needed, via save_for_backward so non-reentrant
        # checkpointing can evict it. No persistent quantized-weight cache.
        x_saved = (x if need_w else None, None)
        w_saved = (weight if need_x else None, None)
        if "fwd" in active:
            flat = x.reshape(-1, x.shape[-1])
            if recipe.dual and need_w and "dw" in active:
                fwd_x, x_saved = _dual(op, flat, recipe)
            else:
                fwd_x = _quant(op, flat, -1, recipe)
            if recipe.dual and need_x and "dx" in active:
                fwd_w, w_saved = _dual(op, weight, recipe)
            else:
                fwd_w = _quant(op, weight, -1, recipe)
            # Y = X @ W.T, both scaled along input channels.
            y = _gemm(op, fwd_x, _transpose(fwd_w), binding, "fwd")
            y = y.reshape(*x.shape[:-1], weight.shape[0])
        else:
            y = F.linear(x, weight)
        ctx.save_for_backward(*x_saved, *w_saved)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        x, sx, weight, sw = ctx.saved_tensors
        binding = ctx.binding
        recipe = binding.recipe
        need_x, need_w = ctx.needs_input_grad[:2]
        if grad_output.dtype != torch.bfloat16:
            raise TypeError("Expected a BF16 projection gradient")
        op = _backend(grad_output)
        dy = grad_output.reshape(-1, grad_output.shape[-1])
        dx = dw = dy_rows = dy_cols = None
        if recipe.dual and need_x and need_w and {"dx", "dw"} <= recipe.stages:
            dy_rows, dy_cols = _dual(op, dy, recipe)
        if need_x:
            if "dx" in recipe.stages:
                # dX = dY @ W, both scaled along output channels.
                lhs = dy_rows if dy_rows is not None else _quant(op, dy, -1, recipe)
                rhs = (weight, sw) if sw is not None else _quant(op, weight, -2, recipe)
                dx = _gemm(op, lhs, rhs, binding, "dx")
                del lhs, rhs, dy_rows
            else:
                dx = torch.mm(dy, weight)
            dx = dx.reshape(ctx.shape)
        if need_w:
            if "dw" in recipe.stages:
                # dW = dY.T @ X, both scaled along the flattened token axis.
                lhs = dy_cols if dy_cols is not None else _quant(op, dy, -2, recipe)
                rhs = (x, sx) if sx is not None else _quant(op, x.reshape(-1, x.shape[-1]), -2, recipe)
                dw = _gemm(op, _transpose(lhs), rhs, binding, "dw")
            else:
                dw = torch.mm(dy.t(), x.reshape(-1, x.shape[-1]))
        return dx, dw, None


def linear(x, weight, options):
    """Functional projection. Caller supplies a [N,K] unsharded BF16 weight."""
    recipe = Recipe.parse(options)
    if not recipe.stages:
        return F.linear(x, weight)
    return _MXLinear.apply(x, weight, _Binding(recipe, "linear"))


def _forward(module, input):
    return _MXLinear.apply(input, module.weight, module._rsi_mx)


def apply(model: torch.nn.Module, options: dict):
    """Select exact module suffixes, retaining the original Parameter objects."""
    recipe = Recipe.parse(options)
    if not recipe.stages:
        return []
    targets = options.get("lowp_targets", ["linear_attn.in_proj_qkv"])
    if isinstance(targets, str):
        targets = [targets]
    if (not isinstance(targets, (list, tuple)) or not targets
            or any(not isinstance(t, str) or not t.strip() for t in targets)):
        raise ValueError("lowp_targets must contain exact module suffixes")
    layers = options.get("lowp_layers")
    if layers is not None and (not isinstance(layers, (list, tuple)) or not layers
                               or any(type(i) is not int or i < 0 for i in layers)):
        raise ValueError("lowp_layers must contain zero-based layer indices")
    selected, found, found_layers = [], set(), set()
    for path, module in model.named_modules():
        name = ".".join(p for p in path.split(".") if p not in _WRAPPERS)
        matching = [t for t in targets if name == t or name.endswith("." + t)]
        if not matching:
            continue
        if layers is not None:
            index = _LAYER.search(name)
            if index is None or int(index.group(1)) not in layers:
                continue
            found_layers.add(int(index.group(1)))
        if type(module) is not torch.nn.Linear or module.bias is not None:
            raise TypeError(f"{name} must be an ordinary bias-free nn.Linear")
        if "forward" in vars(module) or hasattr(module, "_rsi_mx"):
            raise RuntimeError(f"Cannot override an already modified projection: {name}")
        if module.in_features % 64 or module.out_features % 64:
            raise ValueError(f"{name} needs both projection dimensions divisible by 64")
        selected.append((name, module))
        found.update(matching)
    missing = set(targets) - found
    absent = set(layers or ()) - found_layers
    if missing or absent:
        raise ValueError(f"Unmatched MXFP8 targets {sorted(missing)} or layers {sorted(absent)}")
    for name, module in selected:
        module._rsi_mx = _Binding(recipe, name)
        module.forward = MethodType(_forward, module)
    return [name for name, _ in selected]


def audit(model: torch.nn.Module):
    """Check for bypassed projections after backward, without device synchronization."""
    totals = {"modules": 0, "fwd": 0, "dx": 0, "dw": 0}
    for module in model.modules():
        binding = getattr(module, "_rsi_mx", None)
        if binding is None:
            continue
        totals["modules"] += 1
        for stage in binding.recipe.stages:
            if not binding.counts[stage]:
                raise RuntimeError(f"{binding.name}: selected MXFP8 {stage} was never executed")
            totals[stage] += binding.counts[stage]
    return totals
