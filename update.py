"""Optional clipped AdamW for contiguous BF16 expert shards on Ascend.

Construct ExpertAdamW(trainable, experts) in place of the stock AdamW, then
call apply_clip(factor) in place of foreach_mul_(grads, factor). Keep the
global norm, all collectives, step(), post-hook, zero_grad() and publication
unchanged. The large expert gradients are consumed with scaling in step()
and are never read between step() and zero_grad(). There is no gradient
accumulation between apply_clip() and step().

The CPU backend is an explicit arithmetic oracle for tests only.
"""
import math

import torch
from torch.optim.adamw import adamw

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    triton = None


if triton is not None:

    @triton.jit
    def _update(P, G, M, V, FACTOR, n, step_size, correction2_sqrt, BLOCK: tl.constexpr):
        # Each program processes a disjoint sequence of tiles. No scratch
        # tensors, atomics, transfers to the host or additional collectives.
        factor = tl.load(FACTOR)
        for base in range(tl.program_id(0) * BLOCK, n, tl.num_programs(0) * BLOCK):
            off = base + tl.arange(0, BLOCK)
            live = off < n
            p = tl.load(P + off, live, other=0.).to(tl.float32)
            g = tl.load(G + off, live, other=0.).to(tl.float32)
            m = tl.load(M + off, live, other=0.).to(tl.float32)
            v = tl.load(V + off, live, other=0.).to(tl.float32)
            # Preserve the BF16 write/read boundary of foreach_mul_(grad, factor).
            g = tl.cast(g * factor, tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
            m = m + 0.1 * (g - m)
            v = 0.999 * v + (0.001 * g) * g
            denom = tl.sqrt(v) / correction2_sqrt + 1.e-8
            p = p - (step_size * m) / denom
            tl.store(P + off, tl.cast(p, tl.bfloat16, fp_downcast_rounding="rtne"), live)
            tl.store(M + off, tl.cast(m, tl.bfloat16, fp_downcast_rounding="rtne"), live)
            tl.store(V + off, tl.cast(v, tl.bfloat16, fp_downcast_rounding="rtne"), live)


def _cpu_update(p, g, m, v, factor, step_size, correction2_sqrt):
    grad = (g.float() * factor).bfloat16().float()
    first = torch.lerp(m.float(), grad, 0.1)
    second = v.float().mul_(0.999).addcmul_(grad, grad, value=0.001)
    denom = second.sqrt().div_(correction2_sqrt).add_(1.e-8)
    p.copy_(p.float().addcdiv_(first, denom, value=-step_size))
    m.copy_(first)
    v.copy_(second)


class ExpertAdamW(torch.optim.AdamW):
    """One AdamW parameter group and one normal optimizer step per PT batch."""

    def __init__(self, trainable, experts, *, backend="triton", min_elements=1 << 24, block=2048):
        params = list(trainable)
        candidate_ids = {id(p) for p in experts}
        ids = {id(p) for p in params}
        if not params or len(ids) != len(params) or not candidate_ids.issubset(ids):
            raise ValueError("Expected unique trainable tensors, including every expert shard")
        device = params[0].device
        if any(p.device != device or not p.requires_grad or p.is_complex() for p in params):
            raise ValueError("Expected real trainable tensors on one device")
        if min_elements <= 0 or block not in (512, 1024, 2048, 4096):
            raise ValueError("Invalid expert size threshold or Triton tile")
        if backend == "triton":
            if triton is None or device.type not in ("npu", "privateuseone"):
                raise RuntimeError("ExpertAdamW needs triton-ascend and NPU tensors")
            props = triton.runtime.driver.active.utils.get_device_properties(device.index)
            self.cores = int(props["num_vectorcore"])
            if self.cores < 1:
                raise RuntimeError("No vector cores available")
        elif backend != "cpu" or device.type != "cpu":
            raise ValueError("The CPU arithmetic oracle accepts CPU tensors only")
        super().__init__(params, lr=1.e-5, betas=(0.9, 0.999), eps=1.e-8, weight_decay=0.,
                         fused=True, foreach=False)
        self.backend, self.block, self.device = backend, block, device
        self.large, self.native = [], []
        for p in params:
            # Only explicitly named expert shards may use int32 Triton offsets.
            # PLE and other vocabulary shards stay on the stock optimizer.
            large = (id(p) in candidate_ids and p.dtype == torch.bfloat16
                     and p.is_contiguous() and min_elements <= p.numel() < (1 << 30))
            (self.large if large else self.native).append(p)
        self._ids = tuple(map(id, params))
        self._factor = None
        self._iteration = 0

    def load_state_dict(self, state_dict):
        if self._factor is not None:
            raise RuntimeError("Cannot load an optimizer while a clipped update is pending")
        super().load_state_dict(state_dict)
        # One-time host reads on restoration only. No scalar fences during PT.
        counts = {float(self.state.get(p, {}).get("step", 0))
                  for p in self.param_groups[0]["params"]}
        if len(counts) != 1:
            raise ValueError("All AdamW state counters must agree")
        self._iteration = int(counts.pop())

    @torch.no_grad()
    def apply_clip(self, factor):
        """Use the existing all-reduced global factor exactly once per tensor."""
        if self._factor is not None:
            raise RuntimeError("Duplicate gradient clipping")
        if factor.device != self.device or factor.dtype != torch.float32 or factor.ndim != 0:
            raise ValueError("Expected a device FP32 scalar from the global gradient norm")
        group = self.param_groups[0]
        if (len(self.param_groups) != 1 or tuple(map(id, group["params"])) != self._ids
                or group["betas"] != (0.9, 0.999) or group["eps"] != 1.e-8
                or group["weight_decay"] != 0. or group["maximize"] or group["amsgrad"]
                or group["differentiable"] or group["capturable"] or group["foreach"]
                or not group["fused"] or not isinstance(group["lr"], float)
                or getattr(self, "grad_scale", None) is not None
                or getattr(self, "found_inf", None) is not None):
            raise ValueError("Unsupported PT optimizer configuration")
        if any(p.grad is None or p.grad.layout != torch.strided for p in group["params"]):
            raise RuntimeError("Every trainable shard must have a dense gradient")
        if any(not p.grad.is_contiguous() for p in self.large):
            raise RuntimeError("Expert Triton gradients must be contiguous")
        if self.native:
            torch._foreach_mul_([p.grad for p in self.native], factor)
        self._factor = factor

    def _tensors(self, group, params):
        # Reuse AdamW's lazy allocation, dtype, device and checkpoint format.
        tensors = ([], [], [], [], [], [])
        self._init_group(dict(group, params=params), *tensors)
        if len(tensors[0]) != len(params):
            raise RuntimeError("Missing gradient during optimizer update")
        return tensors

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None or self._factor is None:
            raise RuntimeError("Expected apply_clip(global_factor) followed by step()")
        group = self.param_groups[0]
        lr = group["lr"]
        if self.native:
            adamw(*self._tensors(group, self.native), foreach=False, fused=True, amsgrad=False,
                  beta1=0.9, beta2=0.999, lr=lr, weight_decay=0., eps=1.e-8, maximize=False)
        t = self._iteration + 1
        if self.large:
            params, grads, first, second, _, ticks = self._tensors(group, self.large)
            torch._foreach_add_(ticks, 1.)
            step_size = lr / (1. - 0.9 ** t)
            correction2_sqrt = math.sqrt(1. - 0.999 ** t)
            for p, g, m, v in zip(params, grads, first, second):
                if self.backend == "cpu":
                    _cpu_update(p, g, m, v, self._factor, step_size, correction2_sqrt)
                else:
                    n = p.numel()
                    grid = (min(self.cores, (n + self.block - 1) // self.block),)
                    _update[grid](p, g, m, v, self._factor, n, step_size,
                                  correction2_sqrt, self.block, multibuffer=False)
            if self.backend == "triton":
                torch.autograd.graph.increment_version(params + first + second)
        self._iteration = t
        self._factor = None
