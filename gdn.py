"""Qwen4 training GDN with static per-layer dispatch and unchanged parameter names.

Call install(options) before constructing the model. Defaults leave the reference
class untouched. A fresh process per candidate keeps activation-checkpoint replay
and the original forward on the same path. Only the training path is replaced.

The BSND operator contracts follow FSDPTurbo's AscendC adapters (Apache-2.0,
Huawei Technologies and Tianjin University). The fallback scan implements the
chunk-WY equations used by the Qwen4 reference (Apache-2.0, Qwen Team,
HuggingFace and Huawei Technologies).
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Options:
    core: str = "eager"
    conv: str = "eager"
    proj: str = "separate"
    solve: str = "triangular"
    chunk: int = 64
    fuse_beta: bool = False

    def __post_init__(self):
        choices = (
            ("gdn", self.core, ("eager", "ascendc", "ascendc_repeat", "scan")),
            ("gdn_conv", self.conv, ("eager", "ascendc")),
            ("gdn_proj", self.proj, ("separate", "ba")),
            ("gdn_solve", self.solve, ("triangular", "polynomial")),
        )
        for name, value, supported in choices:
            if value not in supported:
                raise ValueError(f"Invalid {name}={value!r}, expected one of {supported}")
        if self.solve != "triangular" and self.core != "scan":
            raise ValueError("gdn_solve is available only with gdn=scan")
        if type(self.chunk) is not int or self.chunk not in (32, 64, 128):
            raise ValueError("gdn_chunk must be 32, 64 or 128")
        if self.core == "eager" and self.chunk != 64:
            raise ValueError("The unmodified reference uses gdn_chunk=64")
        if type(self.fuse_beta) is not bool:
            raise TypeError("gdn_fuse_beta must be a bool")
        if self.fuse_beta and not self.core.startswith("ascendc"):
            raise ValueError("gdn_fuse_beta requires an AscendC core")
        if self.core.startswith("ascendc") and self.chunk == 32 and not self.fuse_beta:
            raise ValueError("The 32-token AscendC kernel requires gdn_fuse_beta=True")


class _AscendGDN(torch.autograd.Function):
    """Training-only FLA composite. Every saved tensor participates in checkpointing."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta, chunk, fuse_beta):
        output, state = _AscendGDN.compute(q, k, v, g, beta, chunk, fuse_beta)
        ctx.scale = q.shape[-1] ** -0.5
        ctx.chunk = chunk
        ctx.q_shape = q.shape
        ctx.save_for_backward(*state)
        return output

    @staticmethod
    def compute(q, k, v, g, beta, chunk, fuse_beta):
        from fla_npu.ops.ascendc import chunk_gated_delta_rule_fwd

        result = chunk_gated_delta_rule_fwd(
            q, k, v, g, beta, scale=q.shape[-1] ** -0.5, initial_state=None,
            output_final_state=False, chunk_size=chunk, cu_seqlens=None,
            chunk_indices=None, disable_recompute=True,
            return_intermediate_states=False, use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=fuse_beta, layout="BSND",
        )
        output, _, g_cumsum, a, aux1, aux2, q_norm, k_norm, q_rstd, k_rstd = result
        if output.shape != v.shape:
            raise RuntimeError("Unexpected AscendC output layout")
        beta_raw = None
        if fuse_beta:
            # The two auxiliary slots contain the optional state and effective
            # beta. The state is disabled and cannot have the gate's shape.
            effective = [t for t in (aux1, aux2) if t is not None and t.shape == beta.shape]
            if len(effective) != 1:
                raise RuntimeError("AscendC did not return the effective beta for backward")
            beta_raw, beta = beta, effective[0]
        state = q_norm, k_norm, v, g_cumsum, beta, a, q_rstd, k_rstd, beta_raw
        return output.to(v.dtype), state

    @staticmethod
    def backward(ctx, grad):
        from fla_npu.ops.ascendc import chunk_gated_delta_rule_bwd

        q, k, v, g, beta, a, q_rstd, k_rstd, beta_raw = ctx.saved_tensors
        dq, dk, dv, dbeta, dg, _, _, _ = chunk_gated_delta_rule_bwd(
            q, k, v, g, beta, a, grad.contiguous(), ctx.scale,
            chunk_size=ctx.chunk, cu_seqlens=None, chunk_indices=None,
            initial_state=None, dht=None, q_rstd=q_rstd, k_rstd=k_rstd,
            use_qk_l2norm_in_kernel=True, layout="BSND", beta_raw=beta_raw,
            use_beta_sigmoid_in_kernel=beta_raw is not None,
        )
        if dq.shape != ctx.q_shape or dk.shape != ctx.q_shape:
            raise RuntimeError("AscendC did not reduce grouped Q/K. Try gdn=ascendc_repeat.")
        if dg.dtype != torch.float32 or dg.shape != beta.shape or dbeta.shape != beta.shape:
            raise RuntimeError("Invalid AscendC GDN gate gradients")
        return dq.to(v.dtype), dk.to(v.dtype), dv.to(v.dtype), dg, dbeta.to(v.dtype), None, None


_CURRENT = ContextVar("gdn_chunk_checkpoint", default=None)


@dataclass
class _Budget:
    limit: int
    live: int = 0
    peak: int = 0
    step: int = 0


@dataclass
class _Binding:
    layer: int
    budget: _Budget
    forward: int = 0
    replay: int = 0
    backward: int = 0
    last_verified: int = 0
    largest: int = 0
    checks: list = field(default_factory=list)


def _retained_bytes(tensors):
    # V and the raw beta are both an input and backward state. Count each
    # storage once, including any unused portion of a retained view.
    storages = {}
    for tensor in tensors:
        if tensor is not None:
            storage = tensor.untyped_storage()
            storages[(tensor.device, storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


class _SavedChunk:
    def __init__(self, binding, inputs, chunk, fuse_beta, output, state):
        self.binding = binding
        self.epoch = binding.budget.step
        self.settings = (chunk, fuse_beta)
        self.inputs = tuple(x.detach() for x in inputs)
        self.output = output.detach()
        self.state = tuple(None if x is None else x.detach() for x in state)
        tensors = self.inputs + (self.output,) + self.state
        self.versions = tuple(None if x is None else x._version for x in tensors)
        self.size = _retained_bytes(tensors)
        budget = binding.budget
        if budget.live + self.size > budget.limit:
            raise RuntimeError(f"GDN checkpoint cache needs {budget.live + self.size} bytes at layer "
                               f"{binding.layer}, exceeding {budget.limit}. Select fewer gdn_cache_layers.")
        budget.live += self.size
        budget.peak = max(budget.peak, budget.live)
        binding.largest = max(binding.largest, self.size)
        binding.forward += 1
        self.replayed = False

    def restore(self, binding, inputs, chunk, fuse_beta):
        if (binding is not self.binding or self.replayed or self.epoch != binding.budget.step or
                self.settings != (chunk, fuse_beta)):
            raise RuntimeError("Invalid layer, generation or duplicate GDN replay")
        saved = self.inputs + (self.output,) + self.state
        if self.versions != tuple(None if x is None else x._version for x in saved):
            raise RuntimeError("A GDN checkpoint input or saved state was mutated")
        valid = []
        for old, new in zip(self.inputs, inputs, strict=True):
            if old.shape != new.shape or old.device != new.device or old.dtype != new.dtype:
                raise RuntimeError("GDN replay input metadata changed")
            # Do not use hashes, samples or host scalar checks. Every Q, K,
            # V, decay and beta element participates in the update guard.
            valid.append((old == new.detach()).all())
        binding.checks.append(torch.stack(valid).all())
        self.replayed = True
        binding.replay += 1
        return self.output.detach(), self.state

    def release(self):
        self.binding.budget.live -= self.size
        self.inputs = self.output = self.state = None


@dataclass
class _Slot:
    saved: _SavedChunk | None = None


@contextmanager
def _phase(peer, slot, replay):
    token = _CURRENT.set((slot, replay))
    finished = False
    try:
        with peer:
            yield
        finished = True
    finally:
        _CURRENT.reset(token)
        # Non-reentrant checkpoint replay normally exits early as soon as
        # the final requested tensor has been restored.
        if (replay or not finished) and slot.saved is not None:
            slot.saved.release()
            slot.saved = None


def wrap_context(previous=None):
    """Compose with collective.context or ep.route_context without modifying either."""
    if previous is not None and not callable(previous):
        raise TypeError("Expected a non-reentrant checkpoint context factory")

    def make():
        original, replay = previous() if previous is not None else (nullcontext(), nullcontext())
        slot = _Slot()
        return _phase(original, slot, False), _phase(replay, slot, True)

    return make


class _CachedAscendGDN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta, chunk, fuse_beta, binding):
        scope = _CURRENT.get()
        if scope is None:
            raise RuntimeError("gdn_cache_layers requires gdn.wrap_context on the block checkpoint")
        slot, replay = scope
        inputs = (q, k, v, g, beta)
        if replay:
            if slot.saved is None:
                raise RuntimeError("Missing original GDN forward in this checkpoint")
            output, state = slot.saved.restore(binding, inputs, chunk, fuse_beta)
        else:
            if slot.saved is not None:
                raise RuntimeError("Each checkpoint may retain only its own GDN layer")
            output, state = _AscendGDN.compute(*inputs, chunk, fuse_beta)
            slot.saved = _SavedChunk(binding, inputs, chunk, fuse_beta, output, state)
        ctx.scale = q.shape[-1] ** -0.5
        ctx.chunk, ctx.q_shape, ctx.binding = chunk, q.shape, binding
        # Both passes save the same tensors in the same order, so checkpoint
        # unpack hooks and the unmodified native backward see the full state.
        ctx.save_for_backward(*state)
        return output

    @staticmethod
    def backward(ctx, grad):
        gradients = _AscendGDN.backward(ctx, grad)
        ctx.binding.backward += 1
        return (*gradients, None)


def bind_cache(model, options):
    """Enable after model.prepare. Layers use zero-based decoder block indices."""
    selected = options.get("gdn_cache_layers")
    if selected is None or selected == "off":
        if "gdn_cache_mib" in options:
            raise ValueError("gdn_cache_mib requires gdn_cache_layers")
        return 0
    if options.get("gdn") not in ("ascendc", "ascendc_repeat"):
        raise ValueError("GDN checkpoint retention requires an AscendC core")
    if hasattr(model, "_gdn_bindings"):
        raise RuntimeError("The GDN checkpoint policy is already installed")
    layers = model.model.language_model.layers
    eligible = {idx: block.linear_attn for idx, block in enumerate(layers)
                if getattr(block, "linear_attn", None) is not None}
    if selected == "all":
        selected = list(eligible)
    if (not isinstance(selected, (list, tuple)) or not selected
            or any(type(i) is not int or i not in eligible for i in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("gdn_cache_layers must be 'all' or distinct zero-based GDN block indices")
    owners = [eligible[i] for i in selected]
    if (len({id(m) for m in owners}) != len(owners)
            or any(hasattr(m, "_gdn_cache") for m in owners)):
        raise RuntimeError("Expected distinct, unbound GDN layers")
    limit = options.get("gdn_cache_mib", 9216)
    if type(limit) is not int or not 1 <= limit <= 9216:
        raise ValueError("gdn_cache_mib must be between 1 and 9216 MiB")
    budget = _Budget(limit * 1024**2)
    bindings = tuple(_Binding(i, budget) for i in selected)
    for layer, binding in zip(owners, bindings):
        layer._gdn_cache = binding
    model._gdn_bindings = bindings
    return len(bindings)


def verify_cache(model):
    """Run after the complete backward and before any optimizer update."""
    import torch.distributed as dist

    bindings = model._gdn_bindings
    budget = bindings[0].budget
    expected = bindings[0].forward - bindings[0].last_verified
    checks = []
    for b in bindings:
        if (budget.live or b.budget is not budget or b.forward != b.replay or
                b.forward != b.backward or b.forward - b.last_verified != expected or
                len(b.checks) != expected or expected <= 0):
            raise RuntimeError(f"Missing GDN forward, replay, backward or release at layer {b.layer}")
        checks.extend(b.checks)
    ok = torch.stack(checks).all().int()
    if dist.is_initialized():
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=dist.group.WORLD)
    if not ok.item():
        raise RuntimeError("GDN replay input changed. Refusing the optimizer update.")
    for b in bindings:
        b.last_verified = b.forward
        b.checks.clear()
    budget.step += 1
    return dict(steps=budget.step, layers=[b.layer for b in bindings],
                forward=sum(b.forward for b in bindings), replay_hits=sum(b.replay for b in bindings),
                backward=sum(b.backward for b in bindings), live_bytes=budget.live,
                peak_bytes=budget.peak, limit_bytes=budget.limit,
                largest_layer_bytes=max(b.largest for b in bindings))


def ascend_gdn(q, k, v, g, beta, repeat=False, chunk=64, fuse_beta=False, cache=None):
    """Use grouped Q/K by default. With fuse_beta, beta is the raw logit."""
    if (q.ndim != 4 or q.shape != k.shape or q.shape[:2] != v.shape[:2]
            or q.shape[-1] != 128 or v.shape[-1] != 128
            or beta.shape != v.shape[:-1] or g.shape != beta.shape
            or v.shape[2] % q.shape[2] or v.shape[2] // q.shape[2] > 4):
        raise ValueError("Expected aligned Qwen4 GDN tensors in BSND layout")
    if (q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype
            or beta.dtype != q.dtype or g.dtype != torch.float32):
        raise TypeError("AscendC GDN expects BF16 q/k/v/beta and FP32 decay")
    if repeat and q.shape[2] != v.shape[2]:
        n = v.shape[2] // q.shape[2]
        q, k = q.repeat_interleave(n, 2), k.repeat_interleave(n, 2)
    inputs = tuple(t.contiguous() for t in (q, k, v, g, beta))
    if cache is not None:
        return _CachedAscendGDN.apply(*inputs, chunk, fuse_beta, cache)
    return _AscendGDN.apply(*inputs, chunk, fuse_beta)


def _solve(matrix, rhs, method):
    if method == "triangular":
        return torch.linalg.solve_triangular(matrix, rhs, upper=False, unitriangular=True)
    if method != "polynomial":
        raise ValueError(f"Unknown triangular solve method {method}")
    # For a strictly triangular N of width w, N**w = 0. The finite product
    # (I+N)(I+N²)(I+N⁴)... computes (I-N)^(-1) using only batched GEMMs.
    width = matrix.shape[-1]
    power = -matrix.tril(-1)
    inv = torch.eye(width, device=matrix.device, dtype=matrix.dtype) + power
    for _ in range(1, (width - 1).bit_length()):
        power = torch.bmm(power, power)
        inv = inv + torch.bmm(power, inv)
    return torch.bmm(inv, rhs)


def scan_gdn(q, k, v, g, beta, *, chunk=64, solve="triangular"):
    """FP32 fallback. No in-place slice updates or sequential output GEMMs.

    Each sequence has its own zero initial state. Consecutive value heads share
    one Q/K head. Only the state recurrence is serial. The temporal dimension
    is chunk-major so unbind supplies complete GEMM operands without per-step
    copies, and its backward concatenates gradients once.
    """
    b, length, h, d = q.shape
    hv, dv = v.shape[-2:]
    if not length or chunk <= 0 or hv % h or k.shape != q.shape:
        raise ValueError("Invalid grouped-head shape or chunk length")
    if v.shape[:2] != q.shape[:2] or beta.shape != v.shape[:-1] or g.shape != beta.shape:
        raise ValueError("Incompatible GDN value or gate shape")
    if h != hv:
        # Match the point at which repeated-head gradients are rounded in BF16.
        q, k = q.repeat_interleave(hv // h, 2), k.repeat_interleave(hv // h, 2)
    dtype = q.dtype
    n_chunks = (length + chunk - 1) // chunk
    pad = n_chunks * chunk - length
    batch = b * hv

    def pack(x):
        if x.ndim == 3:
            x = x.unsqueeze(-1)
        if pad:
            x = F.pad(x, (0, 0, 0, 0, 0, pad))
        x = x.reshape(b, n_chunks, chunk, hv, -1).permute(1, 0, 3, 2, 4)
        return x.contiguous().view(n_chunks * batch, chunk, -1).float()

    def normalize(x):
        return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)

    def steps(x):
        return x.unflatten(0, (n_chunks, batch)).unbind(0)

    q = normalize(pack(q)) * (d ** -0.5)
    k = normalize(pack(k))
    v, beta = pack(v), pack(beta)
    log_decay = pack(g).cumsum(1)
    decay = log_decay.exp()
    upper = torch.ones((chunk, chunk), dtype=torch.bool, device=q.device).triu(1)
    pair_decay = (log_decay - log_decay.transpose(1, 2)).masked_fill(upper, -torch.inf).exp()
    k_beta = k * beta
    kk = torch.bmm(k_beta, k.transpose(1, 2)) * pair_decay
    scores = torch.bmm(q, k.transpose(1, 2)) * pair_decay
    rhs = torch.cat((v * beta, k_beta * decay), -1)
    u, w = _solve(kk, rhs, solve).split((dv, d), -1)
    values, decay_keys = steps(u.contiguous()), steps(w.contiguous())
    keys = steps(k * (log_decay[:, -1:] - log_decay).exp())
    factors = steps(decay[:, -1:])
    states = [u.new_zeros(batch, d, dv)]
    corrections = [values[0]]
    for i in range(1, n_chunks):
        update = torch.bmm(keys[i - 1].transpose(1, 2), corrections[-1])
        states.append(states[-1] * factors[i - 1] + update)
        corrections.append(values[i] - torch.bmm(decay_keys[i], states[-1]))
    out = torch.bmm(q * decay, torch.cat(states, 0))
    out = out + torch.bmm(scores, torch.cat(corrections, 0))
    out = out.view(n_chunks, b, hv, chunk, dv).permute(1, 0, 3, 2, 4)
    return out.reshape(b, n_chunks * chunk, hv, dv)[:, :length].to(dtype).contiguous()


class _AscendConv(torch.autograd.Function):
    """Static causal depthwise convolution. SiLU stays outside the kernel."""

    @staticmethod
    def forward(ctx, x, weight, heads):
        from fla_npu.ops.ascendc import causal_conv1d

        history = x.new_zeros((x.shape[0], weight.shape[0] - 1, x.shape[-1]))
        # Avoid the compatibility API installing an extra BSH backward. Here
        # the explicit autograd Function owns the head-major BNSD backward.
        result = causal_conv1d(
            x.detach(), weight.detach(), None, history, query_start_loc=None, initial_state_mode=None,
            activation_mode=0, pad_slot_id=-1, run_mode=0, head_num=heads,
        )
        if result.shape != (x.shape[0], heads, x.shape[1], x.shape[-1] // heads):
            raise RuntimeError("Unexpected AscendC causal convolution layout")
        ctx.save_for_backward(x, weight)
        return result

    @staticmethod
    def backward(ctx, dy):
        from fla_npu.ops.ascendc import causal_conv1d_bwd

        x, weight = ctx.saved_tensors
        dx, dw, _, _ = causal_conv1d_bwd(
            x=x, weight=weight, y=None, dy=dy.contiguous(), initial_state=None,
            dht=None, query_start_loc=None, activation=0, input_layout="BNSD",
        )
        return dx.reshape_as(x), dw.to(weight.dtype), None


def _qkv(layer, x, conv):
    batch, length, _ = x.shape
    hk, hv = layer.num_k_heads, layer.num_v_heads
    dk, dv = layer.head_k_dim, layer.head_v_dim
    if layer.activation not in ("silu", "swish"):
        raise ValueError("Qwen4 GDN expects a SiLU convolution activation")
    if conv == "ascendc":
        if layer.conv1d.bias is not None or dk != dv or dk != 128 or layer.conv_kernel_size != 4:
            raise ValueError("AscendC requires bias-free 4-tap Qwen4 GDN convolution")
        weight = layer.conv1d.weight.squeeze(1).t().to(x.dtype).contiguous()
        y = _AscendConv.apply(x.contiguous(), weight, 2 * hk + hv)
        return tuple(t.transpose(1, 2) for t in F.silu(y).split((hk, hk, hv), 1))
    weight = layer.conv1d.weight
    raw = F.conv1d(x.transpose(1, 2).to(weight.dtype), weight, layer.conv1d.bias,
                   padding=layer.conv_kernel_size - 1, groups=x.shape[-1])
    y = F.silu(raw[:, :, :length]).to(x.dtype).transpose(1, 2)
    q, k, v = y.split((hk * dk, hk * dk, hv * dv), -1)
    return q.reshape(batch, length, hk, dk), k.reshape(batch, length, hk, dk), v.reshape(batch, length, hv, dv)


def train_forward(layer, hidden_states, attention_mask, options, eager_core=None):
    """Cache-free pretraining path. The packed rows remain independent sequences."""
    x = hidden_states
    if attention_mask is not None:
        x = (x * attention_mask.unsqueeze(-1)).to(x.dtype)
    mixed, gate = layer.in_proj_qkv(x), layer.in_proj_z(x)
    if options.proj == "ba":
        if layer.in_proj_b.bias is not None or layer.in_proj_a.bias is not None:
            raise ValueError("GDN BA fusion requires bias-free projections")
        weight = torch.cat((layer.in_proj_b.weight, layer.in_proj_a.weight), 0)
        b, a = F.linear(x, weight).chunk(2, dim=-1)
    else:
        b, a = layer.in_proj_b(x), layer.in_proj_a(x)
    q, k, v = _qkv(layer, mixed, options.conv)
    beta = b if options.fuse_beta else b.sigmoid()
    g = -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias)
    if options.core == "scan":
        y = scan_gdn(q, k, v, g, beta, chunk=options.chunk, solve=options.solve)
    elif options.core == "eager":
        y, _ = eager_core(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    else:
        y = ascend_gdn(q, k, v, g, beta, repeat=options.core == "ascendc_repeat",
                       chunk=options.chunk, fuse_beta=options.fuse_beta,
                       cache=getattr(layer, "_gdn_cache", None))
    # Keep the reference norm's BF16 rounding before the parameter multiply
    # and its model-configured FP32 Sigmoid (different from the convolution).
    dim = layer.head_v_dim
    y = layer.norm(y.reshape(-1, dim), gate.reshape(-1, dim))
    return layer.out_proj(y.reshape(x.shape[0], x.shape[1], -1))


def install(options: dict):
    """Install once before module construction, without replacing parameters."""
    config = Options(
        options.get("gdn", "eager"), options.get("gdn_conv", "eager"),
        options.get("gdn_proj", "separate"), options.get("gdn_solve", "triangular"),
        options.get("gdn_chunk", 64), options.get("gdn_fuse_beta", False),
    )
    from fsdp_turbo.models.qwen.qwen4_moe import modeling_qwen4_moe as model

    cls = model.Qwen4MoeTextGatedDeltaNet
    previous = getattr(cls.forward, "_rsi_gdn", None)
    if previous is not None:
        if previous != config:
            raise RuntimeError("Changing GDN options during a live run would break checkpoint replay")
        return config
    if config == Options():
        return config
    if config.core.startswith("ascendc"):
        from fla_npu.ops.ascendc import chunk_gated_delta_rule_fwd, chunk_gated_delta_rule_bwd  # noqa: F401
    if config.conv == "ascendc":
        from fla_npu.ops.ascendc import causal_conv1d, causal_conv1d_bwd  # noqa: F401
    original = cls.forward

    @wraps(original)
    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if cache is not None:
            return original(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
        if kwargs.get("cache_params") is not None:
            return original(self, hidden_states, attention_mask=attention_mask, **kwargs)
        if any(kwargs.get(k) is not None for k in ("cu_seq_lens_q", "cu_seqlens", "cp_context")):
            raise ValueError("GDN fast path only supports fixed-length BSND sequences without context parallelism")
        return train_forward(self, hidden_states, attention_mask, config, model.torch_chunk_gated_delta_rule)

    forward._rsi_gdn = config
    cls.forward = forward
    return config
