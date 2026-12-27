"""Qwen4 PT attention on unpadded sequences with exact causal group selection.

The selector returns integer group IDs. It has no gradient in the original
model. The main Q/K/V, RoPE, attention, gate and output projection all use
autograd. No model weights, optimizer state or decisions survive an update.

install({"qsa": "index"})      accelerated selector, ordinary eager attention
install({"qsa": "npu"})        single masked CANN fusion attention
install({"qsa": "npu_split"})  causal prefix plus a masked suffix, both CANN
install({"qsa": "eager"})      restore the original forward

Optional retention within non-reentrant decoder checkpoints:
    bind_cache(model, options) after model.prepare
    checkpoint_args["context_fn"] = wrap_context(checkpoint_args.get("context_fn"))
    verify_cache(model) once after all backwards and before optimizer updates

qsa_cache="mask" retains the deterministic selector result as its final mask.
"flash" also retains training fusion-attention outputs and softmax metadata.
"suffix" retains only the masked suffix call in the split attention backend.
All three modes re-evaluate the trainable projections with live parameters.
qsa_cache_format="blocks" stores only the lossless int16 selected group IDs,
rebuilding the deterministic dense mask on replay to reduce retained bytes.
"""

from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache, wraps

import torch


_ACTIVE = ContextVar("qsa_checkpoint", default=None)


@dataclass
class _Budget:
    limit: int
    used: int = 0
    peak: int = 0
    step: int = 0


@dataclass
class _Binding:
    layer: int
    mode: str
    budget: _Budget
    blocks: bool
    forward: int = 0
    replay: int = 0
    backward: int = 0
    last_verified: int = 0
    fa_forward: int = 0
    fa_replay: int = 0
    fa_backward: int = 0
    fa_verified: int = 0
    largest: int = 0
    checks: list = field(default_factory=list)

    def on_backward(self, grad):
        self.backward += 1
        return grad


@dataclass
class _Slot:
    entry: object = None


def _versions(owner):
    return tuple((id(p), p._version) for p in owner.parameters())


def _match(before, now):
    if before is None and now is None:
        return None
    if (before is None or now is None or before.shape != now.shape
            or before.device != now.device or before.dtype != now.dtype):
        raise RuntimeError("QSA replay input metadata changed")
    return (before == now.detach()).all()


def _compare(binding, original, current):
    checks = [_match(a, b) for a, b in zip(original, current, strict=True)]
    binding.checks.append(torch.stack([x for x in checks if x is not None]).all())


class _Entry:
    """One layer, one invocation. References to tensors live only in this slot."""

    def __init__(self, owner, source, selection, settings):
        self.binding = owner._qsa_cache
        self.step = self.binding.budget.step
        self.parameters = _versions(owner)
        self.settings = settings
        self.storage = set()
        self.versions = []
        self.bytes = 0
        self.flash = {}
        self.replaying = False
        self.source = self.retain((*source, selection))
        self.binding.forward += 1

    def retain(self, tensors):
        retained = tuple(t.detach() if t is not None else None for t in tensors)
        charge = 0
        for t in retained:
            if t is None:
                continue
            storage = t.untyped_storage()
            key = (t.device, storage.data_ptr())
            if key not in self.storage:
                self.storage.add(key)
                charge += storage.nbytes()
            self.versions.append((t, t._version))
        budget = self.binding.budget
        if budget.used + charge > budget.limit:
            raise RuntimeError(f"QSA layer {self.binding.layer} requires {budget.used + charge} retained bytes, "
                               f"exceeding {budget.limit}. Select fewer QSA or FlashAttention cache layers.")
        self.bytes += charge
        budget.used += charge
        budget.peak = max(budget.peak, budget.used)
        self.binding.largest = max(self.binding.largest, self.bytes)
        return retained

    def restore(self, owner, source, settings):
        b = self.binding
        if (owner._qsa_cache is not b or self.step != b.budget.step or self.replaying
                or settings != self.settings or self.parameters != _versions(owner)):
            raise RuntimeError("Wrong QSA owner, step, parameters, configuration or repeated replay")
        if any(t._version != version for t, version in self.versions):
            raise RuntimeError("QSA inputs or retained tensors were modified in place")
        _compare(b, self.source[:-1], source)
        self.replaying = True
        b.replay += 1
        return self.source[-1]

    def release(self):
        self.binding.budget.used -= self.bytes
        self.source = None
        self.flash.clear()
        self.versions.clear()
        self.storage.clear()


@contextmanager
def _phase(peer, slot, replay):
    token = _ACTIVE.set((slot, replay))
    complete = False
    try:
        with peer:
            yield
        complete = True
    finally:
        _ACTIVE.reset(token)
        # Replay frequently exits via the non-reentrant early-stop exception.
        if (replay or not complete) and slot.entry is not None:
            slot.entry.release()
            slot.entry = None


def wrap_context(previous=None):
    """Wrap the existing GDN, collective or EP factory without replacing it."""
    if previous is not None and not callable(previous):
        raise TypeError("Expected a non-reentrant checkpoint context factory")

    def make():
        original, replay = previous() if previous is not None else (nullcontext(), nullcontext())
        slot = _Slot()
        return _phase(original, slot, False), _phase(replay, slot, True)
    return make


def _layers(value, available, option):
    if value == "all":
        value = list(available)
    if (not isinstance(value, (list, tuple)) or not value or
            any(type(i) is not int or i not in available for i in value) or len(set(value)) != len(value)):
        raise ValueError(f"{option} must contain distinct zero-based QSA layer indices")
    return list(value)


def bind_cache(model, options):
    """Bind only the chosen full-attention layers, leaving the GDN layers untouched."""
    mode = options.get("qsa_cache", "off")
    if mode == "off":
        if any(key in options for key in ("qsa_cache_layers", "qsa_flash_layers", "qsa_cache_mib",
                                          "qsa_cache_format")):
            raise ValueError("QSA cache settings require qsa_cache")
        return 0
    if mode not in ("mask", "flash", "suffix"):
        raise ValueError("qsa_cache must be off, mask, flash or suffix")
    form = options.get("qsa_cache_format", "mask")
    if form not in ("mask", "blocks"):
        raise ValueError("qsa_cache_format must be mask or blocks")
    backend = options.get("qsa", "npu")
    if backend not in ("index", "npu", "npu_split") or (mode != "mask" and backend == "index"):
        raise ValueError("FlashAttention retention requires the QSA NPU backend")
    if mode == "suffix" and backend != "npu_split":
        raise ValueError("qsa_cache=suffix requires qsa=npu_split")
    if mode == "mask" and "qsa_flash_layers" in options:
        raise ValueError("qsa_flash_layers requires qsa_cache=flash or suffix")
    available = {i: block.self_attn for i, block in enumerate(model.model.language_model.layers)
                 if getattr(block, "self_attn", None) is not None}
    selected = _layers(options.get("qsa_cache_layers", "all"), available, "qsa_cache_layers")
    flash = () if mode == "mask" else _layers(options.get("qsa_flash_layers", "all"), selected, "qsa_flash_layers")
    limit = options.get("qsa_cache_mib", 2048)
    if type(limit) is not int or not 1 <= limit <= 2048:
        raise ValueError("qsa_cache_mib must be an integer from 1 through 2048")
    owners = [available[i] for i in selected]
    if (hasattr(model, "_qsa_bindings") or len({id(m) for m in owners}) != len(owners)
            or any(hasattr(m, "_qsa_cache") for m in owners)):
        raise RuntimeError("Cannot rebind a live QSA checkpoint policy")
    budget = _Budget(limit * 1024**2)
    bindings = tuple(_Binding(i, mode if i in flash else "mask", budget, form == "blocks") for i in selected)
    for owner, binding in zip(owners, bindings):
        owner._qsa_cache = binding
    model._qsa_bindings = bindings
    return len(bindings)


def verify_cache(model):
    """Verify one or more complete graphs before a single optimizer update."""
    import torch.distributed as dist

    bindings = model._qsa_bindings
    budget = bindings[0].budget
    expected = bindings[0].forward - bindings[0].last_verified
    checks = []
    for b in bindings:
        new_flash = b.fa_forward - b.fa_verified
        if (budget.used or b.budget is not budget or expected <= 0
                or b.forward - b.last_verified != expected or b.forward != b.replay or b.forward != b.backward
                or b.fa_forward != b.fa_replay or b.fa_backward != b.fa_forward
                or (b.mode != "mask" and new_flash < expected)
                or len(b.checks) != expected + new_flash):
            raise RuntimeError(f"Incomplete QSA forward, replay, backward or release at layer {b.layer}")
        checks.extend(b.checks)
    ok = torch.stack(checks).all().int()
    if dist.is_initialized():
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=dist.group.WORLD)
    if not ok.item():
        raise RuntimeError("QSA replay input changed. Refusing the optimizer update.")
    for b in bindings:
        b.checks.clear()
        b.last_verified, b.fa_verified = b.forward, b.fa_forward
    budget.step += 1
    counters = {key: sum(getattr(b, key) for b in bindings) for key in
                ("forward", "replay", "backward", "fa_forward", "fa_replay", "fa_backward")}
    return dict(steps=budget.step, layers=[b.layer for b in bindings],
                selection_format="blocks" if bindings[0].blocks else "mask",
                flash_layers=[b.layer for b in bindings if b.mode != "mask"],
                live_bytes=budget.used, peak_bytes=budget.peak, limit_bytes=budget.limit,
                largest_layer_bytes=max(b.largest for b in bindings), **counters)


@lru_cache(maxsize=2)
def _check_counts(mask, version, batch, length):
    # The model shares the same cumulative mask across all ten layers. Include
    # its version to revalidate even when a loader reuses a mutable tensor.
    if mask.ndim != 2 or mask.size(0) not in (1, batch) or mask.size(1) != length + 1:
        raise ValueError("QSA PT requires [batch, sequence + 1] cumulative counts")
    expected = torch.arange(length + 1, device=mask.device, dtype=mask.dtype)
    if not (mask == expected).all().item():
        raise ValueError("QSA PT cannot flatten padded, cached or variable-length boundaries")


@lru_cache(maxsize=2)
def _geometry(device, length, prefix, ratio):
    # These three tensors are fixed by shape, independent of data and weights.
    pos = torch.arange(length, device=device, dtype=torch.int32)
    causal = pos[None, :] > pos[:, None]
    complete = (pos[prefix:] + 1) // ratio
    groups = torch.arange(length // ratio, device=device, dtype=torch.int32)
    unavailable = groups[None, :] >= complete[:, None]
    blocked = (~unavailable).to(torch.int8)
    return causal, unavailable, blocked


def _rope(x, cos, sin, head_axis=2):
    """M-RoPE with the reference's two BF16 rounding points."""
    width = cos.size(-1)
    rot = x[..., :width]
    left, right = rot.chunk(2, dim=-1)
    rotated = rot * cos.unsqueeze(head_axis) + torch.cat((-right, left), -1) * sin.unsqueeze(head_axis)
    return torch.cat((rotated, x[..., width:]), dim=-1)


@torch.no_grad()
def selected_blocks(indexer, hidden_states, position_embeddings):
    """Return [B,S-budget,budget/ratio] complete groups for an unpadded batch."""
    batch, length, _ = hidden_states.shape
    ratio, budget = indexer.compress_ratio, indexer.token_budget
    if (indexer.index_kv_heads != 1 or ratio <= 0 or budget <= 0
            or budget % ratio or length % ratio):
        raise ValueError("QSA PT requires one index KV head and group-aligned lengths and budget")
    if length <= budget:
        return torch.empty((batch, 0, budget // ratio), dtype=torch.long, device=hidden_states.device)
    cos, sin = position_embeddings
    heads, dim = indexer.index_n_heads, indexer.index_head_dim
    # Every complete group fits for the first budget rows. Their index queries
    # cannot affect the support, but their keys are still needed by later rows.
    qk = indexer.index_qk_proj(hidden_states)
    raw_q, raw_k = qk.split((heads * dim, dim), dim=-1)
    q = indexer.q_layernorm(raw_q[:, budget:].reshape(batch, length - budget, heads, dim))
    q = _rope(q, cos[:, budget:], sin[:, budget:])
    k = raw_k.reshape(batch, length // ratio, ratio, dim).float().mean(2).to(raw_k.dtype)
    k = indexer.k_layernorm(k)
    k = _rope(k.unsqueeze(2), cos[:, ::ratio], sin[:, ::ratio]).squeeze(2)

    # Flatten queries and heads instead of broadcasting K over each query.
    # The large temporary is now [B,(S-budget)*heads,S/ratio] in FP32.
    dot = torch.bmm(q.flatten(1, 2).float(), k.float().transpose(1, 2))
    score = dot.relu_().view(batch, length - budget, heads, -1).sum(2)
    score.div_(math.sqrt(dim))
    unavailable = _geometry(hidden_states.device, length, budget, ratio)[1]
    score.masked_fill_(unavailable, float("-inf"))
    # Each suffix row has >= budget/ratio complete groups. No sentinel is
    # needed. Match the stock sorted topk including its behavior on ties.
    return score.topk(budget // ratio, dim=-1).indices


def block_mask(blocks, length, prefix, ratio, *, suffix_only=False):
    """Return CANN [B,1,Q,S] bool masks. True always means forbidden."""
    causal, _, blocked = _geometry(blocks.device, length, prefix, ratio)
    batch = blocks.size(0)
    if not blocks.size(1):
        return causal.expand(batch, 1, length, length).contiguous()
    # Start with every completed group blocked. Clear only the top-k groups.
    # The unfinished group remains open up to the query position. Future
    # positions, including the rest of that group, are masked separately.
    table = blocked.expand(batch, -1, -1).clone()
    table.scatter_(-1, blocks, 0)
    later = causal[prefix:].view(1, length - prefix, length // ratio, ratio)
    mask = torch.logical_or(table.unsqueeze(-1), later).view(batch, length - prefix, length)
    if not suffix_only:
        mask = torch.cat((causal[:prefix].expand(batch, -1, -1), mask), dim=1)
    return mask.unsqueeze(1)


def _eager(q, k, v, mask, scale):
    """Retain the BF16 matmul and FP32 softmax of FSDPTurbo for A/B testing."""
    n_rep = q.size(2) // k.size(2)
    q = q.transpose(1, 2)
    k, v = (x.transpose(1, 2).repeat_interleave(n_rep, dim=1) for x in (k, v))
    weights = (q @ k.transpose(2, 3)) * scale
    additive = mask.to(q.dtype) * torch.finfo(q.dtype).min
    weights = (weights + additive).softmax(dim=-1, dtype=torch.float32).to(q.dtype)
    return (weights @ v).transpose(1, 2).contiguous(), weights


class _RetainedAttention(torch.autograd.Function):
    """CANN 2.10 training operator, with the original five-result gradient ABI."""

    @staticmethod
    def forward(ctx, q, k, v, mask, heads, layout, scale, sparse_mode, entry, call):
        import torch_npu

        binding = entry.binding
        metadata = (heads, layout, scale, sparse_mode)
        if entry.replaying:
            record = entry.flash.get(call)
            if record is None or record[0] != metadata:
                raise RuntimeError("Missing or incompatible QSA attention record on replay")
            _, retained, rng = record
            if binding.blocks:
                # The integer groups, immutable geometry and sparse-mode
                # metadata completely determine this replay mask.
                _compare(binding, retained[:3], (q, k, v))
            else:
                _compare(binding, retained[:4], (q, k, v, mask))
            out, maximum, total, softmax = retained[4:]
            binding.fa_replay += 1
        else:
            if call in entry.flash:
                raise RuntimeError("Duplicate attention segment in one QSA checkpoint")
            result = torch_npu.npu_fusion_attention(
                q, k, v, heads, layout, atten_mask=mask, scale=scale, keep_prob=1.0,
                pre_tockens=2147483647, next_tockens=2147483647,
                inner_precise=0, sparse_mode=sparse_mode,
            )
            if len(result) != 7:
                raise RuntimeError("Expected the seven-result training fusion attention ABI")
            out, maximum, total, softmax, seed, offset, numels = result
            if (out.shape != q.shape or out.dtype != q.dtype or not torch.is_tensor(maximum)
                    or not torch.is_tensor(total) or maximum.shape != total.shape
                    or not maximum.numel() or not torch.is_tensor(softmax)):
                raise RuntimeError("Unexpected QSA fusion attention output or softmax metadata")
            rng = (seed, offset, numels)
            retained = entry.retain((q, k, v, None if binding.blocks else mask, out, maximum, total, softmax))
            entry.flash[call] = (metadata, retained, rng)
            binding.fa_forward += 1
        # Saving the same shapes, dtypes and number of tensors in both
        # passes is essential to non-reentrant checkpoint unpack hooks.
        ctx.save_for_backward(q, k, v, mask, out, maximum, total, softmax)
        ctx.fa_spec, ctx.rng, ctx.binding = metadata, rng, binding
        return out

    @staticmethod
    def backward(ctx, grad):
        import torch_npu

        q, k, v, mask, out, maximum, total, softmax = ctx.saved_tensors
        heads, layout, scale, sparse_mode = ctx.fa_spec
        seed, offset, numels = ctx.rng
        dq, dk, dv, _, _ = torch_npu.npu_fusion_attention_grad(
            q, k, v, grad.contiguous(), heads, layout,
            atten_mask=mask, softmax_max=maximum, softmax_sum=total,
            softmax_in=softmax, attention_in=out,
            scale_value=scale, keep_prob=1.0, pre_tockens=2147483647,
            next_tockens=2147483647, inner_precise=0, sparse_mode=sparse_mode,
            seed=seed, offset=offset, numels=numels,
        )
        if any(g.shape != x.shape or g.dtype != x.dtype for g, x in ((dq, q), (dk, k), (dv, v))):
            raise RuntimeError("Unexpected native QSA Q/K/V gradient shape or precision")
        ctx.binding.fa_backward += 1
        return dq, dk, dv, None, None, None, None, None, None, None


def _native(q, k, v, mask, scale, layout, sparse_mode, entry=None, call="full"):
    import torch_npu

    heads = q.size(2)
    if layout == "BNSD":
        q, k, v = (t.transpose(1, 2).contiguous() for t in (q, k, v))
    elif layout == "BSND":
        q, k, v = (t.contiguous() for t in (q, k, v))
    else:
        raise ValueError("qsa_layout must be BNSD or BSND")
    if entry is not None and (entry.binding.mode == "flash"
                              or (entry.binding.mode == "suffix" and call == "suffix")):
        out = _RetainedAttention.apply(q, k, v, mask, heads, layout, scale, sparse_mode, entry, call)
    else:
        # Native GQA. The registered autograd kernel computes dQ, dK and dV.
        out = torch_npu.npu_fusion_attention(
            q, k, v, heads, layout, atten_mask=mask, scale=scale, keep_prob=1.0,
            pre_tockens=2147483647, next_tockens=2147483647,
            inner_precise=0, sparse_mode=sparse_mode,
        )[0]
    return out.transpose(1, 2) if layout == "BNSD" else out


def forward(self, hidden_states, position_embeddings, attention_mask=None, *,
            backend="npu", layout="BNSD"):
    """Drop-in PT computation for modules with the Qwen4MoeTextAttention fields."""
    batch, length, _ = hidden_states.shape
    if attention_mask is not None:
        _check_counts(attention_mask, attention_mask._version, batch, length)
    if self.training and self.attention_dropout:
        raise ValueError("QSA PT requires attention_dropout=0")
    if backend not in ("index", "npu", "npu_split"):
        raise ValueError(f"Unknown QSA backend {backend!r}")
    indexer = self.indexer
    ratio, prefix = indexer.compress_ratio, min(length, indexer.token_budget)
    split = backend == "npu_split" and prefix < length
    binding = getattr(self, "_qsa_cache", None)
    entry, replay = None, False
    if binding is not None:
        scope = _ACTIVE.get()
        if scope is None or not torch.is_grad_enabled() or not self.training:
            raise RuntimeError("QSA cache requires training in a non-reentrant checkpoint with qsa.wrap_context")
        if binding.mode == "suffix" and not split:
            raise RuntimeError("No suffix call exists for this QSA checkpoint")
        if binding.blocks and length // ratio > 32768:
            raise ValueError("QSA group IDs do not fit in int16")
        slot, replay = scope
        source = (hidden_states, *position_embeddings, attention_mask)
        settings = (backend, layout, self.scaling, self.head_dim, ratio, prefix, split,
                    indexer.token_budget, indexer.index_n_heads, indexer.index_kv_heads, indexer.index_head_dim)
        if replay:
            entry = slot.entry
            if entry is None:
                raise RuntimeError("Missing QSA original in this checkpoint")
            selection = entry.restore(self, source, settings)
            mask = (block_mask(selection.long(), length, prefix, ratio, suffix_only=split)
                    if binding.blocks else selection)
        elif slot.entry is not None:
            raise RuntimeError("Duplicate QSA forward within one checkpoint")
    if not replay:
        blocks = selected_blocks(indexer, hidden_states, position_embeddings)
        mask = block_mask(blocks, length, prefix, ratio, suffix_only=split)
        if binding is not None:
            selection = blocks.to(torch.int16) if binding.blocks else mask
            entry = slot.entry = _Entry(self, source, selection, settings)

    dim = self.head_dim
    q, gate = self.q_proj(hidden_states).view(batch, length, -1, 2 * dim).chunk(2, dim=-1)
    # Preserve BNSD RoPE strides on the main path, including the reduction
    # order seen by the gradients of the two RMSNorm weights.
    q = _rope(self.q_norm(q).transpose(1, 2), *position_embeddings, head_axis=1).transpose(1, 2)
    k = self.k_proj(hidden_states).view(batch, length, -1, dim)
    k = _rope(self.k_norm(k).transpose(1, 2), *position_embeddings, head_axis=1).transpose(1, 2)
    v = self.v_proj(hidden_states).view(batch, length, -1, dim)
    weights = None
    if backend == "index":
        out, weights = _eager(q, k, v, mask, self.scaling)
    elif split:
        causal = _geometry(q.device, length, prefix, ratio)[0][:prefix, :prefix].contiguous()
        # CANN sparse mode 3 consumes a fixed 2048-square causal mask.
        first = _native(q[:, :prefix], k[:, :prefix], v[:, :prefix], causal,
                        self.scaling, layout, 3 if prefix == 2048 else 0, entry, "prefix")
        last = _native(q[:, prefix:], k, v, mask, self.scaling, layout, 0, entry, "suffix")
        out = torch.cat((first, last), dim=1)
    else:
        out = _native(q, k, v, mask, self.scaling, layout, 0, entry)
    out = out.reshape(batch, length, -1) * torch.sigmoid(gate.reshape(batch, length, -1))
    result = self.o_proj(out)
    if binding is not None and not replay:
        result.register_hook(binding.on_backward)
    return result, weights


def install(options: dict):
    """Install before constructing/wrapping the model. Does not alter its state dict."""
    from fsdp_turbo.models.qwen.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextAttention

    cls = Qwen4MoeTextAttention
    mode = options.get("qsa", "npu")
    original = getattr(cls, "_rsi_qsa_original", cls.forward)
    if mode in (False, None, "eager", "off"):
        cls.forward = original
        return
    if mode is True:
        mode = "npu"
    layout = options.get("qsa_layout", "BNSD")
    if mode not in ("index", "npu", "npu_split") or layout not in ("BNSD", "BSND"):
        raise ValueError(f"Invalid QSA backend or layout: {mode}, {layout}")

    @wraps(original)
    def patched(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        if (not self.training or cache is not None or kwargs.get("past_key_values") is not None
                or kwargs.get("output_attentions", False)):
            return original(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
        return forward(self, hidden_states, position_embeddings, attention_mask, backend=mode, layout=layout)

    cls._rsi_qsa_original = original
    cls.forward = patched
