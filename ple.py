"""Device PLE row packing for finite, full-parameter Qwen4 PT runs.

Install after owner-sharded checkpoint loading, before constructing AdamW.
The immutable BF16 source keeps every unvisited row. Once a row is used its
authoritative copy lives in a permanent slot. All slots participate in the
same zero-weight-decay AdamW and global clip as dense PLE, including slots
with zero gradient this step. New rows inherit zero moments and the *global*
Adam step because unused slots have received only zero gradients.

One lookup per owner per step, optionally with non-reentrant checkpoint
replay. No future examples or routes are inspected. Model state_dict exports
the full owner shard to CPU. Use expand() to export the corresponding moments
to dense CPU layout. This is a fresh-start optimizer, not a resume loader.
"""
from types import MethodType

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist


class _ReturnRows(torch.autograd.Function):
    """Wait for each variable-size exchange even when checkpoint replay exits early."""

    @staticmethod
    def forward(ctx, values, send, recv, divisor):
        ctx.send, ctx.recv, ctx.divisor = send, recv, divisor
        sorted_rows = values.new_empty(sum(send), values.size(1))
        dist.all_to_all_single(sorted_rows, values.contiguous(), send, recv)
        return sorted_rows

    @staticmethod
    def backward(ctx, grad):
        # Exactly one division before the reverse exchange. This is the VP
        # counterpart of the dense reduce-scatter's gradient averaging.
        incoming = grad.new_empty(sum(ctx.recv), grad.size(1))
        dist.all_to_all_single(incoming, grad.contiguous() / ctx.divisor, ctx.recv, ctx.send)
        return incoming, None, None, None


def capacity(local_rows, rank, offsets, sizes, steps=35, tokens=65536):
    """An n-gram head produces at most one row per token across all ranks."""
    if min(local_rows, steps, tokens) < 1 or rank < 0 or len(offsets) != len(sizes):
        raise ValueError("Invalid owner or PT window")
    start = rank * local_rows
    end = start + local_rows
    bound = 0
    for offset, size in zip(offsets, sizes):
        overlap = max(0, min(end, int(offset) + int(size)) - max(start, int(offset)))
        bound += min(overlap, steps * tokens)
    return min(bound, local_rows)


class Owner:
    def __init__(self, source, slots, rank, world, cache_route):
        self.source = source.detach()
        self.rank = rank
        self.world = world
        self.cache_route = cache_route
        self.cached = None
        self.count = 0
        # CPU maps need ~112 MiB per owner for Qwen4, no device hash table.
        self.slot = np.full(source.size(0), -1, dtype=np.int32)
        self.row = np.empty(slots, dtype=np.int64)
        self.weights = None
        self.chunk_rows = None

    @torch.no_grad()
    def map_rows(self, received):
        # One extra D2H synchronization (~1 MiB of int64 IDs). Keep row
        # addresses int64, the original owner shard exceeds 2**31 elements.
        ids = received.detach().cpu().numpy()
        if ids.size and (ids.min() < 0 or ids.max() >= self.slot.size):
            raise IndexError("PLE row outside this owner shard")
        mapped = self.slot[ids]
        missing = mapped < 0
        if missing.any():
            new = np.unique(ids[missing])
            start = self.count
            end = start + new.size
            if end > self.row.size:
                raise RuntimeError("PLE capacity exceeded. Increase steps or tokens at install.")
            src = torch.from_numpy(new).to(self.source.device, non_blocking=True)
            # Keep each parameter below the NPU backend's int32 element-index
            # boundary while preserving one logical packed row sequence.
            cursor = start
            while cursor < end:
                part = cursor // self.chunk_rows
                base = part * self.chunk_rows
                part_end = min(end, base + self.weights[part].size(0))
                self.weights[part][cursor - base:part_end - base].copy_(
                    F.embedding(src[cursor - start:part_end - start], self.source))
                cursor = part_end
            self.row[start:end] = new
            self.slot[new] = np.arange(start, end, dtype=np.int32)
            mapped[missing] = self.slot[ids[missing]]
            self.count = end
        return torch.from_numpy(mapped.astype(np.int64)).to(self.source.device, non_blocking=True)

    @torch.no_grad()
    def route(self, weight, ids):
        """Keep BF16 duplicate contributions in the original VP receive order."""
        flat = ids.reshape(-1).long()
        if self.world == 1:
            return self.map_rows(flat), None, None, None
        width = self.source.size(0)
        owners = torch.div(flat, width, rounding_mode="floor")
        # Owner keys and this permutation fit FP32, full vocabulary IDs do not.
        if flat.numel() >= 2**24:
            raise ValueError("PLE permutation exceeds exact FP32 range")
        order = torch.argsort(owners.float() if flat.device.type == "npu" else owners)
        local = flat[order] - owners[order] * width
        ranks = torch.arange(self.world, device=flat.device)
        send = (owners[:, None] == ranks).sum(0).long()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send)
        # A single host synchronization supplies both variable split lists.
        send, recv = torch.stack((send, recv)).cpu().tolist()
        if sum(send) != flat.numel():
            raise IndexError("PLE ID outside the global vocabulary")
        incoming = flat.new_empty(sum(recv))
        dist.all_to_all_single(incoming, local, recv, send)
        inverse = torch.argsort(order.float() if flat.device.type == "npu" else order)
        return self.map_rows(incoming), inverse, send, recv

    def lookup(self, table, ids):
        replay = torch._C._current_graph_task_id() != -1
        if replay and self.cache_route:
            # One scalar equality synchronization replaces both metadata
            # exchanges, host routing and ID synchronization during replay.
            if self.cached is None or not torch.equal(self.cached[0], ids):
                raise RuntimeError("Unexpected PLE checkpoint replay or changed inputs")
            route = self.cached[1]
        else:
            route = self.route(table.weight, ids)
            if self.cache_route:
                self.cached = (ids.detach().clone(), route)
        mapped, inverse, send, recv = route
        if len(self.weights) == 1:
            values = F.embedding(mapped, self.weights[0])
        else:
            values = self.weights[0].new_empty((mapped.numel(), table.embedding_dim))
            active = min(len(self.weights), (self.count + self.chunk_rows - 1) // self.chunk_rows)
            for part, weight in enumerate(self.weights[:active]):
                base = part * self.chunk_rows
                mask = (mapped >= base) & (mapped < base + weight.size(0))
                indices = torch.nonzero(mask, as_tuple=False).flatten()
                if indices.numel():
                    rows = mapped.index_select(0, indices) - base
                    values.index_copy_(0, indices, F.embedding(rows, weight))
        if self.world > 1:
            values = _ReturnRows.apply(values, send, recv, table._vp_gradient_divide_factor)
            values = values[inverse]
        return values.view(*ids.shape, table.embedding_dim)


def _forward(table, ids):
    return table._compact_ple.lookup(table, ids)


@torch.no_grad()
def expand(table, tensor=None):
    """Full CPU owner weight, or zero-filled dense layout for a grad/moment."""
    owner = table._compact_ple
    if tensor is None:
        result = owner.source.to("cpu", copy=True)
        weights = owner.weights
    else:
        if isinstance(tensor, (list, tuple)):
            weights = tensor
            if len(weights) != len(owner.weights) or any(
                    a.shape != b.shape for a, b in zip(weights, owner.weights, strict=True)):
                raise ValueError("Expected packed PLE tensors with matching chunk shapes")
            dtype = weights[0].dtype
        else:
            if len(owner.weights) != 1 or tensor.shape != table.weight.shape:
                raise ValueError("Expected a packed PLE tensor matching the installed chunks")
            weights, dtype = [tensor], tensor.dtype
        result = torch.zeros(owner.source.shape, dtype=dtype, device="cpu")
    for part, weight in enumerate(weights):
        start = part * owner.chunk_rows
        count = max(0, min(owner.count - start, weight.size(0)))
        if count:
            rows = torch.from_numpy(owner.row[start:start + count])
            result.index_copy_(0, rows, weight[:count].cpu())
    return result


def _export(table, state, prefix, metadata):
    state[prefix + "weight"] = expand(table)
    extra_prefix = prefix + "_compact_ple_extra."
    for key in tuple(state):
        if key.startswith(extra_prefix):
            del state[key]


@torch.no_grad()
def chunk_rows(embedding_dim, preferred_rows=4_000_000):
    """Keep one active PLE lookup region under the backend int32 offset limit."""
    if (type(embedding_dim) is not int or embedding_dim < 1 or
            type(preferred_rows) is not int or preferred_rows < 1):
        raise ValueError("PLE embedding dimension and preferred rows must be positive integers")
    return min(preferred_rows, max(1, ((1 << 31) - 1) // embedding_dim))


def install(table, rank, world, head_offsets, head_sizes, steps=35, tokens=65536, cache_route=True):
    """Install on the existing local shard. Keep its original parameter name."""
    if (not 0 <= rank < world or table.weight.size(0) * world != table.num_embeddings
            or table.weight.size(1) != table.embedding_dim or not table.weight.requires_grad
            or table.max_norm is not None or table.padding_idx is not None
            or table.sparse or table.scale_grad_by_freq or hasattr(table, "_compact_ple")):
        raise ValueError("Expected a fresh, evenly sharded dense Qwen4 PLE table")
    if world > 1 and (dist.get_rank() != rank or dist.get_world_size() != world):
        raise ValueError("PLE ownership must match the default process group")
    slots = capacity(table.weight.size(0), rank, head_offsets, head_sizes, steps, tokens)
    if slots < 1:
        raise ValueError("Invalid packed PLE size for this finite training window")
    owner = Owner(table.weight, slots, rank, world, cache_route)
    rows_per_chunk = chunk_rows(table.embedding_dim)
    owner.chunk_rows = rows_per_chunk
    sizes = [min(rows_per_chunk, slots - start) for start in range(0, slots, rows_per_chunk)]
    chunks = [nn.Parameter(owner.source.new_zeros(rows, table.embedding_dim)) for rows in sizes]
    table.weight = chunks[0]
    if len(chunks) > 1:
        table.add_module("_compact_ple_extra", nn.ParameterList(chunks[1:]))
    owner.weights = chunks
    table._compact_ple = owner
    table._vp_gradient_divide_factor = float(world)
    table.forward = MethodType(_forward, table)
    table.register_state_dict_post_hook(_export)
    return owner


# Independent gate and convolution precision modes.
"""Independent precision choices for Qwen4 PT. Install after TextPT.prepare.

ple_gate="fp32" or "triton" keeps the normalized key/query product, signed
square root, sigmoid and the gate VJP in FP32. The reference clamp stays
at 1e-6. Inputs, output and trainable parameters stay BF16.
ple_conv="fp32" is a separate diagnostic for the depthwise convolution.
ple_conv="bwd" or "triton" preserves its BF16 forward and uses an FP32
four-tap adjoint. The latter fuses dX and thread-private contributions to dW.
embed_accum="fp32" accumulates repeated input-token gradients in FP32
before filling the existing dense BF16 gradient layout. The PLE table and
its vocabulary-parallel gradient averaging are untouched.
"""
from functools import lru_cache
import math
from types import MethodType

import torch
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    triton = None


if triton is not None:

    @triton.jit
    def _gate_forward(K, Q, V, Y, A, DENOM, rows, scale, D: tl.constexpr):
        col = tl.arange(0, D)
        for row in range(tl.program_id(0), rows, tl.num_programs(0)):
            off = row * D + col
            key = tl.load(K + off).to(tl.float32)
            query = tl.load(Q + off).to(tl.float32)
            z = tl.sum(key * query, axis=0) / scale
            mag = tl.abs(z)
            root = tl.sqrt(tl.where(mag < 1.e-6, 1.e-6, mag))
            sign = tl.where(z > 0., 1., tl.where(z < 0., -1., 0.))
            gate = tl.sigmoid(sign * root)
            # sign' is zero. sign(z) * abs'(z) is one outside the
            # clamped interval. clamp_min includes equality in its VJP.
            denom = tl.where(mag < 1.e-6, -1., 2. * root)
            tl.store(A + row, gate)
            tl.store(DENOM + row, denom)
            v = tl.load(V + (row // 4) * D + col).to(tl.float32)
            tl.store(Y + off, tl.cast(v * gate, tl.bfloat16, fp_downcast_rounding="rtne"))

    @triton.jit
    def _gate_backward(K, Q, V, DY, A, DENOM, DK, DQ, DV, tokens, scale, D: tl.constexpr):
        col = tl.arange(0, D)
        for token in range(tl.program_id(0), tokens, tl.num_programs(0)):
            v = tl.load(V + token * D + col).to(tl.float32)
            dv = tl.zeros((D,), tl.float32)
            for stream in range(4):
                row = token * 4 + stream
                off = row * D + col
                gate = tl.load(A + row)
                denom = tl.load(DENOM + row)
                dy = tl.load(DY + off).to(tl.float32)
                dv += dy * gate
                da = tl.sum(dy * v, axis=0)
                dz = da * (1. - gate) * gate
                coeff = tl.where(denom < 0., 0., (dz / denom) / scale)
                key = tl.load(K + off).to(tl.float32)
                query = tl.load(Q + off).to(tl.float32)
                tl.store(DK + off, tl.cast(query * coeff, tl.bfloat16, fp_downcast_rounding="rtne"))
                tl.store(DQ + off, tl.cast(key * coeff, tl.bfloat16, fp_downcast_rounding="rtne"))
            tl.store(DV + token * D + col, tl.cast(dv, tl.bfloat16, fp_downcast_rounding="rtne"))

    @triton.jit
    def _conv_vjp(X, W, G, DX, PART, length, D: tl.constexpr, C: tl.constexpr,
                  T: tl.constexpr, PARTS: tl.constexpr):
        pid = tl.program_id(0)
        block = pid // (D // C)
        batch = block // PARTS
        part = block % PARTS
        col = (pid % (D // C)) * C + tl.arange(0, C)
        w0 = tl.load(W + col).to(tl.float32)
        w1 = tl.load(W + D + col).to(tl.float32)
        w2 = tl.load(W + 2 * D + col).to(tl.float32)
        w3 = tl.load(W + 3 * D + col).to(tl.float32)
        dw0 = tl.zeros((C,), dtype=tl.float32)
        dw1 = tl.zeros((C,), dtype=tl.float32)
        dw2 = tl.zeros((C,), dtype=tl.float32)
        dw3 = tl.zeros((C,), dtype=tl.float32)
        tiles = (length + T - 1) // T
        begin = (tiles * part // PARTS) * T
        end = (tiles * (part + 1) // PARTS) * T
        for start in range(begin, end, T):
            t = start + tl.arange(0, T)
            off = (batch * length + t)[:, None] * D + col[None, :]
            live = t[:, None] < length
            x = tl.load(X + off, live, other=0.).to(tl.float32)
            # One input contributes to four outputs in the same batch.
            # The tap offsets in PLE are 9, 6, 3, 0 (dilation=3).
            g0 = tl.load(G + off + 9 * D, (t + 9 < length)[:, None], other=0.).to(tl.float32)
            g1 = tl.load(G + off + 6 * D, (t + 6 < length)[:, None], other=0.).to(tl.float32)
            g2 = tl.load(G + off + 3 * D, (t + 3 < length)[:, None], other=0.).to(tl.float32)
            g3 = tl.load(G + off, live, other=0.).to(tl.float32)
            dx = g0 * w0[None, :] + g1 * w1[None, :]
            dx += g2 * w2[None, :]
            dx += g3 * w3[None, :]
            dw0 += tl.sum(x * g0, axis=0)
            dw1 += tl.sum(x * g1, axis=0)
            dw2 += tl.sum(x * g2, axis=0)
            dw3 += tl.sum(x * g3, axis=0)
            tl.store(DX + off, tl.cast(dx, tl.bfloat16, fp_downcast_rounding="rtne"), live)
        dst = block * 4 * D + col
        tl.store(PART + dst, dw0)
        tl.store(PART + dst + D, dw1)
        tl.store(PART + dst + 2 * D, dw2)
        tl.store(PART + dst + 3 * D, dw3)


@lru_cache(maxsize=8)
def _cores(device):
    if triton is None or device.type not in ("npu", "privateuseone"):
        raise RuntimeError("PLE Triton operators require triton-ascend and NPU tensors")
    cores = int(triton.runtime.driver.active.utils.get_device_properties(device.index)["num_vectorcore"])
    if cores < 1:
        raise RuntimeError("Missing Ascend vector cores")
    return cores


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, q, v, mode):
        if (k.shape != q.shape or k.shape[:-2] != v.shape[:-1] or k.shape[-2:] != (4, v.size(-1))
                or not all(t.dtype == torch.bfloat16 and t.device == k.device for t in (k, q, v))
                or k.numel() >= 2**31 or not k.numel()):
            raise ValueError("Expected matching BF16 four-stream key, query and shared value")
        k, q, v = k.contiguous(), q.contiguous(), v.contiguous()
        d = k.size(-1)
        out = torch.empty_like(k)
        gate = k.new_empty((*k.shape[:-1], 1), dtype=torch.float32)
        denom = torch.empty_like(gate)
        scale = math.sqrt(d)
        if mode == "triton":
            if d > 2048 or d & (d - 1):
                raise ValueError("Expected power-of-two PLE width up to 2048")
            rows = gate.numel()
            _gate_forward[(min(rows, _cores(k.device)),)](
                k, q, v, out, gate, denom, rows, scale, d, multibuffer=False)
        elif mode == "fp32":
            # Process one stream at a time. Save the original BF16 vectors
            # and two FP32 scalars per gate for non-reentrant checkpointing.
            for i in range(4):
                z = (k[..., i, :].float() * q[..., i, :].float()).sum(-1, keepdim=True) / scale
                root = z.abs().clamp_min(1.e-6).sqrt()
                a = torch.sigmoid(root * z.sign())
                gate[..., i, :] = a
                denom[..., i, :] = torch.where(z.abs() < 1.e-6, -1., 2. * root)
                out[..., i, :] = v.float() * a
        else:
            raise ValueError("Unknown PLE gate backend")
        ctx.mode = mode
        ctx.save_for_backward(k, q, v, gate, denom)
        return out

    @staticmethod
    def backward(ctx, dy):
        k, q, v, gate, denom = ctx.saved_tensors
        scale = math.sqrt(k.size(-1))
        dk, dq = torch.empty_like(k), torch.empty_like(q)
        if ctx.mode == "triton":
            dv = torch.empty_like(v)
            tokens = gate.numel() // 4
            _gate_backward[(min(tokens, _cores(k.device)),)](
                k, q, v, dy.contiguous(), gate, denom, dk, dq, dv, tokens, scale,
                k.size(-1), multibuffer=False)
        else:
            dv = torch.zeros_like(v, dtype=torch.float32)
            for i in range(4):
                g = dy[..., i, :].float()
                da = (g * v.float()).sum(-1, keepdim=True)
                # Match eager autograd order. Folding the derivative into
                # one multiplier can move BF16 results across a rounding tie.
                a = gate[..., i, :]
                dz = torch.ops.aten.sigmoid_backward.default(da, a)
                divisor = denom[..., i, :]
                coeff = torch.where(divisor < 0., 0., (dz / divisor) / scale)
                dq[..., i, :] = k[..., i, :].float() * coeff
                dk[..., i, :] = q[..., i, :].float() * coeff
                dv.add_(g * gate[..., i, :])
            dv = dv.to(v.dtype)
        return dk, dq, dv, None


class _TokenLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids, weight, padding_idx):
        if weight.dtype != torch.bfloat16 or weight.ndim != 2:
            raise ValueError("Expected a dense BF16 input embedding")
        ctx.rows = weight.size(0)
        ctx.padding_idx = padding_idx
        ctx.save_for_backward(ids)
        return F.embedding(ids, weight, padding_idx=padding_idx)

    @staticmethod
    def backward(ctx, grad):
        ids, = ctx.saved_tensors
        d = grad.size(-1)
        flat = ids.reshape(-1).long()
        result = grad.new_zeros(ctx.rows, d)
        if flat.numel():
            unique, inv = torch.unique(flat, sorted=True, return_inverse=True)
            compact = grad.new_zeros(unique.numel(), d, dtype=torch.float32)
            compact.index_add_(0, inv, grad.reshape(-1, d).float())
            result.index_copy_(0, unique, compact.to(grad.dtype))
            if ctx.padding_idx is not None:
                result[ctx.padding_idx].zero_()
        return None, result, None


def _lookup(table, ids):
    return _TokenLookup.apply(ids, table.weight, table.padding_idx)


def _gate_ple(self, hidden_states, input_ids, cache, conv_mask=None, **kwargs):
    # Match the full-sequence PT call. Keep HF cache and padding support.
    if cache is not None or conv_mask is not None:
        return self._saved_ple_forward(hidden_states, input_ids, cache, conv_mask=conv_mask, **kwargs)
    emb = self.ple_embedding(input_ids, cache, **kwargs)
    shape = (self.hc_count, self.hidden_size)
    k = self.norm_key(self.key_proj(emb)).unflatten(-1, shape)
    v = self.value_proj(emb)
    q = self.norm_query(hidden_states).unflatten(-1, shape)
    gated = _Gate.apply(k, q, v, self._gate_backend).flatten(-2)
    return gated + self._short_conv(self.norm_conv(gated), cache, **kwargs)


class _Causal4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, mode):
        if (x.ndim != 3 or x.dtype != torch.bfloat16 or x.numel() >= 2**31
                or weight.shape != (x.size(2), 1, 4) or weight.dtype != x.dtype):
            raise ValueError("PLE adjoint requires BF16 BTD input and D x 1 x 4 filters")
        # Preserve the exact grouped BF16 convolution geometry and SiLU VJP.
        ctx.mode = mode
        ctx.save_for_backward(x, weight)
        return F.conv1d(x.transpose(1, 2), weight, groups=x.size(2), padding=9,
                        dilation=3)[:, :, :x.size(1)]

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        batch, length, width = x.shape
        g = grad.transpose(1, 2)
        if ctx.mode == "triton":
            if width % 128:
                raise ValueError("PLE Triton adjoint expects a multiple of 128 channels")
            parts = 4
            w = weight.squeeze(1).t().contiguous()
            dx = torch.empty_like(x, memory_format=torch.contiguous_format)
            partial = x.new_empty((batch * parts, 4, width), dtype=torch.float32)
            _conv_vjp[(batch * parts * (width // 128),)](
                x.contiguous(), w, g.contiguous(), dx, partial, length, width, 128, 16, parts,
                multibuffer=False)
            dw = partial.sum(0).t().unsqueeze(1).contiguous()
        else:
            dx = torch.zeros_like(x, dtype=torch.float32)
            dw = torch.zeros_like(weight, dtype=torch.float32)
            for tap, shift in enumerate((9, 6, 3, 0)):
                stop = length - shift
                if stop > 0:
                    go = g[:, shift:].float()
                    dx[:, :stop].add_(go * weight[:, 0, tap].float())
                    dw[:, 0, tap] = (go * x[:, :stop].float()).sum((0, 1))
        return dx.to(x.dtype), dw.to(weight.dtype), None


def _conv_fp32(self, hidden_states, cache, **kwargs):
    if cache is not None or kwargs.get("seq_idx") is not None:
        return self._saved_ple_conv(hidden_states, cache, **kwargs)
    c = self.conv1d
    if self._conv_backend != "fp32":
        raw = _Causal4.apply(hidden_states, c.weight, self._conv_backend)
        return F.silu(raw).transpose(1, 2)
    raw = F.conv1d(hidden_states.transpose(1, 2).float(), c.weight.float(),
                   padding=(c.kernel_size[0] - 1) * c.dilation[0],
                   groups=c.groups, dilation=c.dilation[0])
    # Preserve the original BF16 conversion before SiLU and residual add.
    return F.silu(raw[:, :, :hidden_states.size(1)].to(hidden_states.dtype)).transpose(1, 2)


def install_precision(model, options):
    """Patch only this model instance. No parameter, hook or optimizer replacement."""
    gate = options.get("ple_gate", "off")
    conv = options.get("ple_conv", "off")
    token = options.get("embed_accum", "off")
    if (gate not in ("off", "fp32", "triton") or conv not in ("off", "fp32", "bwd", "triton")
            or token not in ("off", "fp32")):
        raise ValueError("Unsupported PLE or token embedding mode")
    stack = model.model.language_model
    if getattr(stack, "_ple_precision", None) is not None:
        raise RuntimeError("Install PLE precision once, before constructing the optimizer")
    selected = [(i, layer.ple) for i, layer in enumerate(stack.layers) if layer.ple is not None]
    if gate != "off" or conv != "off":
        if len(selected) != 1:
            raise ValueError("Expected exactly one configured PLE layer")
        index, ple = selected[0]
        c = ple.conv1d
        if (ple.hc_count != 4 or c.groups != 4 * ple.hidden_size or c.bias is not None or
                c.kernel_size != (4,) or c.dilation != (3,) or c.stride != (1,)):
            raise ValueError("Expected four PLE streams and causal four-tap convolution at dilation 3")
        if gate == "triton" or conv == "triton":
            _cores(ple.key_proj.weight.device)
    if token != "off":
        table = stack.embed_tokens
        if (table.sparse or table.scale_grad_by_freq or table.max_norm is not None or
                table.weight.dtype != torch.bfloat16 or table.num_embeddings != table.weight.size(0)
                or not table.weight.requires_grad):
            raise ValueError("Expected a dense trainable BF16 token table")
        table.forward = MethodType(_lookup, table)
    if gate != "off":
        ple._saved_ple_forward = ple.forward
        ple._gate_backend = gate
        ple.forward = MethodType(_gate_ple, ple)
    if conv != "off":
        ple._conv_backend = conv
        ple._saved_ple_conv = ple._short_conv
        ple._short_conv = MethodType(_conv_fp32, ple)
    stack._ple_precision = dict(ple_layers=[i for i, _ in selected], ple_gate=gate,
                                ple_conv=conv, embed_accum=token)
    return dict(stack._ple_precision)
