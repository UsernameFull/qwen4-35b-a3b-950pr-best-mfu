"""Local EP/VP ownership and a sharded dense AdamW optimizer with FP32 collectives."""
import torch
import torch.distributed as dist
from torch import nn
from weights import kind


class Bucket:
    """Each original matrix is split into equally sized contiguous ranges."""
    def __init__(self, params, rank, world):
        self.params = params
        self.width = world
        self.sizes = [p.numel() // world for p in params]
        self.local = [nn.Parameter(p.detach().view(world, -1)[rank]) for p in params]
        self.size = sum(self.sizes)

    @torch.no_grad()
    def reduce(self):
        if not all(p.grad is not None for p in self.params):
            raise RuntimeError("A dense training parameter has no gradient")
        grads = [p.grad.reshape(self.width, -1) for p in self.params]
        flat = (torch.cat(grads, dim=1) if len(grads) > 1 else grads[0]).float()
        out = torch.empty((1, self.size), dtype=flat.dtype, device=flat.device)
        dist.reduce_scatter_tensor(out, flat)
        out.mul_(1. / self.width)
        pieces = out.to(self.local[0].dtype).flatten().split(self.sizes)
        for p, q, g in zip(self.params, self.local, pieces):
            q.grad = g
            p.grad = None

    @torch.no_grad()
    def publish(self):
        packed = torch.cat([q.detach() for q in self.local])
        recv = packed.new_empty(self.width, self.size)
        dist.all_gather_into_tensor(recv, packed.view(1, -1))
        for p, value in zip(self.params, recv.split(self.sizes, dim=1)):
            p.view(self.width, -1).copy_(value)


class ShardedAdam:
    def __init__(self, model, rank, world, options):
        self.world = world
        self.experts, self.vocab, self.ple_delayed, self.buckets, self.unused = [], [], [], [], []
        bucket_cls = Bucket
        if options.get("flat_dense"):
            from memory import FlatBucket
            bucket_cls = FlatBucket
        dense = []
        n = 0
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if kind(name) == "expert":
                self.experts.append(p)
            elif (kind(name) == "vocab" or
                  (name == "lm_head.weight" and getattr(model.lm_head, "_vocab_parallel", False))):
                if "ngram_embedding._compact_ple_extra." in name:
                    self.ple_delayed.append(p)
                else:
                    self.vocab.append(p)
            elif ".self_attn.indexer." in name:
                # Top-k indices carry no gradient in this PT objective.
                self.unused.append(p)
            else:
                if p.numel() % world:
                    raise RuntimeError(f"Unshardable dense matrix {name}")
                if dense and n+p.numel() > options.get("bucket_elements", 64 << 20):
                    self.buckets.append(bucket_cls(dense, rank, world))
                    dense, n = [], 0
                dense.append(p)
                n += p.numel()
        if dense:
            self.buckets.append(bucket_cls(dense, rank, world))
        self.async_dense = None
        if options.get("async_dense"):
            if not options.get("flat_dense") or options.get("ce_mode") != "vocab":
                raise ValueError("Overlapped dense RS needs flat buckets and a vocabulary-sharded head")
            from memory import AsyncDense
            self.async_dense = AsyncDense(self.buckets, options["async_dense"])
        self.pair = None
        if options.get("pair_reduce_bf16", False) and getattr(model, "grid", None) is None:
            raise ValueError("Pair BF16 reduction requires EP4")
        if getattr(model, "grid", None) is not None:
            if options.get("pair_reduce_bf16", False):
                import schedule
                self.pair = schedule.bf16_shard(model.grid, model.model.language_model.layers)
            else:
                self.pair = model.grid.shard(model.model.language_model.layers)
            assert len(self.experts) == len(self.pair.local)
            self.experts = self.pair.local
        self.trainable = [p for b in self.buckets for p in b.local] + self.experts + self.vocab
        self._active_ple_delayed = set()
        self.adam_fused = options.get("adam_fused", False)
        if self.adam_fused:
            from update import ExpertAdamW
            self.opt = ExpertAdamW(self.trainable, self.experts, block=options.get("adam_block", 2048))
        else:
            self.opt = torch.optim.AdamW(self.trainable, lr=1.e-5, betas=(0.9, 0.999), eps=1.e-8,
                                         weight_decay=0., fused=True, foreach=False)
        self.steps = 0
        self.opt.register_step_post_hook(self._count)
        self.diagnostics = None
        self.dense_pub = None
        if options.get("grad_audit"):
            from runtime import GradientAudit
            self.diagnostics = GradientAudit(model, self, rank, detailed=options["grad_audit"] == "full")

    def _count(self, opt, args, kwargs):
        self.steps += 1

    @torch.no_grad()
    def update(self, events=None):
        assert all(p.grad is None for p in self.unused)
        if self.async_dense is not None:
            self.async_dense.finish()
        else:
            for b in self.buckets:
                b.reduce()
        # Expert gradients include the contributions of all source ranks.
        # PLE divides in the return exchange. Vocabulary-parallel output
        # divides only the owner dW, after the full token reduction.
        if self.pair is None:
            torch._foreach_mul_([p.grad for p in self.experts], 1. / self.world)
        else:
            self.pair.finish_backward()
        if events:
            events.mark("reduce")
        # A later PLE chunk contains only rows first encountered after its
        # boundary. Keep it out of AdamW until it receives a real gradient,
        # then initialize zero moments at the current global update so the
        # bias correction matches all preceding zero-gradient updates.
        for p in self.ple_delayed:
            if p.grad is None or id(p) in self._active_ple_delayed:
                continue
            if len(self.opt.param_groups) != 1:
                raise RuntimeError("Expected one AdamW parameter group for delayed PLE chunks")
            self.opt.param_groups[0]["params"].append(p)
            if self.adam_fused:
                self.opt.native.append(p)
                self.opt._ids = self.opt._ids + (id(p),)
            self.opt.state[p] = {
                "step": torch.tensor(float(self.steps), dtype=torch.float32, device=p.device),
                "exp_avg": torch.zeros_like(p),
                "exp_avg_sq": torch.zeros_like(p),
            }
            self.trainable.append(p)
            self._active_ple_delayed.add(id(p))
        grads = [p.grad for p in self.trainable]
        assert all(g is not None for g in grads)
        components = torch.stack(torch._foreach_norm(grads, 2)).float()
        if self.diagnostics is not None:
            self.diagnostics.observe(components, grads)
        total = components.square().sum()
        dist.all_reduce(total)
        norm = total.sqrt()
        factor = (norm + 1.e-6).reciprocal().clamp_(max=1.)
        if self.adam_fused:
            self.opt.apply_clip(factor)
        else:
            torch._foreach_mul_(grads, factor)
        if events:
            events.mark("clip")
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        if events:
            events.mark("adam")
        if self.dense_pub is not None:
            self.dense_pub.publish(self.steps)
        else:
            for b in self.buckets:
                b.publish()
        if self.pair is not None:
            self.pair.publish()
            assert self.pair.steps == self.steps
        if events:
            events.mark("publish")
        return norm
