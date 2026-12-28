"""Text pretraining graph. No generation cache, vision inputs or inference wrappers."""
from types import MethodType

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import checkpoint
from accelerate import init_empty_weights
from transformers import AutoConfig
from fsdp_turbo.models.qwen.qwen4_moe import modeling_qwen4_moe as q4
from fsdp_turbo.distributed.vocab_parallel.vp_dispatcher import vocab_parallel_embedding_forward
from fsdp_turbo.distributed.expert_parallel.dispatcher import all2all_experts_forward_fn
from fsdp_turbo.distributed.expert_parallel.utils import DISPATCH_SPLIT_POLICY_ATTR, DispatchSplitPolicy
import weights


def expert_forward(self, x, indices, prob):
    return all2all_experts_forward_fn(x, indices, prob, (self.gate_up_proj, self.down_proj),
                                     self.num_experts, self.local_ids, self._dispatch_group,
                                     fused=True, expert_module=self)


def vocab_forward(self, ids):
    return vocab_parallel_embedding_forward(self, ids, dist.group.WORLD)


class TextStack(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(q4.Qwen4MoeTextDecoderLayer(config, i)
                                    for i in range(config.num_hidden_layers))
        self.rotary_emb = q4.Qwen4MoeTextRotaryEmbedding(config)
        self.hyper_connection_mixer = q4.Qwen4MoeTextGatedResidual(config, use_combine=False)


class TextPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = TextStack(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.config = config

    def prepare(self, options, device, world):
        self.options = options
        stack = self.model.language_model
        self._dispatch_group = self.grid.group if self.grid is not None else dist.group.WORLD
        ep_size = dist.get_world_size(self._dispatch_group)
        local_ids = torch.arange(self.config.num_experts, dtype=torch.int32, device=device) % (self.config.num_experts // ep_size)
        policy = DispatchSplitPolicy(enabled=options.get("reuse_splits", True), cache_cap=1)
        for block in stack.layers:
            experts = block.mlp.experts
            experts.local_ids = local_ids
            experts._dispatch_group = self._dispatch_group
            setattr(experts, DISPATCH_SPLIT_POLICY_ATTR, policy)
            experts.forward = MethodType(expert_forward, experts)
            if block.ple is not None:
                ng = block.ple.ple_embedding
                table = ng.ngram_embedding
                if options.get("ple_compact"):
                    import ple
                    ple.install(table, dist.get_rank(), world, ng.head_offsets, ng.head_vocab_sizes,
                                steps=int(options.get("train_steps", 35)),
                                cache_route=options.get("ple_cache", True))
                else:
                    table._vp_output_dtype = None
                    table._vp_gradient_divide_factor = float(world)
                    table.forward = MethodType(vocab_forward, table)
        if options.get("ple_compact"):
            assert sum(hasattr(m, "_compact_ple") for m in stack.modules()) == 1
        # The frozen inputs have no padding. Every row sees a distinct causal sequence.
        self.mask = torch.arange(4097, dtype=torch.long, device=device).expand(2, -1).contiguous()
        pos = self.mask[:, :-1].unsqueeze(0).expand(3, -1, -1)
        with torch.no_grad():
            self.angles = stack.rotary_emb(stack.embed_tokens.weight, pos)

    def forward(self, ids):
        if ids.shape != (2, 4096):
            raise ValueError("This PT layout requires two independent 4096-token samples per rank")
        stack = self.model.language_model
        x = stack.embed_tokens(ids).repeat(1, 1, self.config.hc_count)
        checkpoint_args = {}
        if self.options.get("ep") == "gather":
            import collective
            checkpoint_args["context_fn"] = collective.context
        elif self.options.get("ep", "off") != "off":
            import ep
            checkpoint_args["context_fn"] = ep.route_context
        if hasattr(self, "_gdn_bindings"):
            import gdn
            checkpoint_args["context_fn"] = gdn.wrap_context(checkpoint_args.get("context_fn"))
        if hasattr(self, "_qsa_bindings"):
            import qsa
            checkpoint_args["context_fn"] = qsa.wrap_context(checkpoint_args.get("context_fn"))
        for idx, block in enumerate(stack.layers):
            args=checkpoint_args
            if hasattr(self,"_hc_bindings"):
                import norm
                args=norm.hc_checkpoint_args(block,x,checkpoint_args)
            x = checkpoint(block, x, position_embeddings=self.angles, attention_mask=self.mask,
                           ple_input_ids=ids, conv_mask=None, cache=None, use_reentrant=False,
                           preserve_rng_state=False, **args)
        return stack.hyper_connection_mixer(x)


def build(path, rank, world, device, options):
    import gdn
    import qsa
    gdn.install(options)
    if options.get("gdn_conv_split", "off") not in ("off", "triton"):
        raise ValueError("Invalid GDN convolution postprocessing setting")
    if (options.get("gdn_conv_split", "off") == "triton" or
            any(k.startswith("gdn_conv4") or k in ("gdn_ascendc","gdn_aiv_rows") for k in options)):
        import linear
        linear.install(gdn, options)
    qsa.install(options)
    if any(k.startswith("hc_") for k in options):
        import norm
        norm.install(options)
    cfg = AutoConfig.from_pretrained(str(path), local_files_only=True,
                                     _attn_implementation="eager").text_config
    cfg._attn_implementation = "eager"
    assert cfg.num_hidden_layers == 40 and cfg.num_experts == 256 and cfg.num_experts_per_tok == 8
    assert cfg.attention_dropout == 0 and not cfg.tie_word_embeddings and cfg.hc_count == 4
    with init_empty_weights():
        model = TextPT(cfg).to(dtype=torch.bfloat16)
    model.grid = None
    ep_size = options.get("ep_size", 8)
    if ep_size == 4:
        import mesh
        model.grid = mesh.EP4(rank, world, depth=options.get("pair_depth", 2))
    elif ep_size != world:
        raise ValueError("Supported expert widths: 4 or 8")
    counts = weights.load(model, path, rank, world, device, options.get("ce_mode") == "vocab",
                          model.grid, pinned_mib=options.get("pinned_mib", 0))
    assert counts["vocab"] * world == 20480458752 and counts["expert"] * ep_size == 32212254720
    model.prepare(options, device, world)
    gdn.bind_cache(model, options)
    qsa.bind_cache(model, options)
    if options.get("hc_replay"):
        if norm.bind_hc_cache(model,options)!=39:
            raise RuntimeError("Expected all 39 attention boundaries without PLE")
    if any(k in options for k in ("ple_gate","ple_conv","embed_accum")):
        import ple
        ple.install_precision(model, options)
    if options.get("gdn_norm", "eager") != "eager":
        import ops
        bound = ops.install(model, options)
        if bound != 30:
            raise RuntimeError("Expected all 30 GDN gate modules")
    if options.get("ep") == "gather":
        import collective
        if "ep_layers" in options or "ep_save" in options:
            raise ValueError("Use collective_cache_layers with the gather path")
        installed = collective.install(model, options)
        assert installed == cfg.num_hidden_layers
    elif options.get("ep", "off") != "off":
        import ep
        n = ep.install(model, options)
        assert n == len(options.get("ep_layers", range(cfg.num_hidden_layers)))
    if options.get("lowp"):
        import lowp
        names = lowp.apply(model, options)
        if rank == 0:
            print("MXFP8", names, flush=True)
    return model.train()
