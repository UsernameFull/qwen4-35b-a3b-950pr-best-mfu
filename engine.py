"""Qwen4 PT execution for one HCCL rank."""
import gc
import json
import random
import time
import numpy as np
import torch
import torch.distributed as dist

from loss import language_loss_backward
from model import build
from optimizer import ShardedAdam
from profile_step import PhaseEvents


def train(options, req, batches, meter, checkpoint, dest):
    rank, world = req["rank"], req["world_size"]
    assert world == 8 and rank == torch.npu.current_device()
    device = torch.device("npu", rank)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.npu.manual_seed_all(42)
    guard = None
    if options.get("device_guard"):
        from runtime import DeviceGuard
        guard = DeviceGuard()
    t0 = time.perf_counter()
    asc=options.get("hc_ascendc","off")
    gdn_asc=options.get("gdn_ascendc","off")
    use_split=options.get("hc_norm")=="ascendc_split"
    use_rms=options.get("hc_norm")=="ascendc" or use_split
    use_asc=asc!="off" or gdn_asc!="off" or use_rms
    if use_asc:
        import native as kernels
        if rank==0:
            kernels.build(dest/"aiv")
        dist.barrier()
        kernels.load(dest/"aiv")
        if guard is not None:
            guard.check()
    options = dict(options, train_steps=len(batches))
    model = build(checkpoint, rank, world, device, options)
    adam = ShardedAdam(model, rank, world, options)
    flush = (5 + options.get("profile_active", 2),) if options.get("profile") else ()
    if options.get("ep_prefetch"):
        import schedule
        adam.pair = schedule.staged(adam.pair, model.model.language_model.layers, len(batches),
                                    lookahead=options["ep_prefetch"], extra_flush=flush,
                                    transport=options.get("pair_transport","gather"))
    elif options.get("pair_early") or "pair_transport" in options:
        raise ValueError("Pair publication options require staged EP4")
    if options.get("dense_prefetch"):
        from memory import DensePrefetch
        adam.dense_pub = DensePrefetch(model, adam, len(batches),
                                       lookahead=options["dense_prefetch"], extra_flush=flush)
    if guard is not None:
        guard.attach(model)
    gc.collect()
    torch.npu.empty_cache()
    if rank == 0:
        print("INITIALIZED", options, time.perf_counter()-t0, flush=True)
    profiler = None
    if options.get("profile"):
        if len(batches) != 8:
            raise ValueError("The diagnostic capture requires the dedicated eight-step RSI profile lease")
        from profile_step import AscendCapture
        profiler = AscendCapture(dest / f"profile-{rank}", rank, options)
    iterator = iter(batches)
    collections = None
    if options.get("gc_policy"):
        from runtime import HostCollections
        collections = HostCollections(options["gc_policy"])
    for step in range(1, len(batches)+1):
        if collections is not None:
            collections.step = step
        events = (PhaseEvents(model, dest / "stage-times.json")
                  if step == 2 and rank == 0 and options.get("events", True) else None)
        meter.begin()
        if options.get("pair_early"):
            adam.pair.start(step)
        if adam.dense_pub is not None:
            adam.dense_pub.start(step)
        batch = next(iterator)
        ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        hidden = model(ids)
        if events:
            events.mark("forward")
        loss, dh = language_loss_backward(hidden, model.lm_head, labels, options.get("ce_tile", 1024),
                                          options.get("ce_mode", "torch"), options.get("ce_kernel"),
                                          options.get("ce_rows", 4), options.get("ce_cols", 1024))
        if events:
            events.mark("head_and_ce")
        if guard is not None:
            guard.check()
        hidden.backward(dh)
        if hasattr(model,"_hc_bindings"):
            import norm as hc_norm
            hc_stats=hc_norm.verify_hc_cache(model)
            if (hc_stats["steps"]!=step or hc_stats["mix_vjp"]!=step*39
                    or hc_stats["down_vjp"]!=step*39 or hc_stats["peak_bytes"]!=39*8192*260*2):
                raise RuntimeError("Incomplete HC projection replay or gradient")
        if use_asc:
            if kernels.HC_VJP_CALLS!=step*80*int(use_split):
                raise RuntimeError(f"HC adjoint launch mismatch {kernels.HC_VJP_CALLS} at {step}")
            if kernels.RMS_CALLS!=step*160*int(use_rms):
                raise RuntimeError(f"Residual RMSNorm launch mismatch {kernels.RMS_CALLS} at {step}")
            if (kernels.CALLS!=step*160*int(asc in ("inject","both")) or
                    kernels.MIX_CALLS!=step*161*int(asc in ("mix","both"))):
                raise RuntimeError(f"HC launch mismatch {kernels.CALLS}, {kernels.MIX_CALLS} at {step}")
            if (kernels.FWD_CALLS!=step*60*int(gdn_asc in ("full","fused")) or
                    kernels.CONV_CALLS!=step*30*int(gdn_asc in ("grad","full")) or
                    kernels.FUSED_CALLS!=step*30*int(gdn_asc=="fused")):
                raise RuntimeError(f"Incomplete GDN convolution forward or gradient at {step}")
        if hasattr(model,"_qsa_bindings"):
            import qsa
            selection=qsa.verify_cache(model)
            multiplier=2 if options.get("qsa")=="npu_split" and options["qsa_cache"]=="flash" else 1
            if (selection["steps"]!=step or selection["backward"]!=step*len(selection["layers"])
                    or selection["fa_backward"]!=step*len(selection["flash_layers"])*multiplier):
                raise RuntimeError("QSA checkpoint or FlashAttention coverage mismatch")
        if hasattr(model, "_gdn_bindings"):
            import gdn
            cache = gdn.verify_cache(model)
            if cache["steps"] != step or cache["backward"] != step*len(cache["layers"]):
                raise RuntimeError("GDN backward coverage mismatch")
        if options.get("ep") == "gather":
            import collective
            routes = collective.verify(model)
            assert routes["forward"] == routes["replay"] == step * 40
        elif options.get("ep", "off") != "off":
            import ep
            routes = ep.verify(model)
            assert routes["forwards"] == step * len(options.get("ep_layers", range(40)))
        if events:
            events.mark("backward")
        del hidden, dh
        dist.all_reduce(loss)
        loss.mul_(1. / world)
        if guard is not None:
            guard.check()
        norm = adam.update(events)
        if collections is not None:
            collections.after_update()
        meter.end(step, loss.item(), norm.item(), adam.steps, adam.opt.param_groups[0]["lr"])
        if events:
            events.finish()
        if profiler:
            profiler.step()
    if guard is not None:
        dist.barrier()
        guard.finish(dest / f"sharing-{rank}.json",wait_after_ns=time.monotonic_ns())
        dist.barrier()
    if use_asc:
        (dest/f"aiv-{rank}.json").write_text(json.dumps(dict(
            inject=kernels.CALLS,mix=kernels.MIX_CALLS,hc_rms=kernels.RMS_CALLS,hc_vjp=kernels.HC_VJP_CALLS,
            conv_forward=kernels.FWD_CALLS,
            conv_grad=kernels.CONV_CALLS,conv_fused=kernels.FUSED_CALLS,**kernels.LOADED)))
    if hasattr(model,"_hc_bindings"):
        (dest/f"hc-replay-{rank}.json").write_text(json.dumps(hc_stats))
    if hasattr(model,"_qsa_bindings"):
        (dest/f"qsa-{rank}.json").write_text(json.dumps(selection))
    if collections is not None:
        collections.save(dest / f"gc-{rank}.json")
    if hasattr(model, "_gdn_bindings"):
        (dest / f"chunk-{rank}.json").write_text(json.dumps(cache))
    if adam.diagnostics is not None:
        adam.diagnostics.save(dest / f"grad-{rank}.json", adam.steps)
    if adam.dense_pub is not None:
        (dest / f"dense-publish-{rank}.json").write_text(json.dumps(adam.dense_pub.audit()))
    if options.get("ep_prefetch"):
        (dest / f"publish-{rank}.json").write_text(json.dumps(adam.pair.audit()))
    if options.get("adam_fused"):
        if adam.opt._iteration != adam.steps or len(adam.opt.large) != len(adam.experts):
            raise RuntimeError("Expert AdamW kernel coverage mismatch")
        (dest / f"updates-{rank}.json").write_text(json.dumps(dict(
            steps=adam.steps, fused_shards=len(adam.opt.large), native_shards=len(adam.opt.native))))
    if options.get("ep", "off") != "off":
        (dest / f"routes-{rank}.json").write_text(json.dumps(routes))
    if options.get("ple_compact"):
        owner, = [m._compact_ple for m in model.modules() if hasattr(m, "_compact_ple")]
        assert 0 < owner.count <= len(owner.row)
        print("PLE_COMPACT", rank, owner.count, len(owner.row), flush=True)
        (dest / f"ple-{rank}.json").write_text(json.dumps(dict(
            used=owner.count, capacity=len(owner.row), full_rows=len(owner.slot))))
    if options.get("lowp"):
        import lowp
        result = lowp.audit(model)
        (dest / f"lowp-{rank}.json").write_text(json.dumps(result))
    return {"trace": profiler.finish()} if profiler else {}
