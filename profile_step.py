"""Optional timing events for the second warm-up update only."""
import json
from collections import defaultdict
from pathlib import Path
import torch


class PhaseEvents:
    def __init__(self, model, path):
        self.events = []
        self.handles = []
        self.path = Path(path)
        self.model = model
        for i, block in enumerate(model.model.language_model.layers):
            for key, op in [
                ("gdn", getattr(block, "linear_attn", None)),
                ("qsa", getattr(block, "self_attn", None)),
                ("ple", block.ple), ("moe", block.mlp),
                ("ep", block.mlp.experts), ("router", block.mlp.gate),
                ("hc_attn", block.attn_hyper_connection),
                ("hc_mlp", block.mlp_hyper_connection),
            ]:
                if op is not None:
                    self.instrument(op, i, key)
        self.mark("start")

    def mark(self, name):
        e = torch.npu.Event(enable_timing=True)
        e.record()
        self.events.append((name, e))

    def instrument(self, mod, i, key):
        def enter(module, args):
            self.mark(("replay" if torch._C._current_graph_task_id() != -1 else "fwd", key, i, "enter"))
        def leave(module, args, result):
            self.mark(("replay" if torch._C._current_graph_task_id() != -1 else "fwd", key, i, "leave"))
        self.handles.append(mod.register_forward_pre_hook(enter))
        self.handles.append(mod.register_forward_hook(leave))

    def finish(self):
        for handle in self.handles:
            handle.remove()
        torch.npu.synchronize()
        start = self.events[0][1]
        phases, durations, opened = {}, defaultdict(list), {}
        previous = 0.
        for name, event in self.events:
            elapsed = float(start.elapsed_time(event))
            if isinstance(name, str):
                phases[name] = elapsed - previous
                previous = elapsed
                continue
            step, key, idx, pos = name
            if pos == "enter":
                opened[(step, key, idx)] = elapsed
            else:
                begin = opened.pop((step, key, idx))
                durations[step+"."+key].append([idx, elapsed - begin])
        doc = dict(unit="ms", update=2, phases=phases, inclusive=durations,
                   inclusive_total={k: sum(ms for _, ms in pairs) for k, pairs in durations.items()})
        self.path.write_text(json.dumps(doc, indent=2))
        print("WARMUP_TIMINGS", phases, doc["inclusive_total"], flush=True)


class AscendCapture:
    """Device diagnostic. Only the dedicated RSI profile lease enables this path."""

    def __init__(self, path, rank, options):
        from torch_npu import profiler as p
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.active = options.get("profile_active", 2)
        if self.active not in (1, 2):
            raise ValueError("Dedicated diagnostic supports one or two measured profile steps")
        metrics = p.AiCMetrics.PipeUtilization if options.get("pmu", False) else p.AiCMetrics.AiCoreNone
        self.capture = p.profile(
            activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
            schedule=p.schedule(wait=4, warmup=1, active=self.active, repeat=1),
            on_trace_ready=p.tensorboard_trace_handler(
                str(self.path), worker_name=f"rank{rank}", analyse_flag=True, async_mode=False),
            record_shapes=options.get("record_shapes", False),
            with_stack=False,
            profile_memory=False,
            experimental_config=p._ExperimentalConfig(
                profiler_level=p.ProfilerLevel.Level1, aic_metrics=metrics,
                data_simplification=False, export_type=p.ExportType.Text))
        self.capture.start()

    def step(self):
        self.capture.step()

    def finish(self):
        self.capture.stop()
        traces = list(self.path.rglob("step_trace_time.csv"))
        preferred = [p for p in traces if p.parent.name == "ASCEND_PROFILER_OUTPUT"]
        if len(preferred or traces) != 1:
            raise RuntimeError(f"Need one unambiguous step trace for this rank, found {traces}")
        source = (preferred or traces)[0]
        from native import read_step_trace
        summary = read_step_trace(source)
        if summary["steps"] != self.active:
            raise RuntimeError("The number of exported steps does not match the requested capture")
        summary["source"] = str(source)
        (self.path / "summary.json").write_text(json.dumps(summary, indent=2))
        print("CAPTURE", summary, flush=True)
        return summary
