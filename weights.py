"""Strict CPU safetensors loading. Each owner reads only its own EP and PLE rows."""
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open


def kind(key):
    if ".mlp.experts." in key:
        return "expert"
    if ".ngram_embedding.weight" in key:
        return "vocab"
    return "dense"


def owner_range(rows, rank, world):
    if rows % world:
        raise ValueError(f"Cannot evenly partition {rows} over {world} owners")
    width = rows // world
    return slice(rank*width, (rank+1)*width)


class BufferedUpload:
    """Copy immutable BF16 safetensors through a bounded host-pinned ring.

    The CPU may fill a slab while the device reads a different slab. Each
    slice is written once. A slab is reusable only after its completion
    event. The final fence runs before preparing the graph or any training.
    """
    def __init__(self, device, slab_mib):
        if type(slab_mib) is not int or slab_mib not in (8,16,32,64,128,256):
            raise ValueError("Unsupported pinned staging size")
        if device.type != "npu":
            raise ValueError("Only the NPU loader uses pinned buffers")
        self.device = device
        self.stream = torch.npu.current_stream(device)
        self.size = slab_mib << 19
        self.slabs = [torch.empty(self.size, dtype=torch.bfloat16, device="cpu", pin_memory=True)
                      for _ in range(3)]
        self.events = [None]*3
        self.i = self.used = self.words = 0

    def _rotate(self):
        evt = torch.npu.Event()
        evt.record(self.stream)
        self.events[self.i] = evt
        self.i = (self.i + 1) % len(self.slabs)
        prev = self.events[self.i]
        if prev is not None:
            prev.synchronize()
            self.events[self.i] = None
        self.used = 0

    def send(self, part):
        if part.device.type != "cpu" or part.dtype != torch.bfloat16:
            raise TypeError("Expected CPU BF16 data")
        src = part.contiguous().view(-1)
        dst = torch.empty(src.shape, device=self.device, dtype=src.dtype)
        start = 0
        while start < src.numel():
            if self.used == self.size:
                self._rotate()
            n = min(src.numel()-start, self.size-self.used)
            host = self.slabs[self.i].narrow(0, self.used, n)
            host.copy_(src.narrow(0, start, n))
            dst.narrow(0, start, n).copy_(host, non_blocking=True)
            self.used += n
            start += n
        self.words += start
        return dst.view_as(part)

    def finish(self):
        self.stream.synchronize()
        self.slabs.clear()


@torch.no_grad()
def load(model, checkpoint, rank, world, device, head_parallel=False, grid=None, pinned_mib=0):
    started = time.perf_counter()
    mapping = json.loads((Path(checkpoint) / "model.safetensors.index.json").read_text())["weight_map"]
    text = {k for k in mapping if not k.startswith("model.visual.")}
    expected = model.state_dict()
    if text != set(expected):
        raise ValueError(f"Checkpoint mismatch: missing={set(expected)-text}, unexpected={text-set(expected)}")
    files = defaultdict(list)
    for key in sorted(text):
        files[mapping[key]].append(key)
    params = dict(model.named_parameters())
    count = defaultdict(int)
    staging = BufferedUpload(device, pinned_mib) if pinned_mib else None
    expected_bf16_words = 0
    for filename, keys in files.items():
        with safe_open(str(Path(checkpoint) / filename), framework="pt", device="cpu") as handle:
            for key in keys:
                vs = handle.get_slice(key)
                shape = vs.get_shape()
                if tuple(shape) != tuple(expected[key].shape):
                    raise ValueError(f"{key}: {shape} vs {tuple(expected[key].shape)}")
                family = kind(key)
                if head_parallel and key == "lm_head.weight":
                    family = "head"
                if family == "expert" and grid is not None:
                    part = vs[owner_range(shape[0], grid.ep_rank, grid.ep_size)]
                else:
                    part = vs[owner_range(shape[0], rank, world)] if family != "dense" else handle.get_tensor(key)
                if part.dtype != expected[key].dtype:
                    raise TypeError(f"{key}: disk {part.dtype}, model {expected[key].dtype}")
                mod, leaf = key.rsplit(".", 1)
                target = model.get_submodule(mod)
                if staging is not None and part.dtype == torch.bfloat16:
                    expected_bf16_words += part.numel()
                    value = staging.send(part)
                else:
                    value = part.to(device, non_blocking=False, memory_format=torch.contiguous_format)
                if key in params:
                    value = nn.Parameter(value, requires_grad=params[key].requires_grad)
                    count[family] += value.numel()
                setattr(target, leaf, value)
                if family == "head":
                    target.out_features = value.shape[0]
                    target._vocab_parallel = True
    if staging is not None:
        staging.finish()
        if staging.words != expected_bf16_words:
            raise RuntimeError("Wrong count of loaded BF16 checkpoint elements")
    for name, b in model.named_buffers():
        if b.device.type == "cpu":
            path, leaf = name.rsplit(".", 1)
            setattr(model.get_submodule(path), leaf, b.to(device))
    assert all(not t.is_meta and t.device.type == device.type
               for t in [*model.parameters(), *model.buffers()])
    if rank == 0:
        print("Checkpoint", len(text), "text tensors loaded, per-rank elements", dict(count),
              "inactive vision tensors", len(mapping)-len(text), flush=True)
    print("CKPT_SECS",rank,pinned_mib,time.perf_counter()-started,flush=True)
    return dict(count)
