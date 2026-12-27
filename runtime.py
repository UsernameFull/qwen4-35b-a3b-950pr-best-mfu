"""Optional diagnostics on pre-clip gradients. No extra D2H transfer inside the window."""
import gc
import json
import time
from pathlib import Path
import torch


class DeviceGuard:
    """Abort on competing host processes, including ones outside the container.

    The host DCMI observer only publishes process counts and clock values.
    It has no access to model inputs, candidates, training metrics or decisions.
    A competing process is latched, so a short job cannot disappear between
    two worker checks. Used in addition to RSI admission and board sampling.
    """
    def __init__(self, path=Path("/home/chj/results/occupancy/current.json")):
        self.path = Path(path)
        self.started = time.monotonic_ns()
        self.source = None
        self.seen = 0
        self.max_lag = 0
        self.hooks = []
        self.check()

    def check(self, *unused):
        data = json.loads(self.path.read_bytes())
        if self.source is None:
            self.source = data["start_ns"]
        stamp = data["ts_ns"]
        age = time.monotonic_ns() - stamp
        if (data["start_ns"] != self.source or not 0 <= age < 2_000_000_000 or
                not 0 < self.source <= stamp or stamp < getattr(self, "stamp", 0)):
            raise RuntimeError("Missing current DCMI process observation")
        if (len(data["counts"]) != 8 or any(type(c) is not int or c < 0 for c in data["counts"]) or
                data["error_ns"] >= self.started):
            raise RuntimeError("DCMI process survey was incomplete")
        if max(data["counts"]) > 1 or data["shared_ns"] >= self.started:
            raise RuntimeError("Another process appeared on a leased NPU")
        self.max_lag = max(age,self.max_lag)
        self.seen += 1
        self.stamp = stamp

    def attach(self, model):
        self.check()
        self.hooks = [layer.register_forward_pre_hook(self.check, prepend=True)
                      for i,layer in enumerate(model.model.language_model.layers)
                      if i % 5 == 0]

    def finish(self, path, *, wait_after_ns=None):
        self.check()
        # The last DCMI scan available at meter.end may start before the
        # final update. Wait outside the measured work, with all ranks alive.
        if wait_after_ns is not None:
            deadline = time.monotonic_ns() + 2_000_000_000
            while self.stamp <= wait_after_ns:
                if time.monotonic_ns() >= deadline:
                    raise RuntimeError("No process observation after the last training step")
                time.sleep(0.01)
                self.check()
        for h in self.hooks:
            h.remove()
        path.write_text(json.dumps(dict(start_ns=self.started,observer_start_ns=self.source,
                                        last_ns=self.stamp,checks=self.seen,max_lag_ns=self.max_lag)))


class HostCollections:
    """Track Python cyclic collector pauses in the training thread.

    The optional tuned policy runs a minor collection every update after
    submitting AdamW. Larger generations remain enabled with higher thresholds.
    Reference counting, NPU synchronization and optimizer publication stay intact.
    """
    def __init__(self, policy):
        if policy not in ("observe", "minor"):
            raise ValueError("Expected gc_policy=observe or minor")
        self.policy = policy
        self.original = gc.get_threshold()
        self.step = 0
        self.records = []
        self.begin = 0
        self.callback = self._callback
        gc.callbacks.append(self.callback)
        if policy == "minor":
            gc.set_threshold(12500, 64, 64)

    def _callback(self, phase, info):
        now = time.monotonic_ns()
        if phase == "start":
            self.begin = now
        elif self.begin:
            self.records.append((self.step, info["generation"], self.begin, now,
                                 info.get("collected", 0), info.get("uncollectable", 0)))
            self.begin = 0

    def after_update(self):
        if self.policy == "minor":
            gc.collect(0)

    def save(self, path):
        gc.callbacks.remove(self.callback)
        gc.set_threshold(*self.original)
        path.write_text(json.dumps(dict(policy=self.policy, original=self.original,
                                        records=self.records)))


class GradientAudit:
    def __init__(self, model, optimizer, rank, *, detailed=False):
        self.names, self.fragments, self.norms = [], [], []
        self.detailed = detailed
        by_id={id(p):k for k,p in model.named_parameters()}
        for i,bucket in enumerate(optimizer.buckets):
            if hasattr(bucket,"buffer"):
                # A contiguous global shard can contain parts of several original tensors.
                lo,hi=rank*bucket.size,(rank+1)*bucket.size
                start=0
                keys=[]
                for p in bucket.params:
                    stop=start+p.numel()
                    a,b=max(lo,start),min(hi,stop)
                    if b>a:
                        keys.append((by_id[id(p)],a-lo,b-a))
                    start=stop
                if sum(size for key,offset,size in keys)!=bucket.size:
                    raise ValueError("Incorrect dense bucket coverage")
                self.fragments.append(keys)
                self.names.append(f"flat.{i}")
            else:
                for p,q in zip(bucket.params,bucket.local):
                    key=by_id[id(p)]
                    self.fragments.append([(key,0,q.numel())])
                    self.names.append(key)
        experts=optimizer.pair._params if optimizer.pair is not None else optimizer.experts
        for p,q in zip([*experts,*optimizer.vocab],[*optimizer.experts,*optimizer.vocab]):
            key=by_id[id(p)]
            self.fragments.append([(key,0,q.numel())])
            self.names.append(key)
        if len(self.names)!=len(optimizer.trainable) or len(set(self.names))!=len(self.names):
            raise ValueError("Invalid gradient inventory")
        self.parts=[]

    @torch.no_grad()
    def observe(self, norms, grads):
        if norms.numel()!=len(self.names):
            raise RuntimeError("Sharded norm length mismatch")
        self.norms.append(norms.detach())
        if self.detailed:
            pieces=[g.view(-1).narrow(0,offset,size)
                    for g,group in zip(grads,self.fragments) if len(group)>1
                    for key,offset,size in group]
            if pieces:
                self.parts.append(torch.stack(torch._foreach_norm(pieces,2)).float())

    def save(self,path,n):
        if len(self.norms)!=n or self.parts and len(self.parts)!=n:
            raise RuntimeError("Missing gradient audit row")
        doc=dict(names=self.names, fragments=self.fragments, components=torch.stack(self.norms).cpu().tolist(),
                 split_components=torch.stack(self.parts).cpu().tolist() if self.parts else [])
        path.write_text(json.dumps(doc,allow_nan=False))
