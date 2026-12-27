#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Worker only: artifacts['trace'] = read_step_trace('step_trace_time.csv').

Supply one rank's measured steps, excluding warmup. The standalone CLI prints
the same trace object. All durations are window totals in ms, not averages.
"""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path


def _column(name: str) -> str:
    name = "".join(name.casefold().split()).replace("μs", "us")
    return name.removesuffix("(us)").removesuffix("[us]")


def read_step_trace(path: str | Path) -> dict:
    """Convert Ascend step_trace_time.csv (microseconds) without a profiler dependency."""
    raw = Path(path).read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    names = [_column(name) for name in reader.fieldnames or []]
    columns = {"computing": "compute_ms", "communication(notoverlapped)": "uncovered_comm_ms", "free": "idle_ms"}
    if not columns.keys() <= set(names) or len(set(names)) != len(names):
        raise ValueError("Expected distinct Computing, Communication(Not Overlapped) and Free columns in us")
    if "overlapped" in names:
        columns["overlapped"] = "comm_overlap_ms"
    if "stage" in names:
        columns["stage"] = "stage_ms"
    reader.fieldnames = names
    totals = dict.fromkeys([*columns.values(), "duration_ms"], 0.0)
    steps = 0
    for row in reader:
        try:
            values = {key: float(row[name]) for name, key in columns.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid timing at row {reader.line_num}") from exc
        if not all(math.isfinite(v) and v >= 0 for v in values.values()):
            raise ValueError(f"Expected finite nonnegative timings at row {reader.line_num}")
        # Stage may exclude pipeline receive. Communication already hidden by
        # Computing must not be added again when reconstructing a full step.
        accounted = values["compute_ms"] + values["uncovered_comm_ms"] + values["idle_ms"]
        values["duration_ms"] = max(accounted, values.get("stage_ms", 0.0))
        if not values["duration_ms"]:
            raise ValueError(f"Empty step at row {reader.line_num}")
        for key, value in values.items():
            totals[key] += value
        steps += 1
    if not steps or not all(map(math.isfinite, totals.values())):
        raise ValueError("Expected a nonempty, finite step trace")
    return {"sha256": hashlib.sha256(raw).hexdigest(), "steps": steps,
            "headroom_scope": "communication_and_idle", **{key: value / 1000 for key, value in totals.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Local per-rank step_trace_time.csv")
    args = parser.parse_args()
    try:
        print(json.dumps(read_step_trace(args.csv), allow_nan=False))
    except (OSError, csv.Error, ValueError) as exc:
        parser.error(str(exc))


# AscendC bindings, isolated from the transformers kernels package.
"""Build and load the current lease's AscendC sources, record the binary identity."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sysconfig

import torch

HERE = Path(__file__).resolve().parent
HOST = None
MIX = None
MIX_CALLS = 0
CONV = None
CONV_CALLS = 0
FWD = None
FWD_CALLS = 0
FUSED = None
FUSED_CALLS = 0
SEGMENT = None
SEGMENT_WEIGHTED = None
SEGMENT_CALLS = 0
LOADED = None
CALLS = 0


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def build(dest):
    import torch_npu
    dst = Path(dest).absolute()
    dst.mkdir(exist_ok=False,parents=True)
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    ta = Path(torch_npu.__file__).parent
    pt = Path(torch.__file__).parent
    ni = ta/"include"
    pi = pt/"include"
    paths = [pi,pi/"torch/csrc/api/include",ni,ni/"third_party/acl/inc",
             ni/"third_party/hccl/inc",cann/"include",sysconfig.get_paths()["include"]]
    libs = [pt/"lib",ta/"lib",cann/"lib64"]
    src = {name:digest(HERE/name) for name in ("kernel.asc","kernels.cpp","native.py")}
    commands = [
        ["bisheng","-O3","-std=c++17","-fPIC","--npu-arch=dav-3510","-c",str(HERE/"kernel.asc"),"-o","kernel.o"],
        ["g++","-std=c++17","-fPIC","-O2","-c",str(HERE/"kernels.cpp"),
         *("-I"+str(p) for p in paths),"-I/usr/include/python3.12","-o","host.o"],
        ["bisheng","-shared","--npu-arch=dav-3510","kernel.o","host.o",
         *("-L"+str(p) for p in libs), "-Wl,-rpath,"+":".join(map(str,libs)),
         "-ltorch_npu","-lc10","-ltorch_cpu","-lascendcl","-lruntime","-o","libq4.so"],
    ]
    for i,cmd in enumerate(commands):
        out = subprocess.run(cmd,cwd=dst,capture_output=True,text=True,timeout=120)
        (dst/f"compiler-{i}.log").write_text(out.stdout+out.stderr)
        if out.returncode:
            raise RuntimeError(f"Build failure at {i} "+(out.stdout+out.stderr)[-2400:])
    meta = dict(commands=commands,source_sha256=src,library_sha256=digest(dst/"libq4.so"),
                arch="dav-3510",torch=torch.__version__,torch_npu=torch_npu.__version__,
                compiler=subprocess.check_output(["bisheng","--version"],text=True).splitlines()[0])
    (dst/"metadata.json").write_text(json.dumps(meta,indent=2))


def load(dest):
    global HOST,LOADED,MIX,CONV,FWD,FUSED,SEGMENT,SEGMENT_WEIGHTED,SEGMENT_CALLS
    dst = Path(dest).resolve()
    meta = json.loads((dst/"metadata.json").read_bytes())
    source = {name:digest(HERE/name) for name in ("kernel.asc","kernels.cpp","native.py")}
    lib = dst/"libq4.so"
    if meta["source_sha256"]!=source or digest(lib)!=meta["library_sha256"]:
        raise RuntimeError("Unmatched AscendC build")
    if HOST is not None:
        raise RuntimeError("AscendC bindings are per lease")
    obj = C.CDLL(str(lib))
    host = obj.rsi_inject_host
    host.argtypes = [C.c_void_p]*4+[C.c_uint32]*2
    host.restype = C.c_int
    mix = obj.rsi_mix_host
    mix.argtypes = [C.c_void_p]*3+[C.c_uint32]*2
    mix.restype = C.c_int
    conv = obj.rsi_conv_grad_host
    conv.argtypes = [C.c_void_p]*5+[C.c_uint32]*3
    conv.restype = C.c_int
    fwd = obj.rsi_conv_fwd_host
    fwd.argtypes = [C.c_void_p]*6+[C.c_uint32]*3
    fwd.restype = C.c_int
    fused = obj.rsi_fused_grad_host
    fused.argtypes = [C.c_void_p]*8+[C.c_uint32]*2
    fused.restype = C.c_int
    segment = obj.rsi_segment_plain_host
    segment.argtypes = [C.c_void_p]*3+[C.c_uint32]*5
    segment.restype = C.c_int
    segment_weighted = obj.rsi_segment_weighted_host
    segment_weighted.argtypes = [C.c_void_p]*4+[C.c_uint32]*5
    segment_weighted.restype = C.c_int
    if str(lib) not in Path("/proc/self/maps").read_text():
        raise RuntimeError("Missing shared object mapping")
    HOST,LOADED,MIX,CONV=host,{**meta,"library":str(lib)},mix,conv
    FWD=fwd
    FUSED=fused
    SEGMENT=segment
    SEGMENT_WEIGHTED=segment_weighted
    SEGMENT_CALLS=0
    global RMS
    RMS=obj.rsi_rms_host
    RMS.argtypes=[C.c_void_p]*4+[C.c_uint32]*2+[C.c_float]
    RMS.restype=C.c_int
    global HC_VJP
    HC_VJP=obj.rsi_hc_vjp_host
    HC_VJP.argtypes=[C.c_void_p]*8+[C.c_uint32]
    HC_VJP.restype=C.c_int
    return LOADED


def segment_plain(x, inverse, blocks=56, tile=2, depth=2):
    """Owner-local plain BF16 reduction using one compiled tile/queue variant."""
    global SEGMENT_CALLS
    if (x.device.type != "npu" or x.device.index != torch.npu.current_device()
            or x.dtype != torch.bfloat16 or x.ndim != 2 or x.size(1) != 2048
            or inverse.device != x.device or inverse.dtype != torch.int32
            or inverse.ndim != 2 or inverse.shape[1] != 8 or inverse.shape[0] % 2
            or inverse.numel() >= 2**31 or x.shape[0] > inverse.shape[0] * 8
            or type(blocks) is not int or blocks not in (56,112,224,448,896,1792)
            or type(tile) is not int or type(depth) is not int
            or (tile, depth) not in ((1, 1), (2, 1), (2, 2), (4, 1))
            or inverse.shape[0] % tile):
        raise ValueError("Expected aligned BF16 owner rows, an int32 top-8 plan, and a supported tile/depth")
    if SEGMENT is None:
        raise RuntimeError("AscendC segment kernel is not initialized")
    x,inverse=x.contiguous(),inverse.contiguous()
    out=torch.empty((inverse.shape[0],2048),dtype=torch.bfloat16,device=x.device)
    rc=SEGMENT(x.data_ptr(),inverse.data_ptr(),out.data_ptr(),
               inverse.shape[0],x.shape[0],blocks,tile,depth)
    if rc:
        raise RuntimeError(f"RsiSegmentPlain returned error {rc}")
    SEGMENT_CALLS+=1
    return out


def _prepare_aligned_scores(scores):
    """Return a contiguous BF16 score vector with a 32-byte-aligned base."""
    scores = scores.contiguous()
    if scores.data_ptr() % 32:
        score_storage = torch.empty((scores.numel() + 16,), dtype=scores.dtype, device=scores.device)
        score_offset = ((32 - score_storage.data_ptr() % 32) % 32) // scores.element_size()
        scores_aligned = score_storage[score_offset:score_offset + scores.numel()]
        scores_aligned.copy_(scores)
        scores = scores_aligned
    if scores.data_ptr() % 32:
        raise RuntimeError("Unable to construct a 32-byte-aligned score buffer")
    return scores


def _needs_sync_for_temporary_inputs(x, scores, inverse):
    return (
        not x.is_contiguous() or not scores.is_contiguous() or not inverse.is_contiguous()
        or (scores.is_contiguous() and scores.data_ptr() % 32 != 0)
    )


def segment_weighted(x, scores, inverse, blocks=56, tile=4, depth=1):
    """Owner-local weighted BF16 reduction using the aligned-block AscendC kernel."""
    global SEGMENT_CALLS
    if (x.device.type != "npu" or x.device.index != torch.npu.current_device()
            or x.dtype != torch.bfloat16 or x.ndim != 2 or x.size(1) != 2048
            or scores.device != x.device or scores.dtype != torch.bfloat16
            or scores.ndim != 1 or scores.shape[0] != x.shape[0]
            or inverse.device != x.device or inverse.dtype != torch.int32
            or inverse.ndim != 2 or inverse.shape[1] != 8 or inverse.shape[0] % 4
            or inverse.numel() >= 2**31
            or type(blocks) is not int or blocks != 56
            or type(tile) is not int or tile != 4
            or type(depth) is not int or depth != 1):
        raise ValueError("Expected NPU BF16 owner rows/scores with hidden 2048 and an int32 top-8 plan")
    if SEGMENT_WEIGHTED is None:
        raise RuntimeError("AscendC weighted segment is not initialized")
    synchronize_for_temporary_inputs = _needs_sync_for_temporary_inputs(x, scores, inverse)
    x, inverse = x.contiguous(), inverse.contiguous()
    if x.data_ptr() % 32:
        raise ValueError("x base pointer must be 32-byte aligned for AscendC DataCopy")
    if inverse.data_ptr() % 32:
        raise ValueError("inverse base pointer must be 32-byte aligned for AscendC DataCopy")
    scores = _prepare_aligned_scores(scores)
    out = torch.empty((inverse.shape[0], 2048), dtype=torch.bfloat16, device=x.device)
    rc = SEGMENT_WEIGHTED(x.data_ptr(), scores.data_ptr(), inverse.data_ptr(), out.data_ptr(),
                          inverse.shape[0], x.shape[0], blocks, tile, depth)
    if rc:
        if synchronize_for_temporary_inputs:
            torch.npu.synchronize()
        raise RuntimeError(f"RsiSegmentWeighted returned error {rc}")
    if synchronize_for_temporary_inputs:
        # Raw AscendC launches do not register temporary input storage with the
        # caching allocator. Complete this fallback path before locals are freed.
        torch.npu.synchronize()
    SEGMENT_CALLS += 1
    return out


def inject_forward(skip,branch,weights,tile):
    global CALLS
    tensors=(skip,branch,weights)
    if (type(tile) is not int or tile not in (1,2) or skip.ndim<2 or skip.size(-1)!=8192 or
            branch.shape!=(*skip.shape[:-1],2048) or weights.shape!=(*skip.shape[:-1],4) or
            skip.device.type!="npu" or skip.device.index!=torch.npu.current_device() or
            any(t.device!=skip.device or t.dtype!=torch.bfloat16 for t in tensors) or
            not 0<skip.numel()<2**31):
        raise ValueError("Expected Qwen4 BF16 residual, branch and coefficients")
    if HOST is None:
        raise RuntimeError("AscendC injection is not initialized")
    rows=skip.numel()//8192
    tile=1 if rows%tile else tile
    skip,branch,weights=(t.contiguous() for t in tensors)
    y=torch.empty_like(skip)
    err=HOST(skip.data_ptr(),branch.data_ptr(),weights.data_ptr(),y.data_ptr(),rows,tile)
    if err:
        raise RuntimeError(f"RsiInject failed with code {err}")
    CALLS+=1
    return y


class AscendInject(torch.autograd.Function):
    @staticmethod
    def forward(ctx,skip,branch,weights,tile):
        from norm import _cores
        branch,weights=branch.contiguous(),weights.contiguous()
        out=inject_forward(skip,branch,weights,tile)
        rows=skip.numel()//8192
        ctx.save_for_backward(branch,weights)
        ctx.shape=(rows,min(_cores(skip.device),(rows+1)//2),2048)
        return out

    @staticmethod
    def backward(ctx,grad):
        from norm import _TritonInject
        return (*_TritonInject.backward(ctx,grad),None)


class AscendMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx,logits,norm,width,inject_weight,tile):
        from norm import _cores
        global MIX_CALLS
        if (width!=2048 or norm.size(-1)!=8192 or logits.shape!=norm.shape or norm.ndim<2
                or not 0<norm.numel()<2**31 or type(tile) is not int or tile not in (1,2)
                or norm.device.type!="npu" or torch.npu.current_device()!=norm.device.index
                or norm.dtype!=torch.bfloat16 or logits.dtype!=norm.dtype or logits.device!=norm.device):
            raise ValueError("Expected matching BF16 HC logits and normalized inputs")
        if inject_weight is not None and (inject_weight.shape!=(4,8192) or
                not inject_weight.is_contiguous() or inject_weight.device!=norm.device or
                inject_weight.dtype!=norm.dtype):
            raise ValueError("Unexpected injection projection")
        if MIX is None:
            raise RuntimeError("AscendC mix is not initialized")
        rows=norm.numel()//8192
        tile=1 if rows%tile else tile
        logits,norm=logits.contiguous(),norm.contiguous()
        mixed=norm.new_empty((*norm.shape[:-1],width))
        rc=MIX(logits.data_ptr(),norm.data_ptr(),mixed.data_ptr(),rows,tile)
        if rc:
            raise RuntimeError("RsiMix failed")
        MIX_CALLS+=1
        ctx.save_for_backward(logits,norm,inject_weight)
        ctx.meta=rows,_cores(norm.device),width,2
        if inject_weight is not None:
            return mixed,torch.nn.functional.linear(norm,inject_weight)
        return mixed

    @staticmethod
    def backward(ctx,dy,dp=None):
        from norm import _TritonSigmoidMix
        return _TritonSigmoidMix.backward(ctx,dy,dp)


def conv_grad(x,weight,grad,tile):
    """Input [B,S,8192], weights [4,8192], adjoint [B,64,S,128]."""
    global CONV_CALLS
    if (x.ndim!=3 or x.shape[-1]!=8192 or weight.shape!=(4,8192) or
            type(tile) is not int or tile not in (64,128) or x.shape[1]%tile or
            not 0<x.numel()<2**31 or x.device.type!="npu" or torch.npu.current_device()!=x.device.index or
            grad.shape!=(x.size(0),64,x.size(1),128) or
            any(t.dtype!=torch.bfloat16 or t.device!=x.device for t in (x,weight,grad))):
        raise ValueError("Expected aligned BF16 Qwen4 convolution gradient inputs")
    if CONV is None:
        raise RuntimeError("AscendC convolution not initialized")
    x,weight,grad=(z.contiguous() for z in (x,weight,grad))
    b,n,d=x.shape
    dx=torch.empty_like(x)
    partial=x.new_empty((b*(n//tile),4,d),dtype=torch.float32)
    rc=CONV(x.data_ptr(),weight.data_ptr(),grad.data_ptr(),dx.data_ptr(),partial.data_ptr(),b,n,tile)
    if rc:
        raise RuntimeError("RsiConvGrad failed")
    CONV_CALLS+=1
    return dx,partial.sum(0).to(weight.dtype)


class AscendConv4(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,tile):
        from gdn import _AscendConv
        from linear import silu_split
        if (x.ndim!=3 or x.shape[-1]!=8192 or weight.shape!=(4,8192) or
                type(tile) is not int or tile not in (64,128) or x.shape[1]%tile or
                not 0<x.numel()<2**31 or weight.device!=x.device or
                x.dtype!=torch.bfloat16 or weight.dtype!=x.dtype):
            raise ValueError("Expected BF16 four-tap, 8192-wide, aligned input")
        x,weight=x.contiguous(),weight.contiguous()
        y=_AscendConv.apply(x.detach(),weight.detach(),64).contiguous()
        ctx.save_for_backward(x,weight,y)
        ctx.tile=tile
        return silu_split(y,16,32,16)

    @staticmethod
    def backward(ctx,dq,dk,dv):
        from linear import _cores, _backward
        x,weight,y=ctx.saved_tensors
        b,n,_=x.shape
        grad=torch.empty_like(y)
        _backward[(_cores(x.device),)](y,dq.contiguous(),dk.contiguous(),dv.contiguous(),grad,
                                       b,n,16,32,128,16,multibuffer=False)
        return (*conv_grad(x,weight,grad,ctx.tile),None)


def conv_forward(x,w,tile):
    global FWD_CALLS
    if (x.ndim!=3 or x.shape[-1]!=8192 or w.shape!=(4,8192) or
            type(tile) is not int or tile not in (64,128) or x.shape[1]%tile or
            not 0<x.numel()<2**31 or x.device.type!="npu" or torch.npu.current_device()!=x.device.index
            or w.device!=x.device or x.dtype!=torch.bfloat16 or w.dtype!=x.dtype):
        raise ValueError("Expected Qwen4 linear-attention convolution tensors")
    if FWD is None:
        raise RuntimeError("AscendC convolution not initialized")
    x,w=x.contiguous(),w.contiguous()
    b,n,d=x.shape
    y=x.new_empty((b,64,n,128))
    q=x.new_empty((b,n,16,128))
    k=torch.empty_like(q)
    v=x.new_empty((b,n,32,128))
    rc=FWD(x.data_ptr(),w.data_ptr(),y.data_ptr(),q.data_ptr(),k.data_ptr(),v.data_ptr(),b,n,tile)
    if rc:
        raise RuntimeError("RsiConv4Fwd failed")
    FWD_CALLS+=1
    return y,q,k,v


class AscendFullConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,tile):
        x,weight=x.contiguous(),weight.contiguous()
        y,q,k,v=conv_forward(x,weight,tile)
        ctx.save_for_backward(x,weight,y)
        ctx.tile=tile
        return q,k,v

    @staticmethod
    def backward(ctx,dq,dk,dv):
        return AscendConv4.backward(ctx,dq,dk,dv)


class AscendFusedConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,tile):
        return AscendFullConv.forward(ctx,x,weight,tile)

    @staticmethod
    def backward(ctx,dq,dk,dv):
        global FUSED_CALLS
        x,w,y=ctx.saved_tensors
        b,n,d=x.shape
        if (FUSED is None or torch.npu.current_device()!=x.device.index or
                any(h.shape!=(b,n,c,128) or h.device!=x.device or h.dtype!=x.dtype
                    for h,c in ((dq,16),(dk,16),(dv,32)))):
            raise RuntimeError("Unexpected convolution QKV gradients")
        dq,dk,dv=dq.contiguous(),dk.contiguous(),dv.contiguous()
        dx=torch.empty_like(x)
        partial=x.new_empty((b*(n//64),4,d),dtype=torch.float32)
        rc=FUSED(*(v.data_ptr() for v in (x,w,y,dq,dk,dv,dx,partial)),b,n)
        if rc:
            raise RuntimeError("RsiFusedGrad failed")
        FUSED_CALLS+=1
        return dx,partial.sum(0).to(w.dtype),None


RMS = None
RMS_CALLS = 0


def rms_forward(x, weight, eps, tile):
    import math
    global RMS_CALLS
    if (RMS is None or type(tile) is not int or tile not in (1,2) or x.ndim<2
            or x.size(-1)!=8192 or weight.shape!=(8192,) or not 0<x.numel()<2**31
            or x.device.type!="npu" or torch.npu.current_device()!=x.device.index
            or x.device!=weight.device or weight.dtype!=x.dtype or x.dtype!=torch.bfloat16
            or not math.isfinite(eps) or not 0.<eps<=1. or not x.is_contiguous()
            or not weight.is_contiguous()):
        raise ValueError("Expected contiguous HC four-channel activations and learned offset")
    rows=x.numel()//8192
    if rows%tile:
        tile=1
    y=torch.empty_like(x)
    r=torch.empty(rows*4,device=x.device,dtype=torch.float32)
    if RMS(x.data_ptr(),weight.data_ptr(),y.data_ptr(),r.data_ptr(),rows,tile,eps):
        raise RuntimeError("RsiHcRms failed")
    RMS_CALLS+=1
    return y,r


HC_VJP = None
HC_VJP_CALLS = 0


def rms_vjp(x,a,b,skip,r,w):
    global HC_VJP_CALLS
    if (HC_VJP is None or x.ndim<2 or x.size(-1)!=8192 or not 0<x.numel()<2**31
            or x.device.type!="npu" or torch.npu.current_device()!=x.device.index
            or w.shape!=(8192,) or r.shape!=(x.numel()//2048,) or r.dtype!=torch.float32
            or r.device!=x.device or not r.is_contiguous() or
            any(t.shape!=x.shape for t in (a,b,skip)) or
            any(t.device!=x.device or t.dtype!=torch.bfloat16 or not t.is_contiguous()
                for t in (x,a,b,skip,w))):
        raise ValueError("Expected contiguous HC streams, gradients and FP32 rstd")
    rows=x.numel()//8192
    out=torch.empty_like(x)
    partial=torch.empty(56,8192,device=x.device,dtype=torch.float32)
    if HC_VJP(*(t.data_ptr() for t in (x,a,b,skip,r,w,out,partial)),rows):
        raise RuntimeError("RsiHcVjp failed")
    HC_VJP_CALLS+=1
    return out,partial.sum(0).to(w.dtype)
