"""Direct grouped expert projections in the original linear weight layout.

The BF16 forward and dX use the same ABI as FSDPTurbo's NPU grouped_matmul.
For dW, compute dY.T @ X per segment to produce [expert,out,in] directly.
The optional MX dW quantizes along variable segments at each backward call.
"""
import torch


def _multiply(a,b,counts,*,weight=False):
    import torch_npu
    return torch_npu.npu_grouped_matmul(
        [a],[b],bias=None,group_list=counts,split_item=3 if weight else 2,
        group_type=2 if weight else 0,group_list_type=1)[0]


def _weight_mx(dy,x,counts):
    import torch_npu
    # The quantizer takes cumulative group endpoints in int32. GroupedMatmul
    # below separately consumes per-expert sizes in int64 (group_list_type=1).
    endpoints = counts.cumsum(0,dtype=torch.int32)
    def segment(t):
        return torch_npu.npu_grouped_dynamic_mx_quant(
            t.contiguous(), endpoints, round_mode="rint", dst_type=torch.float8_e4m3fn, blocksize=32,
            scale_alg=1)
    lhs, ls = segment(dy)
    rhs, rs = segment(x)
    return torch_npu.npu_grouped_matmul(
        [lhs.t()],[rhs],scale=[rs],per_token_scale=[ls.transpose(0,1)],group_list=counts,
        group_type=2,group_list_type=1,output_dtype=x.dtype,split_item=3,
        scale_dtype=torch_npu.float8_e8m0fnu,per_token_scale_dtype=torch_npu.float8_e8m0fnu)[0]


class ExpertLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, counts, binding):
        if x.ndim!=2 or weight.ndim!=3 or x.shape[1]!=weight.shape[2] or counts.numel()!=len(weight):
            raise ValueError("Invalid linear expert dimensions")
        if x.dtype!=torch.bfloat16 or weight.dtype!=x.dtype or counts.dtype!=torch.int64:
            raise TypeError("Expected BF16 with int64 per-expert counts")
        ctx.save_for_backward(x, weight, counts)
        ctx.binding=binding
        if not len(x):
            return x.new_empty(0,weight.shape[1])
        return _multiply(x,weight.transpose(1,2),counts)

    @staticmethod
    def backward(ctx, dy):
        x,w,counts=ctx.saved_tensors
        b=ctx.binding
        if not len(x):
            b.empty_grad+=1
            return torch.zeros_like(x),torch.zeros_like(w),None,None
        dy=dy.contiguous()
        dx=_multiply(dy,w,counts)
        if b.gmm=="mx_dw":
            dw=_weight_mx(dy,x,counts)
            b.mx_dw_calls+=1
        else:
            dw=_multiply(dy.t(),x,counts,weight=True)
        if dw.shape!=w.shape or dx.shape!=x.shape or dw.dtype!=w.dtype or dx.dtype!=x.dtype:
            raise RuntimeError("Unexpected grouped projection gradient")
        b.direct_grad+=1
        return dx,dw,None,None


def experts(m,x,counts):
    from fsdp_turbo.distributed.expert_parallel.dispatcher import apply_activation
    b=m._gather_binding
    if callable(getattr(m,"apply_expert_activation",None)) or getattr(m,"use_fused_clipped_swiglu",False):
        raise ValueError("Direct GMM expects standard Qwen4 SwiGLU")
    z=ExpertLinear.apply(x,m.gate_up_proj,counts,b)
    y=apply_activation(z,dim=-1,fused=True) if x.size(0) else torch.nn.functional.silu(z.chunk(2,-1)[0])*z.chunk(2,-1)[1]
    return ExpertLinear.apply(y,m.down_proj,counts,b)
