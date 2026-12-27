// Keep the launch in the same torch_npu queue as its producers and consumers.
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <cstdio>
extern "C" int launch_inject(void*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint32_t,uint32_t);

extern "C" int rsi_inject_host(uint8_t *s, uint8_t *x, uint8_t *w, uint8_t *y, uint32_t rows, uint32_t tile) {
    try {
        auto stream = c10_npu::getCurrentNPUStream();
        at_npu::native::OpCommand::RunOpApiV2("RsiInject", [=]() -> int {
            return launch_inject(stream.stream(false),s,x,w,y,rows,tile);
        });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"RsiInject error: %s\n",e.what());
        return 1;
    }
}

extern "C" int launch_mix(void*,uint8_t*,uint8_t*,uint8_t*,uint32_t,uint32_t);
extern "C" int rsi_mix_host(uint8_t *l, uint8_t *x, uint8_t *out, uint32_t rows, uint32_t tile) {
    try {
        auto stream=c10_npu::getCurrentNPUStream();
        at_npu::native::OpCommand::RunOpApiV2("RsiMix", [=]() -> int {
            return launch_mix(stream.stream(false),l,x,out,rows,tile);
        });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"RsiMix error: %s\n",e.what());
        return 1;
    }
}

extern "C" int launch_conv_grad(void*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint32_t,uint32_t,uint32_t);
extern "C" int rsi_conv_grad_host(uint8_t *x,uint8_t *w,uint8_t *g,uint8_t *dx,uint8_t *dw,
                                  uint32_t batch,uint32_t length,uint32_t tile) {
    try {
        auto stream=c10_npu::getCurrentNPUStream();
        at_npu::native::OpCommand::RunOpApiV2("RsiConvGrad", [=]() -> int {
            return launch_conv_grad(stream.stream(false),x,w,g,dx,dw,batch,length,tile);
        });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"RsiConvGrad error: %s\n",e.what());
        return 1;
    }
}

extern "C" int launch_conv_fwd(void*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint32_t,uint32_t,uint32_t);
extern "C" int rsi_conv_fwd_host(uint8_t *x,uint8_t *w,uint8_t *y,uint8_t *q,uint8_t *k,uint8_t *v,
                                 uint32_t batch,uint32_t length,uint32_t tile) {
    try {
        auto stream=c10_npu::getCurrentNPUStream();
        at_npu::native::OpCommand::RunOpApiV2("RsiConv4Fwd", [=]() -> int {
            return launch_conv_fwd(stream.stream(false),x,w,y,q,k,v,batch,length,tile);
        });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"RsiConv4Fwd error: %s\n",e.what());
        return 1;
    }
}

extern "C" int launch_fused_grad(void*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint32_t,uint32_t);
extern "C" int rsi_fused_grad_host(uint8_t *x,uint8_t *w,uint8_t *y,
        uint8_t *q,uint8_t *k,uint8_t *v,uint8_t *dx,uint8_t *dw,uint32_t b,uint32_t n) {
    try {
        auto stream=c10_npu::getCurrentNPUStream();
        at_npu::native::OpCommand::RunOpApiV2("RsiFusedGrad", [=]() -> int {
            return launch_fused_grad(stream.stream(false),x,w,y,q,k,v,dx,dw,b,n);
        });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"RsiFusedGrad error: %s\n",e.what());
        return 1;
    }
}


extern "C" int launch_rms(void*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint32_t,uint32_t,float);
extern "C" int rsi_rms_host(uint8_t *x,uint8_t *w,uint8_t *y,uint8_t *r,
                              uint32_t rows,uint32_t tile,float eps) {
    try {
        auto stream=c10_npu::getCurrentNPUStream();
        at_npu::native::OpCommand::RunOpApiV2("RsiHcRms",[=]()->int {
            return launch_rms(stream.stream(false),x,w,y,r,rows,tile,eps);
        });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"RsiHcRms error: %s\n",e.what());
        return 1;
    }
}


extern "C" int launch_hc_vjp(void*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint32_t);
extern "C" int rsi_hc_vjp_host(uint8_t *x,uint8_t *a,uint8_t *b,uint8_t *skip,
        uint8_t *r,uint8_t *w,uint8_t *out,uint8_t *part,uint32_t rows) {
    try {
        auto stream=c10_npu::getCurrentNPUStream();
        at_npu::native::OpCommand::RunOpApiV2("RsiHcVjp",[=]()->int {
            return launch_hc_vjp(stream.stream(false),x,a,b,skip,r,w,out,part,rows);
        });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"RsiHcVjp error: %s\n",e.what());
        return 1;
    }
}

extern "C" int launch_segment_plain(void*,uint8_t*,uint8_t*,uint8_t*,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t);
extern "C" int rsi_segment_plain_host(uint8_t *x,uint8_t *inverse,uint8_t *out,
                                         uint32_t tokens,uint32_t rows,uint32_t blocks,
                                         uint32_t tile,uint32_t depth) {
    try {
        auto stream=c10_npu::getCurrentNPUStream();
        at_npu::native::OpCommand::RunOpApiV2("RsiSegmentPlain",[=]()->int {
              return launch_segment_plain(stream.stream(false),x,inverse,out,tokens,rows,blocks,tile,depth);
        });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"RsiSegmentPlain error: %s\n",e.what());
        return 1;
    }
}

extern "C" int launch_segment_weighted(void*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,
                                       uint32_t,uint32_t,uint32_t,uint32_t,uint32_t);
extern "C" int rsi_segment_weighted_host(uint8_t *x,uint8_t *scores,uint8_t *inverse,
                                          uint8_t *out,uint32_t tokens,uint32_t rows,
                                          uint32_t blocks,uint32_t tile,uint32_t depth) {
    try {
        auto stream=c10_npu::getCurrentNPUStream();
        at_npu::native::OpCommand::RunOpApiV2("RsiSegmentWeighted",[=]()->int {
            return launch_segment_weighted(stream.stream(false),x,scores,inverse,out,
                                           tokens,rows,blocks,tile,depth);
        });
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"RsiSegmentWeighted error: %s\n",e.what());
        return 1;
    }
}
