"""Desktop OpenCL path for both trained convolutions of the 4-frame turn model.

Only the fixed (4 x 24 x 48) image tower lives here. The GRU, loss, Adam and
serialized weights are shared with the NumPy trainer. No on-device persistence.
"""
import os

import numpy as np

BATCH = 128
SITES = 4 * 3 * 6
PARAMS = ('w1', 'b1', 'w2', 'b2')
KERNEL = r"""
// Each work item owns one spatial cell in the second layer. There is no
// overlap: a cell covers four distinct 4x4 patches from the same exposure.
inline int pixel(int site, int q, int j, int flipped) {
    int row = (site / 6)*8 + (q / 2)*4 + j / 4;
    int col = (site % 6)*8 + (q % 2)*4 + j % 4;
    return row*48 + (flipped ? 47-col : col);
}
inline float sample_at(__global const uchar *src, float2 norm, int index) {
    return (convert_float(src[index]) - norm.x) / norm.y;
}
__kernel void forward(__global const uchar *images, __global const float2 *norms,
                      __global const int *ids, int n, __constant const float4 *w,
                      __global float4 *first, __global float4 *second) {
    int i = get_global_id(0), id = ids[i/72];
    int frame = (id % n)*4 + (i/18)%4;
    __global const uchar *src = images + frame*1152;
    float2 norm = norms[frame];
    float4 y = w[33];
    for (int q = 0; q < 4; ++q) {
        float4 t = w[16];
        for (int j = 0; j < 16; ++j)
            t += sample_at(src, norm, pixel(i%18,q,j,id>=n)) * w[j];
        t = tanh(t);
        first[i*4+q] = t;
        for (int c = 0; c < 4; ++c)
            y += t[c] * w[17+4*q+c];
    }
    second[i] = tanh(y);
}
__kernel void backward(__global const uchar *images, __global const float2 *norms,
                       __global const int *ids, int n, __constant const float4 *w,
                       __global const float4 *first, __global const float4 *delta,
                       __global float4 *partials) {
    int i = get_global_id(0), id = ids[i/72], stride = get_global_size(0);
    int frame = (id % n)*4 + (i/18)%4;
    __global const uchar *src = images + frame*1152;
    float2 norm = norms[frame];
    float4 dg = delta[i], dw[17];
    for (int j = 0; j < 17; ++j) dw[j] = 0.0f;
    partials[33*stride+i] = dg;
    for (int q = 0; q < 4; ++q) {
        float4 f = first[i*4+q], df;
        for (int c = 0; c < 4; ++c) {
            int k = 17 + q*4 + c;
            partials[k*stride+i] = f[c] * dg;
            df[c] = dot(dg,w[k]);
        }
        df *= 1.0f - f*f;
        dw[16] += df;
        for (int j = 0; j < 16; ++j)
            dw[j] += sample_at(src,norm,pixel(i%18,q,j,id>=n)) * df;
    }
    for (int j = 0; j < 17; ++j) partials[j*stride+i] = dw[j];
}
// Fixed order reduction avoids atomics and does not require float64 support.
__kernel void total(__global const float4 *partials, int count, __global float4 *result) {
    __local float4 values[128];
    int k = get_group_id(0), lane = get_local_id(0);
    float4 a = 0.0f;
    for (int j = lane; j < count; j += 128) a += partials[k*count+j];
    values[lane] = a;
    for (int step = 64; step > 0; step /= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < step) values[lane] += values[lane+step];
    }
    if (lane == 0) result[k] = values[0];
}
"""


class Convolutions:
    """One in-order queue per training job. Never share scratch between jobs."""
    def __init__(self):
        os.environ.setdefault('PYOPENCL_NO_CACHE','1')
        import pyopencl as cl
        devices = [d for p in cl.get_platforms() for d in p.get_devices(cl.device_type.GPU)
                   if d.available and d.compiler_available and d.max_work_group_size >= 128]
        if not devices:
            raise RuntimeError('사용 가능한 OpenCL GPU 없음')
        device = max(devices, key=lambda d: (d.vendor_id == 0x10de, d.global_mem_size))
        self.name = device.name.strip()
        self.cl = cl
        self.ctx = cl.Context([device])
        self.queue = cl.CommandQueue(self.ctx)
        program = cl.Program(self.ctx, KERNEL).build()
        self.fwd, self.bwd, self.reduce = (cl.Kernel(program, k) for k in ('forward','backward','total'))
        def buffer(size):
            return cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, size)
        self.ids, self.w = buffer(BATCH*4), buffer(34*16)
        self.first, self.output = buffer(BATCH*SITES*4*16), buffer(BATCH*SITES*16)
        self.parts, self.grad = buffer(BATCH*SITES*34*16), buffer(34*16)
        self.limit = min(device.max_mem_alloc_size, device.global_mem_size//5, 512 << 20)

    def dataset(self, images, stats):
        if (images.dtype != np.uint8 or images.shape[1:] != (4,24,48)
                or stats.shape != (len(images),4,2) or stats.dtype != np.float32
                or not len(images) or images.nbytes > self.limit):
            raise ValueError('GPU 입력 크기 또는 메모리 한도 확인 필요')
        def upload(values):
            return self.cl.Buffer(self.ctx,self.cl.mem_flags.READ_ONLY | self.cl.mem_flags.COPY_HOST_PTR,
                                  hostbuf=np.ascontiguousarray(values))
        return upload(images),upload(stats),np.int32(len(images))

    def forward(self, data, idx, net):
        images,norms,n = data
        if not (idx.ndim == 1 and idx.dtype.kind in 'iu' and 0 < len(idx) <= BATCH
                and idx.min() >= 0 and idx.max() < 2*int(n)):
            raise ValueError('GPU 표본 번호 오류')
        order = np.ascontiguousarray(idx,dtype=np.int32)
        weights = np.concatenate([net[k].ravel() for k in PARAMS]).astype(np.float32,copy=False)
        if weights.size != 136:
            raise ValueError('합성곱 가중치 크기 오류')
        copy,q = self.cl.enqueue_copy,self.queue
        # Retain host arrays and transfer events until the blocking read below.
        transfers = (copy(q,self.ids,order,is_blocking=False),copy(q,self.w,weights,is_blocking=False))
        self.fwd(q,(len(idx)*SITES,),None,images,norms,self.ids,n,self.w,self.first,self.output)
        self.sites = len(idx)*SITES
        result = np.empty((self.sites,4),np.float32)
        copy(q,result,self.output)
        return result

    def backward(self, data, dg):
        images,norms,n = data
        count = len(dg)
        if dg.shape != (count,4) or count != self.sites or not 0 < count <= BATCH*SITES:
            raise ValueError('합성곱 기울기 크기 오류')
        delta = np.ascontiguousarray(dg,dtype=np.float32)
        copy,q = self.cl.enqueue_copy,self.queue
        transfer = copy(q,self.output,delta,is_blocking=False)
        self.bwd(q,(count,),None,images,norms,self.ids,n,self.w,self.first,self.output,self.parts)
        self.reduce(q,(128*34,),(128,),self.parts,np.int32(count),self.grad)
        g = np.empty((34,4),np.float32)
        copy(q,g,self.grad)
        return dict(w1=g[:16],b1=g[16],w2=g[17:33],b2=g[33])
