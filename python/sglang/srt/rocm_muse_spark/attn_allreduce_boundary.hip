// Muse Spark decode / verify attention-output all-reduce fused with the attention boundary (gfx950, TP4 / TP8 xGMI peers,
// hidden 8192): post-norm, gated residual, pre-FFN norm and the optional per-row FP8 copy run on the summed row in registers.
//
// One NT-thread block per token row r of an M-row batch (M a multiple of NR). The all-reduce is finalize_allreduce.hip's
// Lamport protocol (inbox records start as the BF16 -0.0 pattern, senders map -0.0 to +0.0, readers spin with
// cache-bypassing loads; per-row call counter and previous owner, slot c % 3): two-stage rows go to their owner
// row_owner(r), which sums and pushes the sum back; one-shot rows go to every rank. Every sum is FP32 in rank order
// 0..NR-1 with one BF16 rounding, the order of aiter's cross_device_reduce_1stage / _2stage, so the reduced row is
// bitwise aiter's (a -0.0 sum comes out +0.0, on every rank alike).
//
// Boundary, with the rounding points of fused_norm_residual._fused_norm_residual_triton_kernel (only the FP32 order of
// the sums of squares and of the absmax differs):
//   post    = plain RMS norm of the reduced row (no weight), BF16;   stream' = fma(beta, post, alpha * stream) (FP32)
//   pre     = stream' * rstd(stream') * w_pre;   out = BF16(pre);   fp8 = e4m3(pre / s), s = max(max|pre|, 1e-20) / 448
#include <hip/hip_runtime.h>
#include <cstdint>

#define MAX_NR 8
#define HID 8192
#define NT 512
#define NW (NT / 64)
#define CH (HID / 8 / NT)  // 16-byte (8 x BF16) chunks per thread
#define ROW_BYTES (HID * 2)
#define SENT2 0x80008000u

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef __amdgpu_buffer_rsrc_t rsrc_t;
#define CPOL_SYS 17
#define CPOL_SYS_VOL (17 | (1u << 31))

struct Peers {
    uint8_t* inbox[MAX_NR];
};

struct Args {
    const uint16_t* inp;     // [M, H] bf16: this rank's partial
    const float* stream;     // [M, H] fp32
    uint16_t* out;           // [M, H] bf16
    float* new_stream;       // [M, H] fp32
    uint8_t* out_fp8;        // [M, H] e4m3, or null
    float* out_scale;        // [M]
    const uint16_t* pre_w;   // [H] bf16
    const float* alpha;      // [H]
    const float* beta;       // [H]
    Peers peers;
    int32_t* row_state;      // [max_rows][2]: row-call count, owner of the previous row-call (-1 before the first)
    float post_eps;
    float pre_eps;
    int32_t rank;
    int32_t rows;
    uint32_t max_rows;
    uint32_t oneshot;
    int32_t group;           // two-stage owner runs (see row_owner); M / NR = contiguous owners
    int32_t pad;
};
static_assert(sizeof(Args) == 72 + 64 + 8 + 32, "Args is mirrored by a ctypes struct");

__device__ __forceinline__ rsrc_t make_rsrc(const void* base) {
    return __builtin_amdgcn_make_buffer_rsrc((void*)base, 0, 0x7fffffff, 0x00020000);
}
__device__ __forceinline__ void bst_x4(rsrc_t r, uint32_t off, uint4 v) {
    u32x4 t = {v.x, v.y, v.z, v.w};
    __builtin_amdgcn_raw_buffer_store_b128(t, r, off, 0, CPOL_SYS);
}
__device__ __forceinline__ uint4 bld_x4(rsrc_t r, uint32_t off) {
    u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(r, off, 0, CPOL_SYS_VOL);
    asm volatile("" ::: "memory");
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void wg_barrier() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

__device__ __forceinline__ float bf2f(uint32_t b16) { return __uint_as_float(b16 << 16); }
__device__ __forceinline__ uint32_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ float bfr(float f) { return bf2f(f2bf(f)); }
__device__ __forceinline__ uint32_t no_neg_zero(uint32_t b16) { return b16 == 0x8000u ? 0u : b16; }
__device__ __forceinline__ bool has_sentinel(uint4 v) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    bool hit = false;
#pragma unroll
    for (int i = 0; i < 4; ++i) hit |= ((w[i] & 0xffffu) == 0x8000u) | ((w[i] >> 16) == 0x8000u);
    return hit;
}
__device__ __forceinline__ void add_pack(uint4 v, float* acc, bool first) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float lo = bf2f(w[i] & 0xffffu), hi = bf2f(w[i] >> 16);
        acc[2 * i] = first ? lo : acc[2 * i] + lo;
        acc[2 * i + 1] = first ? hi : acc[2 * i + 1] + hi;
    }
}
__device__ __forceinline__ uint4 pack_acc(const float* acc) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = no_neg_zero(f2bf(acc[2 * i])) | (no_neg_zero(f2bf(acc[2 * i + 1])) << 16);
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// chunk c of this thread: columns (c * NT + thread) * 8 .. + 7, byte offset of its 16-byte record pack
__device__ __forceinline__ int col8(int c) { return (c * NT + (int)threadIdx.x) * 8; }
__device__ __forceinline__ uint32_t pk(int c) { return (uint32_t)(c * NT + threadIdx.x) * 16u; }

__device__ __forceinline__ void load_f32x8(const float* p, float* v) {
    const float4 a = *(const float4*)p, b = *(const float4*)(p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
    for (int sh = 32; sh >= 1; sh >>= 1) v += __shfl_xor(v, sh, 64);
    if ((threadIdx.x & 63) == 0) red[threadIdx.x >> 6] = v;
    __syncthreads();
    float t = red[0];
#pragma unroll
    for (int w = 1; w < NW; ++w) t += red[w];
    return t;
}
__device__ __forceinline__ float block_max(float v, float* red) {
#pragma unroll
    for (int sh = 32; sh >= 1; sh >>= 1) v = fmaxf(v, __shfl_xor(v, sh, 64));
    if ((threadIdx.x & 63) == 0) red[threadIdx.x >> 6] = v;
    __syncthreads();
    float t = red[0];
#pragma unroll
    for (int w = 1; w < NW; ++w) t = fmaxf(t, red[w]);
    return t;
}

// Inbox of each rank: stage-1 records [3 slots][NR senders][max_rows][ROW_BYTES], then stage-2 records
// [3 slots][max_rows][ROW_BYTES].
__device__ __forceinline__ uint32_t s1_off(const Args& a, uint32_t slot, int sender, int row) {
    return ((slot * NR + sender) * a.max_rows + row) * ROW_BYTES;
}
__device__ __forceinline__ uint32_t s2_off(const Args& a, uint32_t slot, int row) {
    return (3u * NR * a.max_rows + slot * a.max_rows + row) * ROW_BYTES;
}

// Two-stage owner of row r: cycles of NR runs of g rows (run j -> owner j % NR); the rows past the last whole cycle are
// split in NR contiguous equal parts, so every owner sums M / NR rows. g = M / NR is the contiguous map r / (M / NR);
// interleaved runs let the blocks dispatched first feed every link, not one owner at a time.
__device__ __forceinline__ int row_owner(int r, int m, int g) {
    const int full = (m / (g * NR)) * (g * NR);
    return r < full ? (r / g) % NR : (r - full) / ((m - full) / NR);
}

extern "C" __global__ void __launch_bounds__(NT) muse_attn_allreduce_boundary(Args a) {
    __shared__ float red[3][NW];
    const int r = blockIdx.x;
    const uint32_t call = (uint32_t)a.row_state[2 * r];
    const int prev_owner = a.row_state[2 * r + 1];
    const uint32_t slot = call % 3u, prev = (call + 2u) % 3u;
    const int owner = a.oneshot ? a.rank : row_owner(r, a.rows, a.group);

    uint4 mine[CH];
    const uint4* irow = (const uint4*)(a.inp + (size_t)r * HID);
#pragma unroll
    for (int c = 0; c < CH; ++c) mine[c] = irow[c * NT + threadIdx.x];
    const rsrc_t my = make_rsrc(a.peers.inbox[a.rank]);
    if (a.oneshot) {
        const uint32_t base = s1_off(a, slot, a.rank, r);
#pragma unroll
        for (int k = 1; k < NR; ++k) {
            const rsrc_t dst = make_rsrc(a.peers.inbox[(a.rank + k) % NR]);
#pragma unroll
            for (int c = 0; c < CH; ++c) bst_x4(dst, base + pk(c), mine[c]);
        }
    } else if (owner != a.rank) {
        const rsrc_t dst = make_rsrc(a.peers.inbox[owner]);
        const uint32_t base = s1_off(a, slot, a.rank, r);
#pragma unroll
        for (int c = 0; c < CH; ++c) bst_x4(dst, base + pk(c), mine[c]);
    }
    // the boundary's other inputs do not depend on the sum: load them while the partials travel
    float s[CH * 8], al[CH * 8], be[CH * 8], wpre[CH * 8];
    const float* srow = a.stream + (size_t)r * HID;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
        const int col = col8(c);
        load_f32x8(srow + col, s + 8 * c);
        load_f32x8(a.alpha + col, al + 8 * c);
        load_f32x8(a.beta + col, be + 8 * c);
        const uint4 w = *(const uint4*)(a.pre_w + col);
        const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wpre[8 * c + 2 * i] = bf2f(ww[i] & 0xffffu);
            wpre[8 * c + 2 * i + 1] = bf2f(ww[i] >> 16);
        }
    }
    uint4 sum[CH];
    if (a.oneshot || owner == a.rank) {
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            float acc[8];
#pragma unroll
            for (int src = 0; src < NR; ++src) {
                uint4 t = mine[c];
                if (src != a.rank) {
                    do { t = bld_x4(my, s1_off(a, slot, src, r) + pk(c)); } while (has_sentinel(t));
                }
                add_pack(t, acc, src == 0);
            }
            sum[c] = pack_acc(acc);
        }
        if (!a.oneshot) {
#pragma unroll
            for (int k = 1; k < NR; ++k) {
                const rsrc_t dst = make_rsrc(a.peers.inbox[(a.rank + k) % NR]);
#pragma unroll
                for (int c = 0; c < CH; ++c) bst_x4(dst, s2_off(a, slot, r) + pk(c), sum[c]);
            }
        }
    } else {
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            uint4 t;
            do { t = bld_x4(my, s2_off(a, slot, r) + pk(c)); } while (has_sentinel(t));
            sum[c] = t;
        }
    }
    // reset the records the previous row-call left in this rank's inbox (no peer writes them before our next call)
    const uint4 sent = make_uint4(SENT2, SENT2, SENT2, SENT2);
    if (prev_owner == a.rank) {
#pragma unroll
        for (int k = 1; k < NR; ++k) {
            const uint32_t cbase = s1_off(a, prev, (a.rank + k) % NR, r);
#pragma unroll
            for (int c = 0; c < CH; ++c) bst_x4(my, cbase + pk(c), sent);
        }
    } else if (prev_owner >= 0) {
        const uint32_t cbase = s2_off(a, prev, r);
#pragma unroll
        for (int c = 0; c < CH; ++c) bst_x4(my, cbase + pk(c), sent);
    }

    // ---- boundary ----
    float x[CH * 8];
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
        const uint32_t w[4] = {sum[c].x, sum[c].y, sum[c].z, sum[c].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[8 * c + 2 * i] = bf2f(w[i] & 0xffffu);
            x[8 * c + 2 * i + 1] = bf2f(w[i] >> 16);
        }
    }
#pragma unroll
    for (int k = 0; k < CH * 8; ++k) ss += x[k] * x[k];
    const float rstd = rsqrtf(block_sum(ss, red[0]) / (float)HID + a.post_eps);
    float* nrow = a.new_stream + (size_t)r * HID;
    float ss2 = 0.f;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
        float ns[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int k = 8 * c + e;
            ns[e] = fmaf(be[k], bfr(x[k] * rstd), al[k] * s[k]);
            x[k] = ns[e];
            ss2 += ns[e] * ns[e];
        }
        *(float4*)(nrow + col8(c)) = make_float4(ns[0], ns[1], ns[2], ns[3]);
        *(float4*)(nrow + col8(c) + 4) = make_float4(ns[4], ns[5], ns[6], ns[7]);
    }
    const float rstd2 = rsqrtf(block_sum(ss2, red[1]) / (float)HID + a.pre_eps);
    float amax = 0.f;
#pragma unroll
    for (int k = 0; k < CH * 8; ++k) {
        x[k] = x[k] * rstd2 * wpre[k];
        amax = fmaxf(amax, fabsf(x[k]));
    }
    uint16_t* orow = a.out + (size_t)r * HID;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
        uint32_t w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = f2bf(x[8 * c + 2 * i]) | (f2bf(x[8 * c + 2 * i + 1]) << 16);
        *(uint4*)(orow + col8(c)) = make_uint4(w[0], w[1], w[2], w[3]);
    }
    if (a.out_fp8) {
        const float scale = fmaxf(block_max(amax, red[2]), 1e-20f) / 448.0f;
        uint8_t* qrow = a.out_fp8 + (size_t)r * HID;
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            int lo = 0, hi = 0;
            lo = __builtin_amdgcn_cvt_pk_fp8_f32(x[8 * c + 0] / scale, x[8 * c + 1] / scale, lo, false);
            lo = __builtin_amdgcn_cvt_pk_fp8_f32(x[8 * c + 2] / scale, x[8 * c + 3] / scale, lo, true);
            hi = __builtin_amdgcn_cvt_pk_fp8_f32(x[8 * c + 4] / scale, x[8 * c + 5] / scale, hi, false);
            hi = __builtin_amdgcn_cvt_pk_fp8_f32(x[8 * c + 6] / scale, x[8 * c + 7] / scale, hi, true);
            *(uint2*)(qrow + col8(c)) = make_uint2((uint32_t)lo, (uint32_t)hi);
        }
        if (threadIdx.x == 0) a.out_scale[r] = scale;
    }
    wg_barrier();  // every wave has read row_state[r] before it advances
    if (threadIdx.x == 0) {
        a.row_state[2 * r] = (int32_t)(call + 1u);
        a.row_state[2 * r + 1] = owner;
    }
}

struct FillArgs {
    uint4* p;
    uint64_t n16;
};
static_assert(sizeof(FillArgs) == 16, "FillArgs is mirrored by a ctypes struct");
extern "C" __global__ void muse_attn_allreduce_fill(FillArgs a) {
    const uint4 s = make_uint4(SENT2, SENT2, SENT2, SENT2);
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < a.n16; i += (uint64_t)gridDim.x * blockDim.x)
        a.p[i] = s;
}
