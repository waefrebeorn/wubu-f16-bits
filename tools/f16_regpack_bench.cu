/* f16_regpack_bench.cu -- the register packing matrix, measured in cycles and wall clock.
 *
 * The claim this file exists to test: "compatibility" between a data type and an accelerator is not a property that
 * decides speed. What decides speed is how many values one instruction moves, and how many cycles it takes. A dot
 * product is a dot product; whether the operands are f16 halves, int8 quads or f32 words is a packing decision, and
 * the packing is measurable.
 *
 * Method: every loop is REGISTER-RESIDENT (no memory traffic inside the timed region), eight independent accumulator
 * chains to fill the pipeline, operands loaded from a device array so nothing folds. The first version of this file
 * used literals and nvcc collapsed the loop into closed form, reporting int32 at 152x f32 -- a measurement of the
 * optimiser, not the silicon. Operands from memory is the fix.
 *
 * Reported per dtype: values per 32-bit register (the packing), cycles per instruction, cycles per value, and
 * values/s. On a part where an instruction does N values at the same issue rate as the scalar one, cycles/value
 * divides by N -- that is the whole game, and it is why "this GPU is f16-only" and "that GPU is int8-only" are both
 * statements about compatibility rather than about time.
 *
 * Cross-accelerator note: this build targets sm_120 (RTX 5050). On a Turing 2080 Super (sm_75) the ladder is
 * different -- fp16 tensor cores are the fast path, integer tensor cores are not, DP4A exists at a lower rate.
 * Build it there with -arch=compute_75 -code=compute_75 and the same table answers the same question on that part.
 *
 * Build: nvcc -O3 -arch=compute_80 -code=compute_80 -o tools/f16_regpack_bench tools/f16_regpack_bench.cu
 *        (-code=compute_80 = PTX for the driver to JIT; an sm_80 cubin has no image for sm_120 and every launch
 *         fails while cudaDeviceSynchronize still reports success)
 */
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

#define ITERS 20000
#define CHAIN 8

__global__ void k_f32(const float *__restrict__ ops, float *out)
{
    const float c = ops[8];
    float a0 = (float) threadIdx.x * 1e-6f, a1 = a0 + 1e-6f, a2 = a0 + 2e-6f, a3 = a0 + 3e-6f;
    float a4 = a0 + 4e-6f, a5 = a0 + 5e-6f, a6 = a0 + 6e-6f, a7 = a0 + 7e-6f;
    for (int i = 0; i < ITERS; ++i) {
        a0 = fmaf(a0, ops[0], c); a1 = fmaf(a1, ops[1], c); a2 = fmaf(a2, ops[2], c); a3 = fmaf(a3, ops[3], c);
        a4 = fmaf(a4, ops[4], c); a5 = fmaf(a5, ops[5], c); a6 = fmaf(a6, ops[6], c); a7 = fmaf(a7, ops[7], c);
    }
    out[threadIdx.x] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

__global__ void k_f16(const __half2 *__restrict__ ops, __half *out)
{
    const __half2 c = ops[8];
    __half2 a0 = __float2half2_rn((float) threadIdx.x * 1e-3f), a1 = a0, a2 = a0, a3 = a0;
    __half2 a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (int i = 0; i < ITERS; ++i) {
        a0 = __hfma2(a0, ops[0], c); a1 = __hfma2(a1, ops[1], c); a2 = __hfma2(a2, ops[2], c); a3 = __hfma2(a3, ops[3], c);
        a4 = __hfma2(a4, ops[4], c); a5 = __hfma2(a5, ops[5], c); a6 = __hfma2(a6, ops[6], c); a7 = __hfma2(a7, ops[7], c);
    }
    ((__half2 *) out)[threadIdx.x] = __hadd2(__hadd2(__hadd2(a0, a1), __hadd2(a2, a3)), __hadd2(__hadd2(a4, a5), __hadd2(a6, a7)));
}

#ifdef ENABLE_BF16
__global__ void k_bf16(const __nv_bfloat162 *__restrict__ ops, __nv_bfloat16 *out)
{
    const __nv_bfloat162 c = ops[8];
    __nv_bfloat162 a0 = __float2bfloat162_rn((float) threadIdx.x * 1e-3f), a1 = a0, a2 = a0, a3 = a0;
    __nv_bfloat162 a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (int i = 0; i < ITERS; ++i) {
        a0 = __hfma2(a0, ops[0], c); a1 = __hfma2(a1, ops[1], c); a2 = __hfma2(a2, ops[2], c); a3 = __hfma2(a3, ops[3], c);
        a4 = __hfma2(a4, ops[4], c); a5 = __hfma2(a5, ops[5], c); a6 = __hfma2(a6, ops[6], c); a7 = __hfma2(a7, ops[7], c);
    }
    ((__nv_bfloat162 *) out)[threadIdx.x] = __hadd2(__hadd2(__hadd2(a0, a1), __hadd2(a2, a3)), __hadd2(__hadd2(a4, a5), __hadd2(a6, a7)));
}
#endif  /* bf16 arithmetic needs sm_80+; on Turing the row is absent rather than faked */

__global__ void k_dp4a(const int *__restrict__ ops, int *out)
{
    const int c = ops[8];
    int a0 = (int) threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
    int a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    for (int i = 0; i < ITERS; ++i) {
        a0 = __dp4a(a0, ops[0], c); a1 = __dp4a(a1, ops[1], c); a2 = __dp4a(a2, ops[2], c); a3 = __dp4a(a3, ops[3], c);
        a4 = __dp4a(a4, ops[4], c); a5 = __dp4a(a5, ops[5], c); a6 = __dp4a(a6, ops[6], c); a7 = __dp4a(a7, ops[7], c);
    }
    out[threadIdx.x] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

/* The integer control: a funnel shift, not an add. An add chain with a constant addend is an affine recurrence and
 * nvcc folds it to a single multiply (this row measured 179x f32 / a million Git/s when it was an add -- a measurement
 * of the optimiser). A rotate chains through its own result, so it cannot be closed-formed. */
__global__ void k_i32(const int *__restrict__ ops, int *out)
{
    int a0 = (int) threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
    int a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    const int sh = ops[8] & 31;
    for (int i = 0; i < ITERS; ++i) {
        a0 = __funnelshift_r(a0, ops[0], sh); a1 = __funnelshift_r(a1, ops[1], sh);
        a2 = __funnelshift_r(a2, ops[2], sh); a3 = __funnelshift_r(a3, ops[3], sh);
        a4 = __funnelshift_r(a4, ops[4], sh); a5 = __funnelshift_r(a5, ops[5], sh);
        a6 = __funnelshift_r(a6, ops[6], sh); a7 = __funnelshift_r(a7, ops[7], sh);
    }
    out[threadIdx.x] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

template <typename K, typename OPS, typename OUT>
static double run_ms(K kernel, OPS ops, OUT out, int blocks, int threads)
{
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    kernel<<<blocks, threads>>>(ops, out);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    double best = 1e9;
    for (int r = 0; r < 5; ++r) {
        CK(cudaEventRecord(e0));
        kernel<<<blocks, threads>>>(ops, out);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
        if (ms < best) best = ms;
        CK(cudaGetLastError());
    }
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    return best;
}

int main(void)
{
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    int clock_khz = 0;
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0);
    const int blocks = p.multiProcessorCount * 4, threads = 256;
    const double clock_hz = (double) clock_khz * 1e3;

    printf("%s  sm_%d%d  %d SMs  %.0f MHz  %d blocks x %d threads\n",
           p.name, p.major, p.minor, p.multiProcessorCount, clock_hz / 1e6, blocks, threads);
    if (p.major < 8)
        printf("NOTE: pre-Ampere part. fp16 tensor cores are the fast path here; integer tensor cores are not the\n"
               "      value proposition they became later. The table below still measures what this part does.\n");
    printf("\n");

    float hops[9]; __half2 h16[9]; __nv_bfloat162 hb[9]; int iop[9];
    for (int i = 0; i < 8; ++i) {
        hops[i] = 1.0f + (float) i * 1e-7f;
        h16[i]  = __float2half2_rn(1.0f + (float) i * 1e-4f);
        hb[i]   = __float2bfloat162_rn(1.0f + (float) i * 1e-3f);
        iop[i]  = 0x01010101 + i;
    }
    hops[8] = 1e-7f; h16[8] = __float2half2_rn(1e-4f); hb[8] = __float2bfloat162_rn(1e-3f); iop[8] = 1;

    float *df, *outf; __half2 *dh; __half *outh; __nv_bfloat162 *db; __nv_bfloat16 *outb; int *di, *outi;
    CK(cudaMalloc(&df, sizeof hops));  CK(cudaMemcpy(df, hops, sizeof hops, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dh, sizeof h16));   CK(cudaMemcpy(dh, h16, sizeof h16, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&db, sizeof hb));    CK(cudaMemcpy(db, hb, sizeof hb, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&di, sizeof iop));   CK(cudaMemcpy(di, iop, sizeof iop, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&outf, 4096)); CK(cudaMalloc(&outh, 4096)); CK(cudaMalloc(&outb, 4096)); CK(cudaMalloc(&outi, 4096));

    /* The precision contract and the packing are two axes, and both belong in the same table. Precision says what a
     * value may be (and the gates in tests/ prove those claims exhaustively); packing says what it costs in cycles.
     * Neither substitutes for the other: a fast packing of the wrong number is still the wrong number, and a correct
     * number carried in the slow packing is still slow. */
    struct Row { const char *name, *instr, *prec; int vpr; double ms; };
    Row rows[5] = {
        { "f32",   "FFMA",  "1/8/23   half-ulp 5.96e-08",  1, run_ms(k_f32,  df, outf, blocks, threads) },
        { "f16",   "HFMA2", "1/5/10   half-ulp 4.88e-04",  2, run_ms(k_f16,  dh, outh, blocks, threads) },
#ifdef ENABLE_BF16
        { "bf16",  "HFMA2", "1/8/7    half-ulp 3.91e-03",  2, run_ms(k_bf16, db, outb, blocks, threads) },
#else
        { "bf16",  "n/a",   "1/8/7    half-ulp 3.91e-03",  2, -1.0 },   /* sm < 80: no bf16 arithmetic to measure */
#endif
        { "int8",  "DP4A",  "8-bit fixed, error set by scale", 4, run_ms(k_dp4a, di, outi, blocks, threads) },
        { "int32", "SHF",   "exact integer",               1, run_ms(k_i32,  di, outi, blocks, threads) },
    };

    /* instructions issued, and the cycles the whole run took on one SM's worth of issue slots */
    const double instr = (double) ITERS * CHAIN * (double) blocks * (double) threads;
    const double f32_v = instr / (rows[0].ms * 1e-3);

    printf("%-6s %-6s %7s %8s %11s %11s %9s %8s  %s\n",
           "dtype", "instr", "val/reg", "ms", "cyc/instr", "cyc/value", "G val/s", "vs f32", "precision contract");
    for (int i = 0; i < 5; ++i) {
        if (rows[i].ms < 0) { printf("%-6s %-6s %7d %8s %11s %11s %9s %8s  %s\n", rows[i].name, rows[i].instr,
                                      rows[i].vpr, "-", "-", "-", "-", "n/a", rows[i].prec); continue; }
        const double isec = instr / (rows[i].ms * 1e-3);           /* instructions per second */
        const double vsec = isec * rows[i].vpr;
        /* cycles per instruction, per SM: total issue slots available = SMs x lanes x clock */
        const double cyc_per_instr = clock_hz * (rows[i].ms * 1e-3) / (instr / ((double) p.multiProcessorCount * 128.0));
        printf("%-6s %-6s %7d %8.3f %11.2f %11.3f %9.1f %8.2fx  %s\n",
               rows[i].name, rows[i].instr, rows[i].vpr, rows[i].ms,
               cyc_per_instr, cyc_per_instr / rows[i].vpr, vsec / 1e9, vsec / f32_v, rows[i].prec);
    }

    printf("\nReading: cyc/value is the packing payoff. An instruction that does N values at the same cycles/instruction\n"
           "as the scalar one divides cycles/value by N -- that ratio is the whole 'register within a register' claim,\n"
           "and it is independent of what the values MEAN, which is the point.\n");
    printf("\nfp8/fp4 arithmetic exists on sm_120 silicon but not in this toolchain (CUDA 12.0, PTX 80): not measured\n"
           "here rather than invented. Tensor-core paths (HMMA/IMMA) are tile-shaped and measured as GEMMs in\n"
           "tools/f16_lane_bench.cu, because a lane benchmark cannot see them.\n");
    return 0;
}
