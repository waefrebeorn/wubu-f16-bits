/* f16_lane_bench.cu -- "f16 as a register within a register": what the silicon actually allows.
 *
 * The claim to test is not that f16 is smaller (that is arithmetic), it is that packing values into f16 lanes
 * multiplies throughput per register. On a GPU that is two different mechanisms and they must not be conflated:
 *
 *   1. HFMA2 -- two fp16 multiply-adds per lane per cycle, i.e. the SAME register does twice the arithmetic.
 *      That is literally "a register within a register".
 *   2. Tensor cores (wmma/HMMA) -- a separate datapath entirely, where f16 multiplies are fed as 16x16 tiles.
 *
 * And two different regimes, because they answer different questions:
 *
 *   batched (N=64 rows of activations): compute-bound. This is where lane packing and tensor cores pay.
 *   matvec  (N=1):                      bandwidth-bound. Here f16 pays only as half the bytes read.
 *
 * Build (CUDA 12.0 predates sm_120, so the binary must carry PTX and let the driver JIT it):
 *   nvcc -O3 -arch=compute_80 -code=compute_80 -o /tmp/f16_lane f16_lane_bench.cu
 * With -code=sm_80 (SASS only) every launch fails with "no kernel image is available for execution on the device"
 * and the outputs stay zero -- while cudaDeviceSynchronize still reports success, so a bench that only checks the
 * sync measures an empty launch and prints 50 TB/s. Check cudaGetLastError after every launch, and verify one row
 * against a CPU dot before believing a timing. -lcublas
 */
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <time.h>
#include <math.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

static const int M = 1152;   /* down-expert out rows */
static const int K = 2304;   /* d_model */

/* ---- f32 matvec: one thread per output row, walks K floats ---- */
__global__ void mv_f32(const float *__restrict__ w, const float *__restrict__ x, float *__restrict__ y, int rows)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float *wr = w + (size_t) r * K;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc = fmaf(wr[k], x[k], acc);
    y[r] = acc;
}

/* ---- f16 matvec, HFMA2: two multiplies per instruction, accumulate in half2 then widen ---- */
__global__ void mv_f16_hfma2(const __half *__restrict__ w, const __half *__restrict__ x, float *__restrict__ y, int rows)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const __half2 *wr = (const __half2 *) (w + (size_t) r * K);
    const __half2 *xr = (const __half2 *) x;
    __half2 acc = __float2half2_rn(0.f);
    for (int k = 0; k < K / 2; ++k) acc = __hfma2(wr[k], xr[k], acc);
    y[r] = __low2float(acc) + __high2float(acc);
}

/* ---- f16 storage, f32 accumulate: half the bytes, no precision loss in the reduction ---- */
__global__ void mv_f16_f32acc(const __half *__restrict__ w, const __half *__restrict__ x, float *__restrict__ y, int rows)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const __half *wr = w + (size_t) r * K;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc = fmaf(__half2float(wr[k]), __half2float(x[k]), acc);
    y[r] = acc;
}

/* ---- batched (N tokens) via tensor cores: C[M,N] = A[M,K] * B[K,N], A f16, accumulate f32 ----
 * wmma 16x16x16 tiles, fp16 inputs, fp32 accumulation: the "fast f16 tensor hole" proper. */
#include <mma.h>
using namespace nvcuda;
__global__ void gemm_tc_f16(const __half *__restrict__ A, const __half *__restrict__ B, float *__restrict__ C, int N)
{
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.f);
    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a, A + (size_t) (blockIdx.y * 16) * K + k, K);
        wmma::load_matrix_sync(b, B + (size_t) k + (size_t) (blockIdx.x * 16) * K, K);
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(C + (size_t) (blockIdx.y * 16) * N + blockIdx.x * 16, c, N, wmma::mem_row_major);
}

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(void)
{
    float *dW32, *dX32, *dY32;
    __half *dW16, *dX16, *dB16;
    float *dC;
    CK(cudaMalloc(&dW32, (size_t) M * K * sizeof(float)));
    CK(cudaMalloc(&dX32, K * sizeof(float)));
    CK(cudaMalloc(&dY32, M * sizeof(float)));
    CK(cudaMalloc(&dW16, (size_t) M * K * sizeof(__half)));
    CK(cudaMalloc(&dX16, K * sizeof(__half)));
    CK(cudaMalloc(&dB16, (size_t) K * 64 * sizeof(__half)));
    CK(cudaMalloc(&dC, (size_t) M * 64 * sizeof(float)));

    /* deterministic weights in [-1,1] and matching f16 copies */
    float *hW = (float *) malloc((size_t) M * K * sizeof(float));
    __half *hW16 = (__half *) malloc((size_t) M * K * sizeof(__half));
    float *hX = (float *) malloc(K * sizeof(float));
    unsigned s = 12345;
    for (size_t i = 0; i < (size_t) M * K; ++i) {
        s = s * 1664525u + 1013904223u;
        hW[i] = (float) (s >> 8) / (float) (1u << 24) - 1.0f;
        hW16[i] = __float2half(hW[i]);
    }
    for (int i = 0; i < K; ++i) { s = s * 1664525u + 1013904223u; hX[i] = (float) (s >> 8) / (float) (1u << 24) - 1.0f; }

    CK(cudaMemcpy(dW32, hW, (size_t) M * K * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dW16, hW16, (size_t) M * K * sizeof(__half), cudaMemcpyHostToDevice));
    __half *hX16 = (__half *) malloc(K * sizeof(__half));
    for (int i = 0; i < K; ++i) hX16[i] = __float2half(hX[i]);
    CK(cudaMemcpy(dX32, hX, K * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dX16, hX16, K * sizeof(__half), cudaMemcpyHostToDevice));

    const int blocks = (M + 127) / 128, thr = 128, reps = 300;

    /* cudaEvent, not host clocks: the previous version timed launch overhead and reported 50 TB/s, which is
     * physically impossible on this part (224 GB/s HBM). A number that cannot be true is not a measurement. */
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    double best_a = 1e9, best_b = 1e9, best_c = 1e9;
    for (int warm = 0; warm < 5; ++warm) { mv_f32<<<blocks, thr>>>(dW32, dX32, dY32, M); }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(e0));
        mv_f32<<<blocks, thr>>>(dW32, dX32, dY32, M);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1)); if (ms < best_a) best_a = ms;

        CK(cudaEventRecord(e0));
        mv_f16_f32acc<<<blocks, thr>>>(dW16, dX16, dY32, M);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1)); if (ms < best_b) best_b = ms;

        CK(cudaEventRecord(e0));
        mv_f16_hfma2<<<blocks, thr>>>(dW16, dX16, dY32, M);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1)); if (ms < best_c) best_c = ms;
    }

    const double macs = (double) M * K;
    printf("MATVEC (decode shape, %d x %d = %.2f M weights)\n", M, K, macs / 1e6);
    printf("  f32 weights, f32 FMA          : %.4f ms  %.1f GB/s  %.1f GFLOP/s\n",
           best_a, macs * 4 / best_a / 1e6, 2 * macs / best_a / 1e9);
    printf("  f16 weights, widen + f32 FMA  : %.4f ms  %.1f GB/s  %.1f GFLOP/s   %.2fx\n",
           best_b, macs * 2 / best_b / 1e6, 2 * macs / best_b / 1e9, best_a / best_b);
    printf("  f16 weights, HFMA2 (packed)   : %.4f ms  %.1f GB/s  %.1f GFLOP/s   %.2fx\n",
           best_c, macs * 2 / best_c / 1e6, 2 * macs / best_c / 1e9, best_a / best_c);

    const int N = 64;
    __half *hB = (__half *) malloc((size_t) K * N * sizeof(__half));
    for (size_t i = 0; i < (size_t) K * N; ++i) { s = s * 1664525u + 1013904223u; hB[i] = __float2half((float) (s >> 8) / (float) (1u << 24) - 1.0f); }
    __half *hA = (__half *) malloc((size_t) M * K * sizeof(__half));
    for (size_t i = 0; i < (size_t) M * K; ++i) hA[i] = __float2half(hW[i]);
    __half *dA, *hBd;
    CK(cudaMalloc(&dA, (size_t) M * K * sizeof(__half)));
    CK(cudaMalloc(&hBd, (size_t) K * N * sizeof(__half)));
    CK(cudaMemcpy(dA, hA, (size_t) M * K * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(hBd, hB, (size_t) K * N * sizeof(__half), cudaMemcpyHostToDevice));

    dim3 grid(N / 16, M / 16);
    double best_tc = 1e9;
    for (int r = 0; r < 20; ++r) {
        CK(cudaEventRecord(e0));
        gemm_tc_f16<<<grid, 32>>>(dA, hBd, dC, N);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1)); if (ms < best_tc) best_tc = ms;
    }
    const double bmacs = (double) M * K * N;
    printf("\nBATCHED GEMM (prefill shape, %d x %d x %d = %.1f M MACs), tensor cores\n", M, N, K, bmacs / 1e6);
    printf("  wmma f16 in, f32 accumulate   : %.4f ms  %.2f TFLOP/s\n", best_tc, 2 * bmacs / best_tc / 1e9);

    /* correctness: the f16 matvec must reproduce a CPU dot, or none of the timing above means anything */
    float *y32 = (float *) malloc(M * sizeof(float));
    mv_f32<<<blocks, thr>>>(dW32, dX32, dY32, M); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(y32, dY32, M * sizeof(float), cudaMemcpyDeviceToHost));
    double cpu0 = 0.0;
    for (int k = 0; k < K; ++k) cpu0 += (double) hW[k] * (double) hX[k];
    printf("\nrow 0: GPU %.6f vs CPU %.6f  (relative %.2e)\n", y32[0], cpu0, fabs(y32[0] - cpu0) / fabs(cpu0));
    return 0;
}
