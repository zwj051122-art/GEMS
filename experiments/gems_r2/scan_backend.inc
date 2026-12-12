#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

struct GemsScan {
    int periods;
    const double *row_divisor;
    const double *col_divisor;
    cudaStream_t stream;
    double *input = nullptr, *prefix = nullptr;
    void *workspace = nullptr;
    size_t workspace_bytes = 0;
};

// The source uses M / (row_divisor * col_divisor) after scaling.
// Scale by the input side, then reverse the order for the transpose.
__global__ void gems_scan_input(const double *in, const double *divisor,
                                double *scratch, int n, bool reverse) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const int k = reverse ? n - 1 - i : i;
        scratch[i] = in[k] / divisor[k];
    }
}

__global__ void gems_scan_output(const double *scratch, const double *divisor,
                                 double *out, int n, bool reverse) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = scratch[reverse ? n - 1 - i : i] / divisor[i];
}

static void gems_scan_multiply(GemsScan *s, const double *x, double *y, bool transpose) {
    const double *from = transpose ? s->row_divisor : s->col_divisor;
    const double *to = transpose ? s->col_divisor : s->row_divisor;
    const int blocks = (s->periods + 255) / 256;
    gems_scan_input<<<blocks, 256, 0, s->stream>>>(x, from, s->input, s->periods, transpose);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(s->workspace, s->workspace_bytes,
                                            s->input, s->prefix, s->periods, s->stream));
    gems_scan_output<<<blocks, 256, 0, s->stream>>>(s->prefix, to, y, s->periods, transpose);
    CUDA_CHECK(cudaGetLastError());
}

static void gems_scan_destroy(GemsScan *s) {
    if (!s) return;
    CUDA_CHECK(cudaFree(s->workspace));
    CUDA_CHECK(cudaFree(s->prefix));
    CUDA_CHECK(cudaFree(s->input));
    delete s;
}

static void gems_scan_check(cusparseHandle_t handle, const cu_sparse_matrix_csr_t *a,
                            const cu_sparse_matrix_csr_t *at, GemsScan *scan) {
    const int n = scan->periods;
    const auto bytes = n * sizeof(double);
    double *x, *reference, *result;
    CUDA_CHECK(cudaMalloc(&x, bytes));
    CUDA_CHECK(cudaMalloc(&reference, bytes));
    CUDA_CHECK(cudaMalloc(&result, bytes));
    std::vector<double> host(n), expected(n), observed(n);
    for (int i = 0; i < n; ++i)
        host[i] = std::sin(0.137 * i) + 0.34 * std::cos(0.413 * i);
    CUDA_CHECK(cudaMemcpy(x, host.data(), bytes, cudaMemcpyHostToDevice));
    void *csr = cupdlpx_spmv_ctx_create(handle, a, at, x, reference, x, reference);
    auto measure = [&](bool transpose, bool prefix) {
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        auto multiply = [&]() {
            if (prefix) gems_scan_multiply(scan, x, result, transpose);
            else if (transpose) cupdlpx_spmv_ATx(handle, csr, x, reference);
            else cupdlpx_spmv_Ax(handle, csr, x, reference);
        };
        for (int i = 0; i < 5; ++i) multiply();
        CUDA_CHECK(cudaEventRecord(start, scan->stream));
        for (int i = 0; i < 100; ++i) multiply();
        CUDA_CHECK(cudaEventRecord(stop, scan->stream));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        return 10.0 * ms;  // microseconds per call
    };
    for (bool transpose : {false, true}) {
        const double csr_us = measure(transpose, false);
        const double scan_us = measure(transpose, true);
        CUDA_CHECK(cudaMemcpy(expected.data(), reference, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(observed.data(), result, bytes, cudaMemcpyDeviceToHost));
        double error = 0, limit_ratio = 0;
        for (int i = 0; i < n; ++i) {
            const double delta = std::abs(expected[i] - observed[i]);
            if (!std::isfinite(delta)) throw std::runtime_error("Nonfinite scan product");
            error = std::max(error, delta);
            limit_ratio = std::max(limit_ratio, delta / (1e-11 * (1 + std::abs(expected[i]))));
        }
        std::fprintf(stderr, "GEMS_R2_CHECK,%s,%.17g,%.17g,%.9f,%.9f\n",
                     transpose ? "ATx" : "Ax", error, limit_ratio, csr_us, scan_us);
        if (limit_ratio > 1) throw std::runtime_error("Scan and CSR products differ");
    }
    cupdlpx_spmv_ctx_destroy(csr);
    CUDA_CHECK(cudaFree(result));
    CUDA_CHECK(cudaFree(reference));
    CUDA_CHECK(cudaFree(x));
}

void *gems_create_scan_ctx(cusparseHandle_t handle, const cu_sparse_matrix_csr_t *a,
                           const cu_sparse_matrix_csr_t *at, const double *row_divisor,
                           const double *col_divisor, cudaStream_t stream) {
    auto *ctx = static_cast<cupdlpx_spmv_ctx_t *>(safe_calloc(1, sizeof(cupdlpx_spmv_ctx_t)));
    const int n = a->num_rows;
    auto *s = new GemsScan{n, row_divisor, col_divisor, stream};
    CUDA_CHECK(cudaMalloc(&s->input, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&s->prefix, n * sizeof(double)));
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, s->workspace_bytes, s->input, s->prefix,
                                            n, stream));
    CUDA_CHECK(cudaMalloc(&s->workspace, s->workspace_bytes ? s->workspace_bytes : 1));
    ctx->gems_scan = s;
    if (std::getenv("GEMS_R2_CHECK")) gems_scan_check(handle, a, at, s);
    const size_t storage = 2 * n * sizeof(double) + s->workspace_bytes;
    std::fprintf(stderr, "GEMS_R2,scan,%zu\n", storage);
    return ctx;
}
