#include <cstdlib>
#include <cstring>
#include <stdexcept>

struct GemsCoordination {
    const cu_sparse_matrix_csr_t *a, *at;
    cudaStream_t stream;
    int local_rows, mode;
    int *boundary = nullptr;
    double *left = nullptr, *right = nullptr;
};

static __device__ double gems_dot(const int *index, const double *val, const double *x,
                                  int begin, int end) {
    double result = 0;
    for (int k = begin; k < end; ++k) result += val[k] * x[index[k]];
    return result;
}

__global__ void gems_split_at(const int *ptr, const int *index, int *boundary,
                               int n, int local_rows, int *invalid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = ptr[i];
    while (j < ptr[i + 1] && index[j] < local_rows) ++j;
    boundary[i] = j;
    for (; j < ptr[i + 1]; ++j) {
        if (index[j] < local_rows) atomicOr(invalid, 1);
    }
}

__global__ void gems_plain_rows(const int *ptr, const int *index, const double *val,
                                 const double *x, double *y, int start, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = gems_dot(index, val, x, ptr[start+i], ptr[start+i+1]);
}

__global__ void gems_transposed_rows(const int *ptr, const int *index, const double *val,
                                      const int *cut, const double *x, double *y,
                                      int n, int segment, bool inplace) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (segment == 0) y[i] = gems_dot(index,val,x,ptr[i],cut[i]);
    else if (segment == 1) {
        const double s = gems_dot(index,val,x,cut[i],ptr[i+1]);
        y[i] = inplace ? y[i] + s : s;
    } else {
        y[i] = gems_dot(index,val,x,ptr[i],cut[i]) + gems_dot(index,val,x,cut[i],ptr[i+1]);
    }
}

__global__ void gems_join_rows(const double *l, const double *r, double *y,
                               int first, int total, bool add) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        if (add) y[i] = l[i] + r[i];
        else y[i] = i < first ? l[i] : r[i - first];
    }
}

static void gems_coordination_multiply(GemsCoordination *c, const double *x,
                                       double *y, bool transpose) {
    const auto grid = [](int m) { return (m + 255) / 256; };
    const bool split = c->mode == 1;
    const bool fused = c->mode == 3;
    if (transpose) {
        const auto *a = c->at;
        int n = a->num_rows;
        if (fused) {
            gems_transposed_rows<<<grid(n),256,0,c->stream>>>(
                a->row_ptr,a->col_ind,a->val,c->boundary,x,y,n,2,false);
        } else {
            gems_transposed_rows<<<grid(n),256,0,c->stream>>>(
                a->row_ptr,a->col_ind,a->val,c->boundary,x,split ? c->left : y,n,0,false);
            gems_transposed_rows<<<grid(n),256,0,c->stream>>>(
                a->row_ptr,a->col_ind,a->val,c->boundary,x,split ? c->right : y,n,1,!split);
            if (split) gems_join_rows<<<grid(n),256,0,c->stream>>>(c->left,c->right,y,n,n,true);
        }
    } else {
        const auto *a = c->a;
        int m = a->num_rows, first = c->local_rows;
        if (fused) {
            gems_plain_rows<<<grid(m),256,0,c->stream>>>(a->row_ptr,a->col_ind,a->val,x,y,0,m);
        } else {
            gems_plain_rows<<<grid(first),256,0,c->stream>>>(
                a->row_ptr,a->col_ind,a->val,x,split ? c->left : y,0,first);
            gems_plain_rows<<<grid(m-first),256,0,c->stream>>>(
                a->row_ptr,a->col_ind,a->val,x,split ? c->right : y+first,first,m-first);
            if (split) gems_join_rows<<<grid(m),256,0,c->stream>>>(c->left,c->right,y,first,m,false);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

static void gems_coordination_destroy(GemsCoordination *c) {
    if (!c) return;
    if (c->left) CUDA_CHECK(cudaFree(c->left));
    if (c->right) CUDA_CHECK(cudaFree(c->right));
    CUDA_CHECK(cudaFree(c->boundary));
    delete c;
}

void *gems_create_coordination_ctx(const cu_sparse_matrix_csr_t *a,
                                   const cu_sparse_matrix_csr_t *at,
                                   cudaStream_t stream, int local_rows, const char *mode) {
    const int choice = std::strcmp(mode, "split") == 0 ? 1 :
                       std::strcmp(mode, "direct") == 0 ? 2 :
                       std::strcmp(mode, "fused") == 0 ? 3 : 0;
    if (local_rows <= 0 || a->num_rows <= local_rows || !choice)
        throw std::runtime_error("invalid coupled-row split");
    auto *c = new GemsCoordination{a, at, stream, local_rows, choice};
    CUDA_CHECK(cudaMalloc(&c->boundary, at->num_rows * sizeof(int)));
    int *flag, invalid = 0;
    CUDA_CHECK(cudaMalloc(&flag, sizeof(int)));
    CUDA_CHECK(cudaMemsetAsync(flag, 0, sizeof(int), stream));
    gems_split_at<<<(at->num_rows + 255)/256,256,0,stream>>>(
        at->row_ptr, at->col_ind, c->boundary, at->num_rows, local_rows, flag);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(&invalid, flag, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(flag));
    if (invalid) {
        gems_coordination_destroy(c);
        throw std::runtime_error("transpose entries are not grouped by the specified row split");
    }
    if (choice == 1) {
        const auto bytes = std::max(a->num_rows, at->num_rows) * sizeof(double);
        CUDA_CHECK(cudaMalloc(&c->left, bytes));
        CUDA_CHECK(cudaMalloc(&c->right, bytes));
    }
    auto *ctx = static_cast<cupdlpx_spmv_ctx_t *>(safe_calloc(1, sizeof(cupdlpx_spmv_ctx_t)));
    ctx->gems_coordination = c;
    std::fprintf(stderr, "GEMS_B2_COORD,%s,%d\n", mode, local_rows);
    return ctx;
}
