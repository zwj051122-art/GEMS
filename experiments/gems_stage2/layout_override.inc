// Optional GEMS kernels for the measured Ax and A-transpose-x calls.
#include <stdexcept>
#include <vector>

struct GemsChunk {
    cusparseSpMatDescr_t matrix = nullptr;
    cusparseDnVecDescr_t x = nullptr, y = nullptr;
    int *ptr = nullptr;
    void *buffer = nullptr, *description = nullptr, *plan = nullptr;
};

struct GemsLayout {
    int rows, rows_per_block, cols_per_block;
    const int *ptr;
    int *column = nullptr;
    const double *value;
    std::vector<GemsChunk> chunks;
};

__global__ void gems_batched_csr(const int *ptr, const int *column, const double *value,
                                 const double *x, double *y, int rows, int rows_per_block,
                                 int cols_per_block) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const double *local_x = x + (row / rows_per_block) * cols_per_block;
    double total = 0.0;
    for (int i = ptr[row]; i < ptr[row + 1]; ++i) total += value[i] * local_x[column[i]];
    y[row] = total;
}

static GemsLayout *gems_layout(cusparseHandle_t handle, const cu_sparse_matrix_csr_t *a,
                               const double *x, double *y) {
    const char *mode = std::getenv("GEMS_LAYOUT");
    if (!mode) return nullptr;
    const bool separate = std::strcmp(mode, "separate") == 0;
    if (!separate && std::strcmp(mode, "batched") != 0) return nullptr;
    const char *setting = std::getenv("GEMS_BLOCKS");
    const int blocks = setting ? std::atoi(setting) : 0;
    if (blocks < 1 || a->num_rows % blocks || a->num_cols % blocks)
        throw std::runtime_error("unexpected block shape");
    auto *layout = new GemsLayout{a->num_rows, a->num_rows / blocks, a->num_cols / blocks,
                                  a->row_ptr, nullptr, a->val, {}};
    cudaStream_t stream;
    CUSPARSE_CHECK(cusparseGetStream(handle, &stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<int> ptr(a->num_rows + 1), column(a->num_nonzeros);
    CUDA_CHECK(cudaMemcpy(ptr.data(), a->row_ptr, ptr.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(column.data(), a->col_ind, column.size() * sizeof(int), cudaMemcpyDeviceToHost));
    for (int row = 0; row < a->num_rows; ++row) {
        const int start = (row / layout->rows_per_block) * layout->cols_per_block;
        for (int i = ptr[row]; i < ptr[row + 1]; ++i) {
            column[i] -= start;
            if (column[i] < 0 || column[i] >= layout->cols_per_block)
                throw std::runtime_error("coupling entry in a block-diagonal solve");
        }
    }
    CUDA_CHECK(cudaMalloc(&layout->column, column.size() * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(layout->column, column.data(), column.size() * sizeof(int),
                          cudaMemcpyHostToDevice));
    if (!separate) return layout;

    layout->chunks.resize(blocks);
    const int m = layout->rows_per_block, n = layout->cols_per_block;
    for (int k = 0; k < blocks; ++k) {
        auto &chunk = layout->chunks[k];
        const int begin = ptr[k * m], end = ptr[(k + 1) * m];
        std::vector<int> sub(ptr.begin() + k * m, ptr.begin() + (k + 1) * m + 1);
        for (int &entry : sub) entry -= begin;
        CUDA_CHECK(cudaMalloc(&chunk.ptr, sub.size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(chunk.ptr, sub.data(), sub.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUSPARSE_CHECK(cusparseCreateCsr(&chunk.matrix, m, n, end - begin, chunk.ptr,
                                       layout->column + begin, a->val + begin, CUSPARSE_INDEX_32I,
                                       CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
        CUSPARSE_CHECK(cusparseCreateDnVec(&chunk.x, n, (void *)(x + k * n), CUDA_R_64F));
        CUSPARSE_CHECK(cusparseCreateDnVec(&chunk.y, m, y + k * m, CUDA_R_64F));
        size_t size;
        cupdlpx_spmv_buffer_size(handle, chunk.matrix, chunk.x, chunk.y, &size);
        CUDA_CHECK(cudaMalloc(&chunk.buffer, size ? size : 1));
        cupdlpx_spmv_prepare(handle, chunk.matrix, chunk.x, chunk.y, chunk.buffer,
                             &chunk.description, &chunk.plan);
    }
    return layout;
}

static void gems_execute(cusparseHandle_t handle, GemsLayout *layout, const double *x, double *y) {
    if (layout->chunks.empty()) {
        cudaStream_t stream;
        CUSPARSE_CHECK(cusparseGetStream(handle, &stream));
        gems_batched_csr<<<(layout->rows + 255) / 256, 256, 0, stream>>>(
            layout->ptr, layout->column, layout->value, x, y, layout->rows,
            layout->rows_per_block, layout->cols_per_block);
        CUDA_CHECK(cudaGetLastError());
    } else {
        for (size_t k = 0; k < layout->chunks.size(); ++k) {
            const auto &chunk = layout->chunks[k];
            CUSPARSE_CHECK(cusparseDnVecSetValues(chunk.x, (void *)(x + k * layout->cols_per_block)));
            CUSPARSE_CHECK(cusparseDnVecSetValues(chunk.y, y + k * layout->rows_per_block));
            cupdlpx_spmv_execute(handle, chunk.matrix, chunk.x, chunk.y, chunk.buffer, chunk.plan);
        }
    }
}

static void gems_destroy(GemsLayout *layout) {
    if (!layout) return;
    for (const auto &chunk : layout->chunks) {
        cupdlpx_spmv_release(chunk.description, chunk.plan);
        CUSPARSE_CHECK(cusparseDestroyDnVec(chunk.x));
        CUSPARSE_CHECK(cusparseDestroyDnVec(chunk.y));
        CUSPARSE_CHECK(cusparseDestroySpMat(chunk.matrix));
        CUDA_CHECK(cudaFree(chunk.buffer));
        CUDA_CHECK(cudaFree(chunk.ptr));
    }
    CUDA_CHECK(cudaFree(layout->column));
    delete layout;
}
