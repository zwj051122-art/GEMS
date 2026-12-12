#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

static char gems_mode() {
    const char *mode = std::getenv("GEMS_MODE");
    return mode ? mode[0] : 'A';
}

static double gems_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

// A signed bipartite graph is balanced iff row and column signs can make
// every nonzero positive. Path compression retains parity to the root.
class GemsSignForest {
    std::vector<int> parent, rank, parity;
public:
    explicit GemsSignForest(int size) : parent(size), rank(size), parity(size) {
        std::iota(parent.begin(), parent.end(), 0);
    }
    int root(int item) {
        if (parent[item] != item) {
            const int old = parent[item];
            parent[item] = root(old);
            parity[item] ^= parity[old];
        }
        return parent[item];
    }
    bool link(int row, int col, int sign) {
        int r = root(row), c = root(col);
        const int join = parity[row] ^ parity[col] ^ sign;
        if (r == c) return join == 0;
        if (rank[r] < rank[c]) std::swap(r, c);
        parent[c] = r;
        parity[c] = join;
        if (rank[r] == rank[c]) ++rank[r];
        return true;
    }
};

static bool gems_balanced(const lp_problem_t *problem) {
    const double *val = problem->constraint_matrix_values;
    const int count = problem->constraint_matrix_num_nonzeros;
    bool has_negative = false, has_nonzero = false;
    for (int i = 0; i < count; ++i) {
        if (!std::isfinite(val[i])) return false;
        has_negative |= val[i] < 0;
        has_nonzero |= val[i] != 0;
    }
    if (!has_negative) return has_nonzero;
    const int m = problem->num_constraints;
    const int *ptr = problem->constraint_matrix_row_pointers;
    const int *col = problem->constraint_matrix_col_indices;
    GemsSignForest forest(m + problem->num_variables);
    for (int i = 0; i < m; ++i) {
        for (int j = ptr[i]; j < ptr[i + 1]; ++j) {
            if (val[j] != 0 && !forest.link(i, m + col[j], val[j] < 0)) return false;
        }
    }
    return has_nonzero;
}

// Capture the exact device arrays outside timed runs. Compact binary CSR:
// int32 m,n,nnz; int32 indptr[m+1], indices[nnz]; float64 values[nnz].
static void gems_dump(const char *name, const cu_sparse_matrix_csr_t *a) {
    const char *directory = std::getenv("GEMS_DUMP");
    if (!directory) return;
    const auto path = std::string(directory) + "/" + name + ".csr";
    FILE *file = std::fopen(path.c_str(), "wb");
    if (!file) throw std::runtime_error("Cannot open " + path);
    const int shape[] = {a->num_rows, a->num_cols, a->num_nonzeros};
    std::vector<int> ptr(a->num_rows + 1), col(a->num_nonzeros);
    std::vector<double> val(a->num_nonzeros);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(ptr.data(), a->row_ptr, ptr.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(col.data(), a->col_ind, col.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(val.data(), a->val, val.size() * sizeof(double), cudaMemcpyDeviceToHost));
    const bool good = std::fwrite(shape, sizeof(int), 3, file) == 3
        && std::fwrite(ptr.data(), sizeof(int), ptr.size(), file) == ptr.size()
        && std::fwrite(col.data(), sizeof(int), col.size(), file) == col.size()
        && std::fwrite(val.data(), sizeof(double), val.size(), file) == val.size();
    if (std::fclose(file) || !good) throw std::runtime_error("Cannot write " + path);
}
