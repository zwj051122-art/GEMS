"""Install guarded scan support in an isolated cuPDLPx v0.4.1 source copy."""

import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gems_s1"))
from prepare_solver import insert, prepare


RECOGNIZER = """
static bool gems_is_unit_prefix(const lp_problem_t *problem) {
    const int n = problem->num_constraints;
    if (n <= 0 || n != problem->num_variables ||
        static_cast<long long>(problem->constraint_matrix_num_nonzeros) != 1LL * n * (n + 1) / 2)
        return false;
    const int *ptr = problem->constraint_matrix_row_pointers;
    const int *columns = problem->constraint_matrix_col_indices;
    const double *values = problem->constraint_matrix_values;
    for (int row = 0; row < n; ++row) {
        if (ptr[row + 1] - ptr[row] != row + 1) return false;
        // cuPDLPx v0.4.1 canonicalizes columns within each CSR row.
        for (int k = ptr[row]; k < ptr[row + 1]; ++k) {
            if (columns[k] != k - ptr[row] || values[k] != 1.0) return false;
        }
    }
    return true;
}
"""


def patch(root):
    prepare(root)
    header = root / "internal/utils.h"
    declaration = (
        "void *gems_create_scan_ctx(cusparseHandle_t handle, const cu_sparse_matrix_csr_t *a,\n"
        "                           const cu_sparse_matrix_csr_t *at, const double *row_divisor,\n"
        "                           const double *col_divisor, cudaStream_t stream);\n\n"
    )
    code = header.read_text()
    header.write_text(insert(code, "void *cupdlpx_spmv_ctx_create(", declaration + "void *cupdlpx_spmv_ctx_create("))

    solver = root / "src/solver.cu"
    code = solver.read_text()
    code = insert(code, '#include "spectral_hooks.inc"', '#include "spectral_hooks.inc"\n' + RECOGNIZER)
    source = "    state->spmv_ctx = cupdlpx_spmv_ctx_create(state->sparse_handle,"
    code = insert(code, source, """    const bool want_scan = std::getenv("GEMS_R2_SCAN") != nullptr;
    if (want_scan && gems_is_unit_prefix(working_problem)) {
        state->spmv_ctx = gems_create_scan_ctx(state->sparse_handle, state->constraint_matrix,
            state->constraint_matrix_t, state->constraint_rescaling, state->variable_rescaling, state->stream);
    } else {
        if (want_scan) std::fprintf(stderr, "GEMS_R2,fallback,0\\n");
        else std::fprintf(stderr, "GEMS_R2,csr,0\\n");
    """ + source)
    code = insert(code, "state->dual_product);\n\n    create_reduction_storage",
                  "state->dual_product);\n    }\n\n    create_reduction_storage")
    solver.write_text(code)

    backend = root / "src/spmv_backend.cu"
    code = backend.read_text()
    code = insert(code, '#include "utils.h"', '#include "utils.h"\n\nstruct GemsScan;')
    code = insert(code, "    void *atx_plan;", "    void *atx_plan;\n    GemsScan *gems_scan;")
    code = insert(code, "void *cupdlpx_spmv_ctx_create(", '#include "scan_backend.inc"\n\nvoid *cupdlpx_spmv_ctx_create(')
    code = insert(code, "    cupdlpx_spmv_release(ctx->ax_descr", "    gems_scan_destroy(ctx->gems_scan);\n    cupdlpx_spmv_release(ctx->ax_descr")
    for vector, transpose in (("vec_ax_x", "false"), ("vec_atx_x", "true")):
        anchor = f"    CUSPARSE_CHECK(cusparseDnVecSetValues(ctx->{vector}, (void *)x));"
        code = insert(code, anchor,
                      f"    if (ctx->gems_scan) return gems_scan_multiply(ctx->gems_scan, x, y, {transpose});\n" + anchor)
    backend.write_text(code)
    shutil.copyfile(Path(__file__).with_name("scan_backend.inc"), root / "src/scan_backend.inc")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    patch(parser.parse_args().source)
