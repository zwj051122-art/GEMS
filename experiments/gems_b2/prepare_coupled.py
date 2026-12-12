"""Add a measured local/coordination split to the cuPDLPx matvec context."""

import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gems_r2"))
from prepare_scan import insert, patch


def prepare(root):
    patch(root)
    header = root / "internal/utils.h"
    point = "void *gems_create_scan_ctx("
    header.write_text(insert(header.read_text(), point,
                             "void *gems_create_coordination_ctx(const cu_sparse_matrix_csr_t *a,\n"
                             "    const cu_sparse_matrix_csr_t *at, cudaStream_t stream, int local_rows, const char *mode);\n\n"
                             + point))
    solver = root / "src/solver.cu"
    code = solver.read_text()
    point = '    const bool want_scan = std::getenv("GEMS_R2_SCAN") != nullptr;'
    code = insert(code, point, point + '\n    const char *gems_coord = std::getenv("GEMS_B2_COORD");')
    point = '    } else {\n        if (want_scan) std::fprintf(stderr, "GEMS_R2,fallback,0\\n");'
    code = insert(code, point, """    } else if (gems_coord) {
        const char *local_rows = std::getenv("GEMS_B2_LOCAL_ROWS");
        state->spmv_ctx = gems_create_coordination_ctx(state->constraint_matrix, state->constraint_matrix_t,
            state->stream, local_rows ? std::atoi(local_rows) : 0, gems_coord);
""" + point)
    solver.write_text(code)

    backend = root / "src/spmv_backend.cu"
    code = backend.read_text()
    code = insert(code, "struct GemsScan;", "struct GemsScan;\nstruct GemsCoordination;")
    code = insert(code, "    GemsScan *gems_scan;", "    GemsScan *gems_scan;\n    GemsCoordination *gems_coordination;")
    code = insert(code, '#include "scan_backend.inc"', '#include "scan_backend.inc"\n#include "coupled_backend.inc"')
    code = insert(code, "    gems_scan_destroy(ctx->gems_scan);",
                  "    gems_scan_destroy(ctx->gems_scan);\n    gems_coordination_destroy(ctx->gems_coordination);")
    for transpose in ("false", "true"):
        point = f"    if (ctx->gems_scan) return gems_scan_multiply(ctx->gems_scan, x, y, {transpose});"
        code = insert(code, point, point +
                      f"\n    if (ctx->gems_coordination) return gems_coordination_multiply(ctx->gems_coordination, x, y, {transpose});")
    backend.write_text(code)
    shutil.copyfile(Path(__file__).with_name("coupled_backend.inc"), root / "src/coupled_backend.inc")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    prepare(parser.parse_args().source)
