"""Patch an isolated copy of the pinned cuPDLPx v0.4.1 source."""

import argparse
from pathlib import Path
import shutil


def insert(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected v0.4.1 source at {old!r}")
    return text.replace(old, new)


def prepare(root):
    internal = root / "internal/internal_types.h"
    internal.write_text(insert(internal.read_text(), "    void *spmv_ctx;",
                               "    void *spmv_ctx;\n    int gems_pc_flags;\n    double gems_pc_check_ms;"))
    pre = root / "src/preconditioner.cu"
    pre_text = '#include "spectral_hooks.inc"\n'  # Placed after the upstream headers.
    code = pre.read_text()
    location = code.index("#define SCALING_EPSILON")
    code = code[:location] + pre_text + code[location:]
    anchor = "#define GEOMETRIC_MEAN_MULTIPLIER_MAX 1e20"
    code = insert(code, anchor, anchor + """

// Bit 0 means a nonempty row/column has an invalid sum. Bit 1 means a clamp
// increases its scaling denominator, preserving the upper-bound certificate.
__global__ void gems_pc_check(const int *ptr, const double *sum, int n, int *flags) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || ptr[i] == ptr[i + 1]) return;
    const double v = sum[i];
    if (!isfinite(v) || v <= 0) atomicOr(flags, 1);
    else if (v < SCALING_EPSILON) atomicOr(flags, 2);
}
""")
    anchor = "        pock_chambolle_rescaling(state,"
    code = insert(code, anchor, '        gems_dump("before_pc", state->constraint_matrix);\n' + anchor)
    before = "    rescale_info->con_bound_rescale = 1.0;"
    code = insert(code, before, """    if (!params->has_pock_chambolle_alpha && std::getenv("GEMS_DUMP"))
        gems_dump("before_pc", state->constraint_matrix);
""" + before)
    start = code.index("static void pock_chambolle_rescaling(", code.index("static void pock_chambolle_rescaling(") + 1)
    stop = code.index("static void bound_objective_rescaling(", start)
    piece = code[start:stop]
    point = "    compute_csr_row_powsum_kernel<<<state->num_blocks_dual, THREADS_PER_BLOCK>>>"
    piece = insert(piece, point, """    int *flags = nullptr;
    double guard_submit = 0.0;
    state->gems_pc_flags = -1;
    if (alpha == 1.0 && (gems_mode() == 'C' || gems_mode() == 'D')) {
        auto start = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaMalloc(&flags, sizeof(int)));
        CUDA_CHECK(cudaMemset(flags, 0, sizeof(int)));
        guard_submit += gems_ms(start);
    }
""" + point)
    for dimension, ptr, sums, count in (
        ("dual", "constraint_matrix", "constraint_rescaling", "num_constraints"),
        ("primal", "constraint_matrix_t", "variable_rescaling", "num_variables"),
    ):
        point = f"    clamp_sqrt_and_accum_kernel<<<state->num_blocks_{dimension}, THREADS_PER_BLOCK>>>"
        piece = insert(piece, point, f"""    if (flags) {{
        auto start = std::chrono::steady_clock::now();
        gems_pc_check<<<state->num_blocks_{dimension}, THREADS_PER_BLOCK>>>(
            state->{ptr}->row_ptr, {sums}, state->{count}, flags);
        CUDA_CHECK(cudaGetLastError());
        guard_submit += gems_ms(start);
    }}
""" + point)
    piece = insert(piece, "    scale_problem(\n", """    if (flags) {
        auto start = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaMemcpy(&state->gems_pc_flags, flags, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(flags));
        state->gems_pc_check_ms = guard_submit + gems_ms(start);
    }
    scale_problem(
""")
    code = code[:start] + piece + code[stop:]
    pre.write_text(code)

    solver = root / "src/solver.cu"
    code = solver.read_text()
    index = code.index("static void initialize_step_size_and_primal_weight")
    code = code[:index] + '#include "spectral_hooks.inc"\n\n' + code[index:]
    signature = "initialize_step_size_and_primal_weight(pdhg_solver_state_t *state, const pdhg_parameters_t *params)"
    if code.count(signature) != 2:
        raise ValueError("Unexpected initial stepsize function")
    code = code.replace(signature, signature[:-1] + ", const lp_problem_t *problem)")
    code = insert(code, "    initialize_step_size_and_primal_weight(state, params);",
                  '    gems_dump("norm_input", state->constraint_matrix);\n'
                  '    initialize_step_size_and_primal_weight(state, params, working_problem);')
    code = insert(code, "    rescale_info_t *rescale_info = rescale_problem(params, state);",
                  '    state->gems_pc_flags = -1;\n'
                  '    gems_dump("unscaled", state->constraint_matrix);\n'
                  '    rescale_info_t *rescale_info = rescale_problem(params, state);')
    at = code.index(signature[:-1] + ", const lp_problem_t *problem)", code.index(signature[:-1] + ", const lp_problem_t *problem)") + 1)
    body = code.index("    if (state->constraint_matrix->num_nonzeros == 0)", at)
    code = code[:body] + """    const auto gems_start = std::chrono::steady_clock::now();
    const char mode = gems_mode();
    const bool pc_valid = params->has_pock_chambolle_alpha && params->pock_chambolle_alpha == 1.0
        && state->gems_pc_flags >= 0 && !(state->gems_pc_flags & 1)
        && state->constraint_matrix->num_nonzeros > 0;
    const bool balanced = mode == 'D' && pc_valid && state->gems_pc_flags == 0 && gems_balanced(problem);
    const char *offline = std::getenv("GEMS_OFFLINE_NORM");
    const double exact = offline ? std::atof(offline) : 0.0;
    const bool use_offline = mode == 'B' && std::isfinite(exact) && exact > 0;
    const bool use_bound = mode == 'C' && pc_valid;
    const bool use_certificate = mode == 'D' && balanced;
    double observed_norm = 0;
    int gems_pi = 0;
    const char *reason = "zero_matrix";
    if (use_offline || use_bound || use_certificate) {
        observed_norm = use_offline ? exact : 1.0;
        state->step_size = 0.998 / observed_norm;
        reason = use_offline ? "offline" : use_bound ? "pc_bound" : "pc_sign_certificate";
    }
    else """ + code[body:].lstrip()
    code = insert(code, "        sv_estimator_free(estimator);", """        sv_estimator_free(estimator);
        gems_pi = sv.iterations;
        observed_norm = sv.max_singular_value;
        reason = sv.status == SV_ESTIMATOR_CONVERGED ? "power_converged"
            : sv.status == SV_ESTIMATOR_DEGENERATE ? "power_degenerate" : "power_not_converged";""")
    at = code.index("    const auto gems_start")
    tail = code.index("    state->primal_weight", at)
    # Place telemetry before the weight calculation, outside the matrix export.
    block = code[at:tail]
    boundary = block.rfind("\n    ")
    # The weight assignment can sit within an if block. Emit before that block.
    weight = block.find("\n    if (params->bound_objective_rescaling)")
    if weight >= 0:
        boundary = weight
    else:
        boundary = len(block)
    telemetry = """
    std::fprintf(stderr, "GEMS_S1,%c,%s,%d,%.17g,%.17g,%.9f,%d,%.9f\\n",
        mode, reason, gems_pi, observed_norm, state->step_size, gems_ms(gems_start),
        state->gems_pc_flags, state->gems_pc_check_ms);
"""
    code = code[:at] + block[:boundary] + telemetry + block[boundary:] + code[tail:]
    solver.write_text(code)
    shutil.copyfile(Path(__file__).with_name("spectral_hooks.inc"), root / "src/spectral_hooks.inc")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    prepare(parser.parse_args().source)
