"""Add optional synchronized phase timing to a copy of cuPDLPx v0.4.1."""

import argparse
from pathlib import Path

from prepare_layout_probe import replace_once


def prepare(source):
    target = source / "src" / "solver.cu"
    code = target.read_text()
    code = '#include <chrono>\n#include <cstdlib>\n#include <cstdio>\n' + code
    code = replace_once(code, "    check_params_validity(params);", """    const bool trace_phases = std::getenv("GEMS_PHASES") != nullptr;
    auto now = std::chrono::steady_clock::now();
    const auto phase = [&](const char *name) {
        if (!trace_phases) return;
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto end = std::chrono::steady_clock::now();
        std::fprintf(stderr, "GEMS_PHASE,%s,%.9f\\n", name,
                     std::chrono::duration<double, std::milli>(end - now).count());
        now = std::chrono::steady_clock::now();
    };
    check_params_validity(params);""")
    markers = (
        ("    cupdlpx_presolve_info_t *presolve_info = NULL;", "preprocess_model"),
        ("    pdhg_solver_state_t *state = initialize_solver_state(working_problem, params, original_problem->objective_sense);", "presolve"),
        ("    initialize_step_size_and_primal_weight(state, params);", "initialize_state"),
        ("    sync_step_sizes_to_gpu(state);\n    if (params->active_set_boost)", "estimate_steps"),
        ("    state->start_time = clock();", "prepare_initial_residual"),
        ("    cupdlpx_result_t *result = create_result_from_state(state, &preprocessed_problem);", "iterate"),
        ("    pdhg_solver_state_free(state);\n    CUDA_CHECK(cudaGetLastError());", "extract_result_and_postsolve"),
        ("    free_preprocessed_problem(&preprocessed_problem, original_problem);\n    return result;", "release_state"),
    )
    for anchor, name in markers:
        code = replace_once(code, anchor, f'    phase("{name}");\n{anchor}')
    target.write_text(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    prepare(parser.parse_args().source)
