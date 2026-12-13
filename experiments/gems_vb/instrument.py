"""Add read-only convergence checkpoints to the existing GEMS cuPDLPx build."""

import argparse
from pathlib import Path


def replace(text, anchor, value):
    if text.count(anchor) != 1:
        raise ValueError(f"Unexpected GEMS solver source at {anchor!r}")
    return text.replace(anchor, value)


TRACE = r'''
// Diagnostic model coordinates prior to postsolve. The probe disables presolve.
class GemsVBTrace {
    FILE *file = nullptr;
    std::vector<double> primal, dual;
    double overhead = 0.;
    std::chrono::steady_clock::time_point loop_start;
public:
    explicit GemsVBTrace(pdhg_solver_state_t *s) {
        const char *name = std::getenv("GEMS_VB_TRACE");
        if (!name) return;
        file = std::fopen(name, "wb");
        if (!file) throw std::runtime_error("Cannot open convergence trace");
        const int shape[] = {s->num_variables, s->num_constraints};
        const double bound_scales[] = {s->constraint_bound_rescaling, s->objective_vector_rescaling};
        primal.resize(shape[0]);
        dual.resize(shape[1]);
        CUDA_CHECK(cudaMemcpy(primal.data(), s->variable_rescaling, primal.size()*sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(dual.data(), s->constraint_rescaling, dual.size()*sizeof(double), cudaMemcpyDeviceToHost));
        emit(shape, 2);
        emit(bound_scales, 2);
        emit(primal.data(), primal.size());
        emit(dual.data(), dual.size());
    }
    ~GemsVBTrace() { if (file) std::fclose(file); }
    template <typename T> void emit(const T *data, size_t size) {
        if (std::fwrite(data, sizeof(T), size, file) != size)
            throw std::runtime_error("Cannot write convergence trace");
    }
    bool enabled() const { return file != nullptr; }
    void begin() { loop_start = std::chrono::steady_clock::now(); overhead = 0.; }
    double compute_ms() const { return gems_ms(loop_start) - overhead; }
    void sample(pdhg_solver_state_t *s) {
        if (!file) return;
        const auto start = std::chrono::steady_clock::now();
        const int iteration[] = {static_cast<int>(s->total_count), static_cast<int>(s->inner_count)};
        const double stats[] = {s->relative_primal_residual, s->relative_dual_residual, s->relative_objective_gap,
                                s->fixed_point_error, s->step_size, s->primal_weight, compute_ms()};
        CUDA_CHECK(cudaMemcpy(primal.data(), s->pdhg_primal_solution, primal.size()*sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(dual.data(), s->pdhg_dual_solution, dual.size()*sizeof(double), cudaMemcpyDeviceToHost));
        emit(iteration, 2);
        emit(stats, 7);
        emit(primal.data(), primal.size());
        emit(dual.data(), dual.size());
        overhead += gems_ms(start);
    }
};
'''


def prepare(root, native, output_probe):
    solver = root / "src/solver.cu"
    code = solver.read_text()
    anchor = '#include "spectral_hooks.inc"'
    code = replace(code, anchor, anchor + "\n" + TRACE)
    anchor = "    pdhg_solver_state_t *state = initialize_solver_state(working_problem, params, original_problem->objective_sense);"
    code = replace(code, anchor, "    const auto vb_setup = std::chrono::steady_clock::now();\n" + anchor)
    anchor = "    state->start_time = clock();\n    bool do_restart = false;"
    code = replace(code, anchor, '''    GemsVBTrace trace(state);
    if (trace.enabled()) std::fprintf(stderr, "GEMS_VB_SETUP,%.9f,%d\\n", gems_ms(vb_setup), params->termination_evaluation_frequency);
    trace.begin();
    trace.sample(state);
''' + anchor)
    anchor = "        bool terminated = state->termination_reason != TERMINATION_REASON_UNSPECIFIED;"
    code = replace(code, anchor, anchor + "\n        trace.sample(state);")
    anchor = "    if (graphExec)\n    {\n        CUDA_CHECK(cudaGraphExecDestroy(graphExec));"
    code = replace(code, anchor, '''    if (trace.enabled()) std::fprintf(stderr, "GEMS_VB_LOOP,%.9f\\n", trace.compute_ms());
''' + anchor)
    solver.write_text(code)
    preconditioner = root / "src/preconditioner.cu"
    code = preconditioner.read_text()
    anchor = "    if (params->l_inf_ruiz_iterations > 0)"
    code = replace(code, anchor, '''    if (std::getenv("GEMS_VB_SCALE_STAGES"))
        gems_dump("before_ruiz", state->constraint_matrix);
''' + anchor)
    preconditioner.write_text(code)
    source = native.read_text()
    anchor = "    params.verbose = false;"
    source = replace(source, anchor, anchor + '''
    if (const char *value = std::getenv("GEMS_VB_ITERS")) params.termination_criteria.iteration_limit = std::atoi(value);
    if (const char *value = std::getenv("GEMS_VB_EVAL")) params.termination_evaluation_frequency = std::atoi(value);
    if (std::getenv("GEMS_VB_NO_BOUND_SCALE")) params.bound_objective_rescaling = false;
''')
    output_probe.write_text(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.native, args.output)
