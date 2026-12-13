"""Add independent restart/weight controls to the V1-B dense trace build."""

import argparse
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gems_vb"))
from instrument import replace


def patch(source):
    path = source / "src/solver.cu"
    code = path.read_text()
    declaration = "void perform_restart(pdhg_solver_state_t *state, const pdhg_parameters_t *params)"
    if code.count(declaration) != 2:
        raise ValueError("Unexpected GEMS restart implementation")
    code = code.replace(declaration, declaration[:-1] + ", GemsVCFeedback *feedback)")
    code = replace(code, declaration[:-1] + ", GemsVCFeedback *feedback);",
                   "struct GemsVCFeedback;\n" + declaration[:-1] + ", GemsVCFeedback *feedback);")
    code = replace(code, '#include "spectral_hooks.inc"',
                   '#include "spectral_hooks.inc"\n#include "restart_control.inc"')
    code = replace(code, "*vb_dense_y = nullptr;", "*vb_dense_y = nullptr, *vc_dense_slack = nullptr;")
    code = replace(code, "std::vector<double> x, y;", "std::vector<double> x, y, slack;")
    code = replace(code, "        x.resize(n*width); y.resize(m*width);", '''        CUDA_CHECK(cudaMalloc(&vc_dense_slack, n*width*sizeof(double)));
        x.resize(n*width); y.resize(m*width); slack.resize(n*width);''')
    code = replace(code, "        vb_dense_x = nullptr; vb_dense_y = nullptr;", '''        cudaFree(vc_dense_slack);
        vb_dense_x = nullptr; vb_dense_y = nullptr; vc_dense_slack = nullptr;''')
    anchor = "        CUDA_CHECK(cudaMemcpyAsync(vb_dense_x+n*(k-1), s->pdhg_primal_solution, n*sizeof(double), cudaMemcpyDeviceToDevice, s->stream));"
    code = replace(code, anchor, anchor + '''
        CUDA_CHECK(cudaMemcpyAsync(vc_dense_slack+n*(k-1), s->dual_slack, n*sizeof(double), cudaMemcpyDeviceToDevice, s->stream));''')
    anchor = "        CUDA_CHECK(cudaMemcpy(y.data(), vb_dense_y, y.size()*sizeof(double), cudaMemcpyDeviceToHost));"
    code = replace(code, anchor, anchor + '''
        CUDA_CHECK(cudaMemcpy(slack.data(), vc_dense_slack, slack.size()*sizeof(double), cudaMemcpyDeviceToHost));''')
    code = replace(code, "std::fwrite(y.data(), sizeof(double), y.size(), file) != y.size())",
                   "std::fwrite(y.data(), sizeof(double), y.size(), file) != y.size() ||\n"
                   "            std::fwrite(slack.data(), sizeof(double), slack.size(), file) != slack.size())")
    marker = "__global__ void compute_next_primal_solution_kernel(double *__restrict__ vb_slot, "
    if code.count(marker) != 2:
        raise ValueError("Unexpected dense primal kernel")
    code = code.replace(marker, marker + "double *__restrict__ vc_slack_slot, ")
    code = replace(code, "        if (vb_slot) vb_slot[i] = temp_proj;", '''        if (vb_slot) {
            vb_slot[i] = temp_proj;
            vc_slack_slot[i] = (temp_proj - temp) / step_size;
        }''')
    anchor = "            vb_dense_x ? vb_dense_x + (k_offset-1)*state->num_variables : nullptr,"
    code = replace(code, anchor, anchor + '''
            vc_dense_slack ? vc_dense_slack + (k_offset-1)*state->num_variables : nullptr,''')
    anchor = "    trace.sample(state);\n    state->start_time = clock();"
    code = replace(code, anchor, '''    trace.sample(state);
    GemsVCControl control(state, params->termination_evaluation_frequency);
    const int stop_cadence = vc_cadence("GEMS_VC_STOP_EVAL", params->termination_evaluation_frequency);
    if (std::getenv("GEMS_VC_STOP_EVAL") && params->termination_criteria.iteration_limit % stop_cadence)
        throw std::runtime_error("Iteration cap must be a multiple of the terminal check cadence");
    state->start_time = clock();''')
    anchor = "        check_termination_criteria(state, &params->termination_criteria);"
    code = replace(code, anchor, "        if (state->total_count % stop_cadence == 0)\n    " + anchor)
    anchor = '''        else if (!terminated &&
                 should_do_adaptive_restart(state, &params->restart_params, params->termination_evaluation_frequency))
        {
            perform_restart(state, params);
            do_restart = true;
        }'''
    code = replace(code, anchor, '''        else if (control.check(state, params, terminated))
        {
            do_restart = true;
        }''')
    anchor = "    if (primal_dist > 1e-16 && dual_dist > 1e-16 && primal_dist < 1e12 && dual_dist < 1e12 && ratio_infeas > 1e-8 &&"
    code = replace(code, anchor, '''    feedback->primal_dist = primal_dist;
    feedback->dual_dist = dual_dist;
    feedback->ratio = ratio_infeas;
    const char *fixed = std::getenv("GEMS_VC_FIXED_WEIGHT");
    if (fixed) {
        feedback->branch = "fixed";
    } else
''' + anchor)
    anchor = "        state->primal_weight_last_error = error;"
    code = replace(code, anchor, anchor + '''
        feedback->error = error;
        feedback->branch = "pid";''')
    anchor = "        state->primal_weight = state->best_primal_weight;"
    code = replace(code, anchor, '        feedback->branch = "best_weight_fallback";\n' + anchor)
    anchor = "    double primal_dual_residual_gap = fabs(log10(state->relative_dual_residual / state->relative_primal_residual));"
    code = replace(code, anchor, '''    feedback->trial = state->primal_weight;
    feedback->integral = state->primal_weight_error_sum;
    if (std::getenv("GEMS_VC_CLAMP_WEIGHT"))
        state->primal_weight = fmax(1e-2, fmin(1e2, state->primal_weight));
\n''' + anchor)
    anchor = "    state->best_primal_weight = state->primal_weight;\n}\n\n// Sizes the reduction workspace"
    code = replace(code, anchor, '''    const char *initial = std::getenv("GEMS_VC_FIXED_WEIGHT");
    if (!initial) initial = std::getenv("GEMS_VC_INITIAL_WEIGHT");
    if (initial) {
        state->primal_weight = std::atof(initial);
        if (!std::isfinite(state->primal_weight) || state->primal_weight <= 0.)
            throw std::runtime_error("Invalid GEMS C1 initial weight");
    }
''' + anchor)
    path.write_text(code)
    for name in ("common_merit.inc", "restart_control.inc"):
        shutil.copyfile(HERE / name, path.parent / name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    patch(ap.parse_args().source)
