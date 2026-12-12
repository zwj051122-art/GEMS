#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime_api.h>
#include "cupdlpx.h"
#include "mps_parser.h"

using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

void vector_json(const double *values, int count) {
    if (!values) {
        std::printf("null");
        return;
    }
    std::printf("[");
    for (int i = 0; i < count; ++i) {
        std::printf("%s%.17g", i ? "," : "", values[i]);
    }
    std::printf("]");
}

int main(int argc, char **argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: native_probe MPS WARMUPS RUNS PRESOLVE\n");
        return 2;
    }
    const int warmups = std::atoi(argv[2]), runs = std::atoi(argv[3]);
    const auto startup = Clock::now();
    check(cudaFree(nullptr));
    check(cudaDeviceSynchronize());
    const auto init_ms = milliseconds(startup);
    const auto parse = Clock::now();
    lp_problem_t *problem = read_mps_file(argv[1]);
    const auto parse_ms = milliseconds(parse);
    if (!problem) return 2;

    pdhg_parameters_t params;
    set_default_parameters(&params);
    params.verbose = false;
    params.presolve = std::atoi(argv[4]) != 0;
    params.optimality_norm = NORM_TYPE_L_INF;
    params.termination_criteria.eps_optimal_relative = 1e-8;
    params.termination_criteria.eps_feasible_relative = 1e-8;
    params.termination_criteria.time_sec_limit = 20.0;
    std::printf("{\"init_ms\":%.9f,\"parse_ms\":%.9f}\n", init_ms, parse_ms);
    for (int i = -warmups; i < runs; ++i) {
        const auto solve = Clock::now();
        auto *result = solve_lp_problem(problem, &params);
        check(cudaDeviceSynchronize());
        const auto solve_ms = milliseconds(solve);
        if (!result) return 3;
        if (i >= 0) {
            std::printf("{\"api_wall_ms\":%.9f,\"legacy_runtime_ms\":%.9f,"
                        "\"presolve_reported_ms\":%.9f,\"iterations\":%d,"
                        "\"optimal\":%s,\"primal\":",
                        solve_ms, 1e3 * result->cumulative_time_sec,
                        1e3 * result->presolve_time, result->total_count,
                        result->termination_reason == TERMINATION_REASON_OPTIMAL ? "true" : "false");
            vector_json(result->primal_solution, problem->num_variables);
            std::printf(",\"dual\":");
            vector_json(result->dual_solution, problem->num_constraints);
            std::printf("}\n");
        }
        cupdlpx_result_free(result);
    }
    lp_problem_free(problem);
}
