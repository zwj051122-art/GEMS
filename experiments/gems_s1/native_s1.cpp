#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime_api.h>
#include "cupdlpx.h"
#include "mps_parser.h"

using Clock = std::chrono::steady_clock;

static double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

static void write_vector(const double *data, int size) {
    if (!data) {
        std::printf("null");
        return;
    }
    std::printf("[");
    for (int i = 0; i < size; ++i) std::printf("%s%.17g", i ? "," : "", data[i]);
    std::printf("]");
}

int main(int argc, char **argv) {
    if (argc != 5 && argc != 6) {
        std::fprintf(stderr, "usage: native_s1 MPS WARMUPS REPEATS isolated|default|no_pc [limit_sec]\n");
        return 2;
    }
    const auto startup = Clock::now();
    check(cudaFree(nullptr));
    check(cudaDeviceSynchronize());
    const auto init_ms = ms(startup);
    const auto parse = Clock::now();
    lp_problem_t *problem = read_mps_file(argv[1]);
    if (!problem) return 2;
    const auto parse_ms = ms(parse);

    pdhg_parameters_t params;
    set_default_parameters(&params);
    const bool defaults = std::strcmp(argv[4], "default") == 0;
    const bool disable_pc = std::strcmp(argv[4], "no_pc") == 0;
    params.verbose = false;
    params.presolve = defaults;
    params.active_set_boost = defaults;
    if (disable_pc) params.has_pock_chambolle_alpha = false;
    if (const char *value = std::getenv("GEMS_SC1_GEO")) params.geometric_mean_iterations = std::atoi(value);
    if (const char *value = std::getenv("GEMS_SC1_RUIZ")) params.l_inf_ruiz_iterations = std::atoi(value);
    if (const char *value = std::getenv("GEMS_SC1_ALPHA")) params.pock_chambolle_alpha = std::atof(value);
    if (const char *value = std::getenv("GEMS_SC1_ZERO_TOL")) params.matrix_zero_tol = std::atof(value);
    params.optimality_norm = NORM_TYPE_L_INF;
    params.termination_criteria.eps_optimal_relative = 1e-8;
    params.termination_criteria.eps_feasible_relative = 1e-8;
    params.termination_criteria.time_sec_limit = argc == 6 ? std::atof(argv[5]) : 20.0;
    const int warmups = std::atoi(argv[2]), repeats = std::atoi(argv[3]);
    std::printf("{\"init_ms\":%.9f,\"parse_ms\":%.9f,\"geo\":%d,\"ruiz\":%d,"
                "\"pc\":%s,\"alpha\":%.17g,\"presolve\":%s,\"asb\":%s,\"sv_maxiter\":%d,\"sv_tol\":%.17g}\n",
                init_ms, parse_ms, params.geometric_mean_iterations, params.l_inf_ruiz_iterations,
                params.has_pock_chambolle_alpha ? "true" : "false", params.pock_chambolle_alpha,
                params.presolve ? "true" : "false", params.active_set_boost ? "true" : "false",
                params.sv_max_iter, params.sv_tol);
    std::fflush(stdout);
    for (int i = -warmups; i < repeats; ++i) {
        const auto start = Clock::now();
        cupdlpx_result_t *result = solve_lp_problem(problem, &params);
        check(cudaDeviceSynchronize());
        const auto wall = ms(start);
        if (!result) return 3;
        if (i >= 0) {
            std::printf("{\"sample\":%d,\"api_wall_ms\":%.9f,\"iterations\":%d,\"termination\":%d,"
                        "\"optimal\":%s,\"native_primal\":%.17g,\"native_dual\":%.17g,"
                        "\"native_gap\":%.17g,\"primal\":", i, wall, result->total_count,
                        int(result->termination_reason),
                        result->termination_reason == TERMINATION_REASON_OPTIMAL ? "true" : "false",
                        result->relative_primal_residual, result->relative_dual_residual,
                        result->relative_objective_gap);
            write_vector(result->primal_solution, problem->num_variables);
            std::printf(",\"dual\":");
            write_vector(result->dual_solution, problem->num_constraints);
            std::printf(",\"reduced_cost\":");
            write_vector(result->reduced_cost, problem->num_variables);
            std::printf("}\n");
            std::fflush(stdout);
        }
        cupdlpx_result_free(result);
    }
    lp_problem_free(problem);
}
