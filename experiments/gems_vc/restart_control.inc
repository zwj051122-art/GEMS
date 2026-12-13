#include <fstream>
#include <iomanip>
#include <memory>

#include "common_merit.inc"

struct GemsVCFeedback {
    double primal_dist = NAN, dual_dist = NAN, ratio = NAN, trial = NAN;
    double error = NAN, integral = NAN;
    const char *branch = "none";
};

static int vc_cadence(const char *key, int interval) {
    const char *value = std::getenv(key);
    const int cadence = value ? std::atoi(value) : interval;
    if (cadence < interval || cadence % interval)
        throw std::runtime_error("GEMS C1 cadence must be a positive multiple of the CUDA window");
    return cadence;
}

class GemsVCControl {
    std::ofstream checks;
    std::ofstream snapshots;
    std::unique_ptr<GemsVCCommon> common;
    std::vector<double> buffer;
    double best = NAN;
    std::string mode = "native";
    int period = 1000;
    int restart_cadence;

    void snapshot(const double *device, size_t count, cudaStream_t stream) {
        CUDA_CHECK(cudaMemcpyAsync(buffer.data(), device, count * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        snapshots.write(reinterpret_cast<const char *>(buffer.data()), count * sizeof(double));
        if (!snapshots) throw std::runtime_error("Cannot write GEMS C1 restart state");
    }

public:
    GemsVCControl(pdhg_solver_state_t *s, int interval): restart_cadence(vc_cadence("GEMS_VC_RESTART_EVAL", interval)) {
        if (const char *value = std::getenv("GEMS_VC_RESTART")) mode = value;
        if (const char *value = std::getenv("GEMS_VC_PERIOD")) period = std::atoi(value);
        if (mode != "native" && mode != "off" && mode != "periodic" && mode != "merit")
            throw std::runtime_error("Unknown GEMS C1 restart policy");
        if (mode == "periodic" && (period < restart_cadence || period % restart_cadence))
            throw std::runtime_error("Restart period must be a positive multiple of the restart check cadence");
        if (mode == "merit") {
            const char *model = std::getenv("GEMS_VC_MERIT_MODEL");
            if (!model) throw std::runtime_error("GEMS C1 merit policy requires the original model");
            common.reset(new GemsVCCommon(model, s));
            best = common->evaluate(s);
        }
        if (const char *path = std::getenv("GEMS_VC_CHECKS")) {
            checks.open(path);
            if (!checks) throw std::runtime_error("Cannot open GEMS C1 check log");
            checks << std::setprecision(17)
                   << "iteration,inner,terminated,stop_reason,restart_reason,fixed_error,reference_fixed_error,"
                   << "previous_fixed_error,merit,best_previous_merit,weight_before,weight_after,step_before,"
                   << "step_after,primal_distance,dual_distance,residual_ratio,raw_new_weight,pid_error,"
                   << "pid_integral,weight_branch,best_weight_before,best_weight_after,inner_after\n";
        }
        if (const char *path = std::getenv("GEMS_VC_RESTART_STATES")) {
            snapshots.open(path, std::ios::binary);
            if (!snapshots) throw std::runtime_error("Cannot open GEMS C1 restart states");
            buffer.resize(std::max(s->num_variables, s->num_constraints));
        }
    }

    bool check(pdhg_solver_state_t *s, const pdhg_parameters_t *p, bool terminated) {
        double merit = NAN, best_before = best;
        const double previous_fixed = s->last_trial_fixed_point_error;
        const double initial_fixed = s->initial_fixed_point_error;
        const int inner = s->inner_count;
        const double weight = s->primal_weight, step = s->step_size, best_weight = s->best_primal_weight;
        const bool eligible = s->total_count % restart_cadence == 0;
        if (common && eligible) {
            merit = common->evaluate(s);
            best = fmin(best, merit);
        }
        const char *reason = "none";
        if (!terminated && eligible) {
            if (mode == "native" && should_do_adaptive_restart(s, &p->restart_params, restart_cadence))
                reason = s->last_restart_reason;
            else if (mode == "periodic" && inner == period)
                reason = "fixed period";
            else if (common && merit < best_before && best_before - merit > 1e-15)
                reason = "original merit improved";
        }
        GemsVCFeedback feedback;
        const bool restart = std::string(reason) != "none";
        if (restart) {
            s->last_restart_reason = reason;
            if (snapshots.is_open()) {
                const int at = s->total_count;
                snapshots.write(reinterpret_cast<const char *>(&at), sizeof(int));
                snapshot(s->initial_primal_solution, s->num_variables, s->stream);
                snapshot(s->initial_dual_solution, s->num_constraints, s->stream);
                snapshot(s->current_primal_solution, s->num_variables, s->stream);
                snapshot(s->current_dual_solution, s->num_constraints, s->stream);
            }
            perform_restart(s, p, &feedback);
            if (snapshots.is_open()) {
                snapshot(s->current_primal_solution, s->num_variables, s->stream);
                snapshot(s->current_dual_solution, s->num_constraints, s->stream);
            }
        }
        if (checks.is_open()) {
            checks << s->total_count << ',' << inner << ',' << terminated << ',' << int(s->termination_reason) << ','
                   << reason << ',' << s->fixed_point_error << ',' << initial_fixed << ',' << previous_fixed << ','
                   << merit << ',' << best_before << ',' << weight << ',' << s->primal_weight << ',' << step << ','
                   << s->step_size << ',' << feedback.primal_dist << ',' << feedback.dual_dist << ',' << feedback.ratio
                   << ',' << feedback.trial << ',' << feedback.error << ',' << feedback.integral << ',' << feedback.branch
                   << ',' << best_weight << ',' << s->best_primal_weight << ',' << s->inner_count << '\n';
            if (!checks) throw std::runtime_error("Cannot write GEMS C1 check log");
        }
        return restart;
    }
};
