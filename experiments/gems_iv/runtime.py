"""Run a native candidate and independently check its original LP solution."""

import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter

import highspy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gems_iii"))
from lp import quality, write_mps


class Device:
    """Track the child process's NVML memory, including its CUDA context."""

    def __init__(self, index=0):
        import pynvml as nv

        nv.nvmlInit()
        self.nv = nv
        self.handle = nv.nvmlDeviceGetHandleByIndex(index)
        major, minor = nv.nvmlDeviceGetCudaComputeCapability(self.handle)
        self.features = dict(gpu_name=nv.nvmlDeviceGetName(self.handle),
                             gpu_compute=major + minor / 10,
                             gpu_mib=nv.nvmlDeviceGetMemoryInfo(self.handle).total / 2**20,
                             gpu_cores=nv.nvmlDeviceGetNumGpuCores(self.handle),
                             driver=nv.nvmlSystemGetDriverVersion())

    def track(self, pid, stop, readings):
        while not stop.is_set():
            for process in self.nv.nvmlDeviceGetComputeRunningProcesses(self.handle):
                if process.pid == pid and 0 < process.usedGpuMemory < 2**60:
                    readings.append(process.usedGpuMemory / 2**20)
            stop.wait(.005)


def highs_solve(lp, limit):
    model = highspy.HighsLp()
    model.num_row_, model.num_col_ = lp.a.shape
    model.col_cost_, model.col_lower_, model.col_upper_ = lp.cost, lp.lo, lp.hi
    model.row_lower_, model.row_upper_, model.offset_ = lp.row_lo, lp.row_hi, lp.offset
    a = lp.a.tocsc()
    model.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    model.a_matrix_.start_, model.a_matrix_.index_, model.a_matrix_.value_ = a.indptr, a.indices, a.data
    solver = highspy.Highs()
    for key, value in (("output_flag", False), ("threads", 1), ("time_limit", limit),
                       ("primal_feasibility_tolerance", 1e-8), ("dual_feasibility_tolerance", 1e-8)):
        if solver.setOptionValue(key, value) != highspy.HighsStatus.kOk:
            raise ValueError(f"Could not set HiGHS option {key}")
    if solver.passModel(model) != highspy.HighsStatus.kOk:
        raise ValueError("HiGHS rejected the model")
    start = perf_counter()
    solver.run()
    wall = (perf_counter() - start) * 1000
    result, info, status = solver.getSolution(), solver.getInfo(), solver.getModelStatus()
    return dict(primal=result.col_value, dual=result.row_dual, reduced_cost=result.col_dual,
                optimal=status == highspy.HighsModelStatus.kOptimal,
                termination=solver.modelStatusToString(status), iterations=info.simplex_iteration_count,
                api_wall_ms=wall, censored=status == highspy.HighsModelStatus.kTimeLimit)


def native_solve(probe, prepared, backend, initializer, local_rows, directory, limit, device):
    mps = directory / "candidate.mps"
    write_mps(prepared, mps)
    environ = {k: v for k, v in os.environ.items() if not k.startswith(("GEMS_", "OMP_NUM_THREADS"))}
    environ.update(GEMS_MODE=initializer, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if backend == "scan":
        environ["GEMS_R2_SCAN"] = "1"
    if backend == "fused":
        environ.update(GEMS_B2_COORD="fused", GEMS_B2_LOCAL_ROWS=str(local_rows))
    proc = subprocess.Popen([str(probe), str(mps), "0", "1", "isolated", str(limit)],
                            env=environ, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    done, readings = Event(), []
    sampler = Thread(target=device.track, args=(proc.pid, done, readings))
    sampler.start()
    process_timeout = False
    try:
        out, err = proc.communicate(timeout=limit + 20)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        process_timeout = True
    finally:
        done.set()
        sampler.join()
    (directory / "native.stdout").write_text(out, encoding="utf-8")
    (directory / "native.stderr").write_text(err, encoding="utf-8")
    parsed = [json.loads(s) for s in out.splitlines() if s.startswith("{")]
    lines = err.splitlines()
    steps = [s.split(",") for s in lines if s.startswith("GEMS_S1,")]
    layout = any(s.startswith("GEMS_B2_COORD,fused,") for s in lines) if backend == "fused" else (
        any(s.startswith(f"GEMS_R2,{backend},") for s in lines))
    if process_timeout or proc.returncode or len(parsed) != 2 or not layout:
        reason = "process_timeout" if process_timeout else "native_failed_or_unsupported_backend"
        result = dict(primal=None, dual=None, reduced_cost=None, optimal=False, termination=reason,
                      iterations=None, api_wall_ms=None, censored=process_timeout)
    else:
        result = parsed[1]
        result["censored"] = result["termination"] == 5
    return result, dict(peak_gpu_mib=max(readings, default=None), gpu_memory_samples=len(readings),
                        active_initializer=steps[-1][2] if steps else None,
                        power_iterations=int(steps[-1][3]) if steps else None, backend_verified=layout)


def execute(original, prepare, candidate, directory, args, device, reference=None, forced_limit=None):
    directory.mkdir(parents=True)
    start = perf_counter()
    prepared = prepare()
    if prepared.proof.get("verified") is not True:
        raise ValueError(f"Unverified candidate {candidate.name}")
    prepared_ms = (perf_counter() - start) * 1000
    limit = args.limit if forced_limit is None else forced_limit
    backend = candidate.backend
    if backend == "highs":
        raw = highs_solve(prepared.lp, limit)
        metrics = dict(peak_gpu_mib=None, gpu_memory_samples=0, active_initializer=None,
                       power_iterations=None, backend_verified=True)
    else:
        probe = args.coupled_probe if backend == "fused" else args.probe
        raw, metrics = native_solve(probe, prepared.lp, backend, candidate.initializer,
                                    prepared.local_rows, directory, limit, device)
    original_result = prepared.recover(raw) if raw["primal"] is not None else raw
    check = quality(original, original_result, reference)
    elapsed = (perf_counter() - start) * 1000
    if check["passes"]:
        np.savez_compressed(directory / "verified_solution.npz", **{key: original_result[key]
                            for key in ("primal", "dual", "reduced_cost")})
    proof = dict(prepared.proof)
    (directory / "proof.json").write_text(json.dumps(proof, indent=2, default=str), encoding="utf-8")
    return dict(candidate=candidate.name, backend=backend, requested_initializer=candidate.initializer,
                limit_s=limit, prepare_ms=prepared_ms, time_ms=elapsed, solve_ms=raw["api_wall_ms"],
                iterations=raw["iterations"], status=raw["termination"], censored=raw["censored"],
                transformed_rows=prepared.lp.a.shape[0], transformed_cols=prepared.lp.a.shape[1],
                transformed_nnz=prepared.lp.a.nnz, **metrics, **check)
