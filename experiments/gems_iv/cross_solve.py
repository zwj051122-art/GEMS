"""Small full LP comparison using identical OpenCL PDHG and PC scaling across devices."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyopencl as cl

from rules import r3, sc1
from runtime import highs_solve
from lp import quality


WG = 128
STEP = .95


def device_setup(name):
    candidates = [d for p in cl.get_platforms() for d in p.get_devices(cl.device_type.GPU)
                  if name.casefold() in d.name.casefold()]
    if len(candidates) != 1:
        raise ValueError(f"Select a unique OpenCL GPU: {[d.name for d in candidates]}")
    device = candidates[0]
    if not device.double_fp_config or device.max_work_group_size < WG:
        raise ValueError("The test requires FP64 and at least 128 work items per group")
    started = perf_counter()
    context = cl.Context([device])
    queue = cl.CommandQueue(context, properties=cl.command_queue_properties.PROFILING_ENABLE)
    source = Path(__file__).with_suffix(".cl").read_bytes()
    program = cl.Program(context, source.decode()).build(options=["-cl-std=CL1.2"])
    return queue, cl.Kernel(program, "pdhg"), dict(
        gpu=device.name, platform=device.platform.name, driver=device.driver_version,
        fp64=int(device.double_fp_config), group_size=WG, step=STEP,
        kernel_sha256=hashlib.sha256(source).hexdigest(), context_build_ms=(perf_counter()-started)*1000)


def pc(lp):
    a = lp.a
    row_sums = np.asarray(abs(a).sum(axis=1)).ravel()
    col_sums = np.asarray(abs(a).sum(axis=0)).ravel()
    d = np.sqrt(np.where(row_sums < 1e-12, 1., row_sums))
    e = np.sqrt(np.where(col_sums < 1e-12, 1., col_sums))
    scaled = a.multiply(1/d[:, None]).multiply(1/e).tocsr()
    scaled.sort_indices()
    proof = sc1.certificate(a, scaled, True, 1)
    if proof["upper_bound"] is None or proof["upper_bound"] * STEP >= 1:
        raise ValueError(f"PC certificate did not bound the test operator: {proof}")
    return scaled, d, e, proof


def fingerprint(model):
    sha = hashlib.sha256()
    for item, fmt in ((model.a.shape, "<i8"), (model.a.indptr, "<i4"), (model.a.indices, "<i4"),
                      (model.a.data, "<f8"), (model.lo, "<f8"), (model.hi, "<f8"),
                      (model.row_lo, "<f8"), (model.row_hi, "<f8"), (model.cost, "<f8"), (model.offset, "<f8")):
        sha.update(np.asarray(item, dtype=fmt).tobytes())
    return sha.hexdigest()


def solver(args, queue, kernel, lp, original, form, reference):
    whole = perf_counter()
    scale_begin = perf_counter()
    a, d, e, proof = pc(lp)
    at = a.T.tocsr()
    dscale_ms = (perf_counter() - scale_begin)*1000
    nrow, ncol = a.shape
    if max(nrow, ncol) > WG:
        raise ValueError("One work group can hold at most 128 rows or columns")
    x, y = np.clip(np.zeros(ncol), lp.lo*e, lp.hi*e), np.zeros(nrow)

    def buffer(data):
        return cl.Buffer(queue.context, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR,
                         hostbuf=np.ascontiguousarray(data))

    stage = perf_counter()
    buffers = [buffer(v) for v in (a.indptr.astype(np.int32), a.indices.astype(np.int32), a.data,
                                  at.indptr.astype(np.int32), at.indices.astype(np.int32), at.data,
                                  lp.cost/e, lp.lo*e, lp.hi*e, lp.row_lo/d, lp.row_hi/d, x, y)]
    init_ms = (perf_counter() - stage)*1000
    kernel_ms = transfer_ms = verification_ms = 0.
    passes = False
    i = 0
    chunks = 0
    while i < args.max_iterations and not passes:
        steps = min(args.chunk, args.max_iterations-i)
        event = kernel(queue, (WG,), (WG,), *buffers, np.int32(nrow), np.int32(ncol), np.int32(steps), np.float64(STEP))
        event.wait()
        kernel_ms += (event.profile.end - event.profile.start)/1e6
        stage = perf_counter()
        cl.enqueue_copy(queue, x, buffers[-2], is_blocking=True)
        cl.enqueue_copy(queue, y, buffers[-1], is_blocking=True)
        transfer_ms += (perf_counter() - stage)*1000
        stage = perf_counter()
        primal, dual = x/e, -y/d
        solution = dict(primal=primal, dual=dual, reduced_cost=lp.cost-lp.a.T @ dual, optimal=True)
        restored = r3.recover(solution, "explicit", form, nrow)
        check = quality(original, restored, reference)
        passes = check["passes"]
        verification_ms += (perf_counter() - stage)*1000
        i += steps
        chunks += 1
    solve_e2e_ms = (perf_counter() - whole)*1000
    return dict(iterations=i, chunks=chunks, iteration_cap=args.max_iterations, phase_scaling_ms=dscale_ms,
                phase_buffer_setup_ms=init_ms, phase_kernel_ms=kernel_ms, phase_readback_ms=transfer_ms,
                phase_verification_ms=verification_ms, total_ms=solve_e2e_ms,
                pc_certificate=proof["certificate"], pc_upper_bound=proof["upper_bound"], **check)


def run(args):
    if args.chunk < 1 or args.max_iterations < 1 or args.repeats < 1 or any(not 1 <= t <= WG//2 for t in args.periods):
        raise ValueError("Use positive caps/repeats and between 1 and 64 periods")
    queue, kernel, environment = device_setup(args.device)
    args.output.mkdir(parents=True)
    (args.output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    print(f"Full-LP FP64 PDHG, {environment['gpu']}", flush=True)
    records = []
    for t in args.periods:
        for seed in args.seeds:
            model = r3.stock(t, seed)
            original = r3.materialize(model, "explicit")
            reference = highs_solve(original, 15.)
            if not reference["optimal"]:
                raise ValueError(f"HiGHS reference failed for {t}, {seed}")
            objective = float(original.cost @ reference["primal"] + original.offset)
            for repeat in range(-1, args.repeats):
                forms = ("explicit", "recurrence") if repeat % 2 == 0 else ("recurrence", "explicit")
                for form in forms:
                    started = perf_counter()
                    lp = r3.materialize(model, form)
                    model_ms = (perf_counter()-started)*1000
                    measured = solver(args, queue, kernel, lp, original, form, objective)
                    if repeat != -1:
                        records.append(dict(gpu=environment["gpu"], periods=t, seed=seed, repeat=repeat,
                                            formulation=form, original_sha256=fingerprint(original),
                                            candidate_sha256=fingerprint(lp), rows=lp.a.shape[0], cols=lp.a.shape[1],
                                            nnz=lp.a.nnz, reference=objective, formulation_ms=model_ms, **measured))
                        print(f"{t} periods seed={seed} repeat={repeat} {form}: {measured['iterations']} iterations, "
                              f"{measured['total_ms']:.2f} ms, passed={measured['passes']}", flush=True)
    with (args.output / "trials.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    if not all(row["passes"] for row in records):
        raise SystemExit("One or more full LP trials reached the iteration cap")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="")
    parser.add_argument("--periods", nargs="+", type=int, default=[16, 32])
    parser.add_argument("--seeds", nargs="+", type=int, default=[273, 991])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--chunk", type=int, default=200)
    parser.add_argument("--max-iterations", type=int, default=40000)
    run(parser.parse_args())
