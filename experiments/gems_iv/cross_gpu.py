"""Compare identical FP64 OpenCL operators on two GPU architectures."""

import argparse
from collections import defaultdict
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import pyopencl as cl
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gems_iii"))
from lp import read_mps
from sc1 import certificate


WG = 128


class OpenCL:
    def __init__(self, device_name):
        devices = [d for platform in cl.get_platforms() for d in platform.get_devices(cl.device_type.GPU)
                   if device_name.casefold() in d.name.casefold()]
        if len(devices) != 1:
            raise ValueError(f"Select one OpenCL GPU, found {[d.name for d in devices]}")
        self.device = devices[0]
        if self.device.max_work_group_size < WG or not self.device.double_fp_config:
            raise ValueError("The comparison needs OpenCL FP64 and 128-thread workgroups")
        self.context = cl.Context(devices)
        self.queue = cl.CommandQueue(self.context, properties=cl.command_queue_properties.PROFILING_ENABLE)
        source = Path(__file__).with_suffix(".cl").read_text()
        program = cl.Program(self.context, source).build(options=["-cl-std=CL1.2", f"-DWG={WG}"])
        self.kernels = {k.function_name: k for k in program.all_kernels()}
        self.kernel_sha256 = hashlib.sha256(source.encode()).hexdigest()

    def buffer(self, array):
        data = np.ascontiguousarray(array)
        return cl.Buffer(self.context, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=data)

    def empty(self, elements):
        return cl.Buffer(self.context, cl.mem_flags.READ_WRITE, size=8 * elements)

    def read(self, buffer, elements):
        result = np.empty(elements, dtype=np.float64)
        cl.enqueue_copy(self.queue, result, buffer, is_blocking=True)
        return result

    def write(self, buffer, array):
        cl.enqueue_copy(self.queue, buffer, np.ascontiguousarray(array), is_blocking=True)

    def csr(self, matrix):
        return tuple(self.buffer(array) for array in (
            matrix.indptr.astype(np.int32, copy=False), matrix.indices.astype(np.int32, copy=False), matrix.data))

    def launch(self, name, work, *args):
        rounded = ((work + WG - 1) // WG * WG,)
        return self.kernels[name](self.queue, rounded, (WG,), *(
            np.int32(value) if isinstance(value, (int, np.integer)) else value for value in args))

    def multiply(self, name, matrix, x, y, rows):
        return self.launch(name, rows * WG if name == "csr_group" else rows, *matrix, x, y, rows)


def fingerprint(matrix):
    sha = hashlib.sha256()
    for values, dtype in ((matrix.shape, "<i8"), (matrix.indptr, "<i4"),
                          (matrix.indices, "<i4"), (matrix.data, "<f8")):
        sha.update(np.asarray(values, dtype=dtype).tobytes())
    return sha.hexdigest()


def trial(args, gpu, meta, variant, operation, results, answer=None, reset=None):
    for iteration in range(-args.warmups, args.repeats):
        if reset is not None:
            reset()
        start = perf_counter()
        events = operation()
        events[-1].wait()
        wall_us = (perf_counter() - start) * 1e6
        if iteration < 0:
            continue
        error = None if answer is None else answer()
        results.append(dict(**meta, variant=variant, repeat=iteration,
                            gpu_us=(events[-1].profile.end - events[0].profile.start) / 1000,
                            gpu_active_us=sum(e.profile.end - e.profile.start for e in events) / 1000,
                            wall_us=wall_us, launches=len(events), max_abs_error=error))


def verify(gpu, output, expected):
    actual = gpu.read(output, len(expected))
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
    return float(np.max(np.abs(actual - expected)))


def metadata(workload, case, direction, a):
    return dict(workload=workload, case=case, direction=direction, rows=a.shape[0],
                cols=a.shape[1], nnz=a.nnz, matrix_sha256=fingerprint(a))


def coupling_cases(args, gpu, results):
    with (args.b3_dir / "structures.csv").open(newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["case"].startswith("train-k64-rho0.05-")]
    if len(rows) != 5:
        raise ValueError("Expected five GEMS-III 5% B3 cases")
    records = []
    for row in rows:
        a = read_mps(args.b3_dir / row["case"] / "original.mps").a
        cut = int(row["cols"]) // 2
        local, coordination = a[:cut], a[cut:]
        if coordination.nnz != int(row["coupling_nnz"]):
            raise ValueError("B3 archived coupling split disagrees with the topology record")
        for direction in ("Ax", "ATx"):
            reverse = int(direction == "ATx")
            full, left, right = ((m.T.tocsr() for m in (a, local, coordination)) if reverse
                                 else (a, local, coordination))
            x = np.random.default_rng(int(row["seed"]) + 74).uniform(-1, 1, full.shape[1])
            lx, rx = (x[:cut], x[cut:]) if reverse else (x, x)
            d_full, d_left, d_right = (gpu.csr(m) for m in (full, left, right))
            d_x, d_lx, d_rx = (gpu.buffer(v) for v in (x, lx, rx))
            d_y, d_yl, d_yr = (gpu.empty(m.shape[0]) for m in (full, left, right))
            meta = metadata("B3", row["topology"], direction, a)
            expected = full @ x

            def split():
                return [gpu.multiply("csr_rows", d_left, d_lx, d_yl, left.shape[0]),
                        gpu.multiply("csr_rows", d_right, d_rx, d_yr, right.shape[0]),
                        gpu.launch("split_merge", full.shape[0], d_yl, d_yr, d_y, cut, full.shape[0], reverse)]

            def fused():
                return [gpu.launch("fused", full.shape[0], *d_left, *d_right, d_lx, d_rx, d_y,
                                   cut, full.shape[0], reverse)]

            for name, operation in (
                    ("whole_csr_rows", lambda: [gpu.multiply("csr_rows", d_full, d_x, d_y, full.shape[0])]),
                    ("split_csr_merge", split), ("fused_local_coupling", fused)):
                trial(args, gpu, meta, name, operation, results, lambda: verify(gpu, d_y, expected))
        records.append(dict(topology=row["topology"], matrix_sha256=fingerprint(a), local_rows=cut,
                            coupling_nnz=coordination.nnz))
        print(f"B3 {row['topology']}: verified both directions", flush=True)
    return records


def prefix(n, left, right):
    ptr = np.concatenate(([0], np.cumsum(np.arange(1, n + 1)))).astype(np.int32)
    cols = np.concatenate([np.arange(i + 1, dtype=np.int32) for i in range(n)])
    values = np.repeat(left, np.arange(1, n + 1)) * right[cols]
    return sparse.csr_matrix((values, cols, ptr), shape=(n, n))


def scan_cases(args, gpu, results):
    records = []
    for n in args.periods:
        rng = np.random.default_rng(681 + n)
        left, right, x = (rng.uniform(lo, hi, n) for lo, hi in ((.5, 1.5), (.5, 1.5), (-1., 1.)))
        a = prefix(n, left, right)
        tiles = (n + WG - 1) // WG
        d_x, d_left, d_right = (gpu.buffer(v) for v in (x, left, right))
        d_y, d_totals, d_carries, d_scratch = (gpu.empty(size) for size in (n, tiles, tiles, 1))
        for direction in ("Ax", "ATx"):
            reverse = int(direction == "ATx")
            actual = a.T.tocsr() if reverse else a
            d_csr = gpu.csr(actual)
            src, dest = (d_left, d_right) if reverse else (d_right, d_left)
            expected = right * np.cumsum((left * x)[::-1])[::-1] if reverse else left * np.cumsum(right * x)
            np.testing.assert_allclose(actual @ x, expected, rtol=1e-11, atol=1e-11)
            meta = metadata("R3", f"prefix-{n}", direction, a)

            def scan():
                return [gpu.launch("scan_tiles", n, d_x, src, d_y, d_totals, n, reverse, 1),
                        gpu.launch("scan_tiles", tiles, d_totals, d_totals, d_carries, d_scratch, tiles, 0, 0),
                        gpu.launch("scan_apply", n, d_y, d_carries, dest, n, reverse)]

            for name in ("csr_rows", "csr_group"):
                trial(args, gpu, meta, f"explicit_prefix_{name}",
                      lambda: [gpu.multiply(name, d_csr, d_x, d_y, n)], results,
                      lambda: verify(gpu, d_y, expected))
            trial(args, gpu, meta, "implicit_parallel_scan", scan, results, lambda: verify(gpu, d_y, expected))
        records.append(dict(periods=n, matrix_sha256=fingerprint(a), tiles=tiles))
        print(f"R3 {n} periods: verified CSR and parallel Scan", flush=True)
    return records


def spectra():
    n = 256
    rng = np.random.default_rng(846)
    diff = sparse.diags((-np.ones(n - 1), np.ones(n)), (-1, 0), format="csr")
    locations = rng.permutation(192 * 384)[:7373]
    rows, cols = np.divmod(locations, 384)
    balanced = sparse.csr_matrix((rng.uniform(.1, 1., len(locations)), (rows, cols)), shape=(192, 384))
    balanced = balanced.multiply(rng.choice((-1., 1.), 384)).multiply(rng.choice((-1., 1.), (192, 1))).tocsr()
    hadamard = sparse.csr_matrix(np.array([[1., 1.], [1., -1.]]))
    yield "recurrence", sparse.hstack((-sparse.eye(n), diff), format="csr"), "pc_exact_one"
    yield "signed_balanced", balanced, "pc_exact_one"
    yield "sign_conflict", sparse.block_diag([hadamard] * 32, format="csr"), "pc_upper_bound"
    yield "clamped", sparse.block_diag([sparse.csr_matrix(np.ones((2, 2))), [[1e-15]]],
                                      format="csr"), "pc_upper_bound"


def spectral_cases(args, gpu, results):
    verdicts = []
    for case, orig, expected_route in spectra():
        orig.sort_indices()
        a, at = orig, orig.T.tocsr()
        m, n = a.shape
        raw_a, raw_at = gpu.csr(a), gpu.csr(at)
        d, e, a_vals, at_vals = (gpu.empty(size) for size in (m, n, a.nnz, at.nnz))
        scaled_a, scaled_at = (*raw_a[:2], a_vals), (*raw_at[:2], at_vals)

        def prepare():
            return [gpu.launch("pc_denominator", m, raw_a[0], raw_a[2], d, m),
                    gpu.launch("pc_denominator", n, raw_at[0], raw_at[2], e, n),
                    gpu.launch("pc_scale", m, *raw_a, d, e, a_vals, m),
                    gpu.launch("pc_scale", n, *raw_at, e, d, at_vals, n)]

        meta = metadata("SC1", case, "both", a)
        trial(args, gpu, meta, "gpu_pc_scaling", prepare, results)
        actual = sparse.csr_matrix((gpu.read(a_vals, a.nnz), a.indices, a.indptr), shape=a.shape)
        actual_t = sparse.csr_matrix((gpu.read(at_vals, at.nnz), at.indices, at.indptr), shape=at.shape)
        transpose_error = float(np.max(np.abs((actual_t.T.tocsr() - actual).data), initial=0.))
        if transpose_error > 1e-12:
            raise ValueError(f"The realized A and transpose disagree for {case}")
        started = perf_counter()
        verdict = certificate(a, actual, True, 1)
        certificate_us = (perf_counter() - started) * 1e6
        if verdict["certificate"] != expected_route:
            raise ValueError(f"Unexpected certificate outcome for {case}: {verdict}")
        sigma = float(np.linalg.svd(actual.toarray(), compute_uv=False)[0])
        if sigma > verdict["upper_bound"] + 1e-12 or (expected_route == "pc_exact_one" and abs(sigma - 1) > 1e-12):
            raise ValueError(f"The offline spectral check failed for {case}")

        rng = np.random.default_rng(251)
        x, y = rng.uniform(-1, 1, n), rng.uniform(-1, 1, m)
        x /= np.linalg.norm(x)
        d_x, d_test = gpu.buffer(x), gpu.buffer(y)
        d_y, d_z, d_norm = gpu.empty(m), gpu.empty(n), gpu.empty(1)
        for mat, device, source, target, inputs, direction in (
                (actual, scaled_a, d_x, d_y, x, "Ax"), (actual_t, scaled_at, d_test, d_z, y, "ATx")):
            expected = mat @ inputs
            trial(args, gpu, metadata("SC1", case, direction, a), "pc_scaled_csr_rows",
                  lambda: [gpu.multiply("csr_rows", device, source, target, mat.shape[0])], results,
                  lambda: verify(gpu, target, expected))

        def power():
            events = []
            for _ in range(args.power_steps):
                events.extend((gpu.multiply("csr_rows", scaled_a, d_x, d_y, m),
                               gpu.multiply("csr_rows", scaled_at, d_y, d_z, n),
                               gpu.launch("norm", WG, d_z, d_norm, n),
                               gpu.launch("normalize", n, d_z, d_norm, d_x, n)))
            events.extend((gpu.multiply("csr_rows", scaled_a, d_x, d_y, m),
                           gpu.launch("norm", WG, d_y, d_norm, m)))
            return events

        trial(args, gpu, meta, "additional_fixed_power_iteration", power, results,
              reset=lambda: gpu.write(d_x, x))
        estimate = float(gpu.read(d_norm, 1)[0])
        vector = gpu.read(d_x, n)
        np.testing.assert_allclose(estimate, np.linalg.norm(actual @ vector), rtol=1e-12, atol=1e-12)
        if not np.isfinite(estimate) or estimate > sigma + 1e-12:
            raise ValueError(f"Inconsistent finite-step power estimate for {case}")
        verdicts.append(dict(case=case, matrix_sha256=fingerprint(a), sigma_verification=sigma,
                             power_estimate=estimate, power_steps=args.power_steps,
                             safe_step=.998, cpu_certificate_audit_us=certificate_us,
                             scaled_transpose_error=transpose_error, **verdict))
        print(f"SC1 {case}: {expected_route}, sigma={sigma:.9f}", flush=True)
    return verdicts


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    if (args.warmups < 0 or args.repeats < 1 or args.power_steps < 1
            or any(not 0 < n <= WG * WG for n in args.periods)):
        raise ValueError("Use positive repeats/steps and at most 16,384 periods for the two-level Scan")
    gpu = OpenCL(args.device)
    args.output.mkdir(parents=True)
    device = gpu.device
    environment = dict(platform=device.platform.name, device=device.name, device_vendor=device.vendor,
                       driver=device.driver_version, opencl=device.version, opencl_c=device.opencl_c_version,
                       unified_memory=bool(device.host_unified_memory), global_memory_bytes=device.global_mem_size,
                       compute_units=device.max_compute_units, double_fp_config=int(device.double_fp_config),
                       workgroup_size=WG, pyopencl=importlib.metadata.version("pyopencl"),
                       numpy=importlib.metadata.version("numpy"), scipy=importlib.metadata.version("scipy"),
                       kernel_sha256=gpu.kernel_sha256, warmups=args.warmups, repeats=args.repeats)
    (args.output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    print(f"FP64 OpenCL device {device.name}", flush=True)
    results = []
    verification = dict(b3=coupling_cases(args, gpu, results), r3=scan_cases(args, gpu, results),
                        sc1=spectral_cases(args, gpu, results))
    counts = defaultdict(list)
    keys = ("workload", "case", "direction", "variant", "rows", "cols", "nnz", "matrix_sha256", "launches")
    for row in results:
        counts[tuple(row[k] for k in keys)].append(row)
    summary = []
    for key, samples in counts.items():
        errors = [row["max_abs_error"] for row in samples if row["max_abs_error"] is not None]
        summary.append(dict(**dict(zip(keys, key)), samples=len(samples),
                            gpu_median_us=median(row["gpu_us"] for row in samples),
                            gpu_active_median_us=median(row["gpu_active_us"] for row in samples),
                            wall_median_us=median(row["wall_us"] for row in samples),
                            max_abs_error=max(errors, default=None)))
    (args.output / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    write_csv(args.output / "samples.csv", results)
    write_csv(args.output / "summary.csv", summary)
    print(f"Verified {len(summary)} operator/initialization settings, {len(results)} timed samples", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b3-dir", type=Path, required=True, help="GEMS-III b3 directory with its original MPS files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="", help="Unique substring of the OpenCL GPU device name")
    parser.add_argument("--periods", type=int, nargs="+", default=[512, 4096])
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--power-steps", type=int, default=32)
    run(parser.parse_args())
