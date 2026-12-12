"""Sweep identical sparse operators in global, per-block and fused GPU layouts."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cupy as cp
from cupyx.scipy import sparse as gpu_sparse
import numpy as np
from scipy import sparse


BLOCKS = (1, 4, 16, 64, 256, 1024)
RATIOS = (0.0, 0.01, 0.05, 0.1, 0.2)
WIDTH = 8
FUSED_CSR = cp.RawKernel(r"""
extern "C" __global__
void fused(const int* p, const int* index, const double* a,
           const double* x, double* y, int rows, int rows_per_block,
           int cols_per_block) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const double* local_x = x + (row / rows_per_block) * cols_per_block;
    double sum = 0;
    for (int j = p[row]; j < p[row + 1]; ++j) sum += a[j] * local_x[index[j]];
    y[row] = sum;
}
""", "fused")


def matrices(blocks, width, rho, seed):
    rng = np.random.default_rng(seed)
    rows = blocks * (width // 2)
    cols = blocks * width
    local_columns = np.sort((rng.integers(0, width, (rows, 1)) + np.arange(WIDTH)) % width,
                            axis=1).astype(np.int32).ravel()
    global_columns = local_columns + np.repeat(np.arange(rows) // (width // 2) * width,
                                                WIDTH).astype(np.int32)
    ptr = np.arange(0, WIDTH * (rows + 1), WIDTH, dtype=np.int32)
    data = rng.uniform(0.25, 1.25, rows * WIDTH)
    local = sparse.csr_matrix((data, global_columns, ptr), shape=(rows, cols))
    count = round(local.nnz * rho / (1 - rho))
    coupled_rows = 16 if count else 0
    if count:
        counts = np.full(coupled_rows, count // coupled_rows, dtype=np.int32)
        counts[:count % coupled_rows] += 1
        index = np.concatenate([np.sort(rng.choice(cols, size=n, replace=False)) for n in counts])
        coupling = sparse.csr_matrix((rng.uniform(0.25, 1.25, count), index,
                                      np.r_[0, np.cumsum(counts)]), shape=(coupled_rows, cols))
    else:
        coupling = sparse.csr_matrix((0, cols))
    return local, coupling


def event_time(fn, warmups=5, repeats=30):
    for _ in range(warmups):
        fn()
    cp.cuda.get_current_stream().synchronize()
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    for repeat in range(repeats):
        wall = perf_counter()
        start.record()
        output = fn()
        stop.record()
        stop.synchronize()
        yield repeat, cp.cuda.get_elapsed_time(start, stop), 1e3 * (perf_counter() - wall), output


def device_layouts(matrix, blocks, width, x):
    rows, cols = matrix.shape
    r = rows // blocks
    start = perf_counter()
    global_gpu = gpu_sparse.csr_matrix(matrix)
    cp.cuda.get_current_stream().synchronize()
    global_setup = (perf_counter() - start) * 1e3

    start = perf_counter()
    chunks = tuple(gpu_sparse.csr_matrix(matrix[k*r:(k+1)*r, k*width:(k+1)*width])
                   for k in range(blocks))
    slices = tuple(x[k*width:(k+1)*width] for k in range(blocks))
    cp.cuda.get_current_stream().synchronize()
    block_setup = (perf_counter() - start) * 1e3

    start = perf_counter()
    offsets = np.repeat(np.arange(rows) // r * width, WIDTH)
    local_ids = cp.asarray((matrix.indices - offsets).astype(np.int32))
    values = global_gpu.data
    ptr = global_gpu.indptr
    result = cp.empty(rows, dtype=x.dtype)
    cp.cuda.get_current_stream().synchronize()
    fused_setup = (perf_counter() - start) * 1e3 + global_setup

    def global_csr():
        return global_gpu @ x

    def separate_csr():
        return cp.concatenate([chunk @ subvector for chunk, subvector in zip(chunks, slices)])

    def batched_block():
        FUSED_CSR(((rows + 255) // 256,), (256,),
                  (ptr, local_ids, values, x, result, np.int32(rows), np.int32(r), np.int32(width)))
        return result

    size = lambda a: int(a.data.nbytes + a.indices.nbytes + a.indptr.nbytes)
    return {
        "global_csr": (global_csr, size(global_gpu), global_setup),
        "separate_csr": (separate_csr, sum(size(a) for a in chunks), block_setup),
        "batched_block": (batched_block, values.nbytes + ptr.nbytes + local_ids.nbytes, fused_setup),
    }


def run_case(args, sweep, blocks, width, rho, writer):
    local, coupling = matrices(blocks, width, rho, args.seed)
    matrix = sparse.vstack([local, coupling], format="csr") if coupling.shape[0] else local
    x = np.random.default_rng(args.seed + 1).uniform(0, 1, matrix.shape[1])
    full_gpu = gpu_sparse.csr_matrix(matrix) if coupling.shape[0] else None
    x_gpu = cp.asarray(x)
    target = matrix @ x
    ops = device_layouts(local, blocks, width, x_gpu)
    if coupling.shape[0]:
        c_gpu = gpu_sparse.csr_matrix(coupling)
        c_bytes = c_gpu.data.nbytes + c_gpu.indices.nbytes + c_gpu.indptr.nbytes
        full_bytes = full_gpu.data.nbytes + full_gpu.indices.nbytes + full_gpu.indptr.nbytes
        batched, batch_bytes, setup = ops["batched_block"]

        def coordinated():
            return cp.concatenate((batched(), c_gpu @ x_gpu))

        def hybrid():
            return cp.concatenate((batched(), cp.asarray(coupling @ x_gpu.get())))

        ops = {"global_csr": (lambda: full_gpu @ x_gpu, full_bytes, None),
               "batched_gpu_coord": (coordinated, batch_bytes + c_bytes, None),
               "batched_cpu_coord": (hybrid, batch_bytes, None)}
    if args.profile:
        fn = ops[args.profile][0]
        for _ in range(5):
            fn()
        cp.cuda.get_current_stream().synchronize()
        cp.cuda.runtime.profilerStart()
        output = fn()
        cp.cuda.get_current_stream().synchronize()
        cp.cuda.runtime.profilerStop()
        np.testing.assert_allclose(output.get(), target, atol=1e-11, rtol=1e-12)
        return
    case = args.output / f"{sweep}-{blocks}-{width}-{rho:g}"
    case.mkdir()
    sparse.save_npz(case / "matrix.npz", matrix)
    np.savez_compressed(case / "operator_check.npz", x=x, ax=target)
    meta = {"sweep": sweep, "blocks": blocks, "block_vars": width,
            "rows": matrix.shape[0], "vars": matrix.shape[1], "nnz": matrix.nnz,
            "coupling_nnz": coupling.nnz, "rho": coupling.nnz / matrix.nnz, "seed": args.seed}
    (case / "structure.json").write_text(json.dumps(meta, indent=2))
    for name, (fn, size, setup) in ops.items():
        for repeat, gpu_ms, wall_ms, value in event_time(fn, args.warmups, args.repeats):
            measured = value.get()
            error = float(np.max(np.abs(measured - target)))
            np.testing.assert_allclose(measured, target, atol=1e-11, rtol=1e-12)
            writer.writerow({**meta, "layout": name, "repeat": repeat, "cuda_event_ms": gpu_ms,
                             "wall_ms": wall_ms, "matrix_bytes": size, "layout_prepare_ms": setup,
                             "logical_gbs": (size + x.nbytes + measured.nbytes) / (1e6 * gpu_ms),
                             "max_abs_error": error})
    print(case.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("block_results"))
    parser.add_argument("--seed", type=int, default=119)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--profile", choices=("global_csr", "separate_csr", "batched_block"))
    args = parser.parse_args()
    if args.profile:
        run_case(args, "profile", 256, 128, 0, None)
        return
    args.output.mkdir(parents=True)
    columns = ("sweep blocks block_vars rows vars nnz coupling_nnz rho seed layout repeat "
               "cuda_event_ms wall_ms matrix_bytes layout_prepare_ms logical_gbs max_abs_error").split()
    with (args.output / "operators.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        for k in BLOCKS:
            run_case(args, "fixed_total", k, 32768 // k, 0, writer)
            run_case(args, "fixed_block", k, 512, 0, writer)
            stream.flush()
        for rho in RATIOS:
            run_case(args, "coupling", 64, 128, rho, writer)
            stream.flush()


if __name__ == "__main__":
    main()
