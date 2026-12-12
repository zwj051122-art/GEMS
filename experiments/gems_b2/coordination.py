"""Factor the costs of a split local-plus-coupling matrix product."""

import argparse
import csv
import json
from pathlib import Path

import cupy as cp
from cupyx.scipy import sparse as gpu_sparse
import numpy as np
from scipy import sparse

from attribution import benchmark, layouts
from block_structure import matrices


KERNELS = cp.RawModule(code=r"""
__device__ double dot_row(const int* ptr, const int* idx, const double* val,
                           const double* x, int i) {
    double s = 0;
    for (int k = ptr[i]; k < ptr[i+1]; ++k) s += val[k]*x[idx[k]];
    return s;
}
extern "C" __global__ void row_dot(const int* ptr, const int* idx, const double* val,
                                    const double* x, double* out, int rows, int add) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const double s = dot_row(ptr, idx, val, x, i);
    out[i] = add ? out[i] + s : s;
}
extern "C" __global__ void merge(const double* l, const double* c, double* out,
                                  int local_rows, int rows, int transposed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    if (transposed) out[i] = l[i] + c[i];
    else out[i] = i < local_rows ? l[i] : c[i - local_rows];
}
extern "C" __global__ void fused(const int* lp, const int* li, const double* lv,
                                  const int* cp, const int* ci, const double* cv,
                                  const double* x, const double* y, double* out,
                                  int local_rows, int rows, int transposed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    if (transposed) out[i] = dot_row(lp,li,lv,x,i) + dot_row(cp,ci,cv,y,i);
    else if (i < local_rows) out[i] = dot_row(lp,li,lv,x,i);
    else out[i] = dot_row(cp,ci,cv,x,i-local_rows);
}
""")


def coordinates(local, coupled, host_x, direction, blocks=64):
    transpose = direction == "ATx"
    combined = sparse.vstack((local, coupled), format="csr")
    if transpose:
        full, left, right = (m.T.tocsr() for m in (combined, local, coupled))
    else:
        full, left, right = combined, local, coupled
    full_gpu, left_gpu, right_gpu = map(gpu_sparse.csr_matrix, (full, left, right))
    x = cp.asarray(host_x)
    x1, x2 = (x[:local.shape[0]], x[local.shape[0]:]) if transpose else (x, x)
    a, b = (cp.empty(m.shape[0], dtype=cp.float64) for m in (left, right))
    out = cp.empty(full.shape[0], dtype=cp.float64)
    row_dot, merge, fused = (KERNELS.get_function(n) for n in ("row_dot", "merge", "fused"))
    mode = np.int32(transpose)
    left_rows, right_rows = np.int32(left.shape[0]), np.int32(right.shape[0])
    out_rows = np.int32(full.shape[0])
    both = (*gpu_args(left_gpu), *gpu_args(right_gpu))
    y1, y2 = (out, out) if transpose else (out[:left_rows], out[left_rows:])
    if not transpose:
        # Match the B1 local one-kernel path, with its fixed eight entries per row.
        local_batch = next(fn for name, fn, _ in layouts(local, host_x, blocks, 8, True, False)
                           if name == "block_csr")

    def c2_original():
        if transpose:
            return (left_gpu @ x1) + (right_gpu @ x2)
        return cp.concatenate((local_batch(), right_gpu @ x2))

    def c2_matched():
        launch(row_dot, left_rows, (*gpu_args(left_gpu), x1, a, left_rows, np.int32(0)))
        launch(row_dot, right_rows, (*gpu_args(right_gpu), x2, b, right_rows, np.int32(0)))
        launch(merge, out_rows, (a, b, out, left_rows, out_rows, mode))
        return out

    def c5_inplace():
        launch(row_dot, left_rows, (*gpu_args(left_gpu), x1, y1, left_rows, np.int32(0)))
        launch(row_dot, right_rows, (*gpu_args(right_gpu), x2, y2, right_rows, mode))
        return out

    def c6_fused():
        launch(fused, out_rows, (*both, x1, x2, out, left_rows, out_rows, mode))
        return out

    full_size = total_bytes(full_gpu)
    split_size = total_bytes(left_gpu) + total_bytes(right_gpu)
    return full, {
        "C1_csr": (lambda: full_gpu @ x, full_size),
        "C1_flat_csr": (lambda: general_dot(row_dot, full_gpu, x, out, out_rows), full_size),
        "C2_original": (c2_original, split_size),
        "C2_matched": (c2_matched, split_size),
        "C5_direct": (c5_inplace, split_size),
        "C6_fused": (c6_fused, split_size),
    }


def gpu_args(a):
    return a.indptr, a.indices, a.data


def total_bytes(a):
    return int(sum(array.nbytes for array in gpu_args(a)))


def launch(kernel, rows, arguments):
    kernel(((int(rows) + 255) // 256,), (256,), arguments)


def general_dot(kernel, a, x, out, rows):
    launch(kernel, rows, (*gpu_args(a), x, out, rows, np.int32(0)))
    return out


def suite(args):
    args.output.mkdir(parents=True)
    columns = ("direction rho coupling_nnz rows columns nnz method dispatch repeat "
               "cuda_us wall_us logical_matrix_bytes max_abs_error").split()
    with (args.output / "operators.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        for rate in (0.0, 0.01, 0.05, 0.1, 0.2):
            local, coupled = matrices(64, 128, rate, 119)
            if not coupled.shape[0]:
                coupled = sparse.csr_matrix((16, local.shape[1]))
            case = args.output / f"rho-{rate:g}"
            case.mkdir()
            sparse.save_npz(case / "local.npz", local)
            sparse.save_npz(case / "coupling.npz", coupled)
            for direction, length in (("Ax", local.shape[1]), ("ATx", local.shape[0] + coupled.shape[0])):
                host_x = np.random.default_rng(115).uniform(-1, 1, length)
                full, ops = coordinates(local, coupled, host_x, direction)
                meta = dict(direction=direction, rho=coupled.nnz / full.nnz,
                            coupling_nnz=coupled.nnz, rows=full.shape[0], columns=full.shape[1], nnz=full.nnz)
                if rate == 0:
                    # Execute the same split with a zero-entry coupling matrix.
                    ops["C3_empty_coordination"] = ops["C2_matched"]
                lp = [(name, op, size) for name, (op, size) in ops.items()]
                benchmark(writer, meta, lp, full @ host_x, args, graph_methods=("C2_matched",),
                          graph_groups=(1, 16))
                (case / f"{direction}.json").write_text(json.dumps(meta, indent=2))
            stream.flush()
            print(f"coupling: target rho={rate:g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    suite(parser.parse_args())
