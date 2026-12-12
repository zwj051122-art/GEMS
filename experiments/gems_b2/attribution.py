"""Controlled GPU layout sweeps at fixed input mathematics and fixed degrees."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import cupy as cp
from cupyx.scipy import sparse as gpu_sparse
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gems_stage2"))
from block_structure import event_time


KERNELS = cp.RawModule(code=r"""
template<bool fixed, bool blocked>
__device__ void row_mv(const int* ptr, const int* idx, const double* a,
                       const double* x, double* y, int m, int d, int sr, int sc) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;
    const int first = fixed ? row*d : ptr[row];
    const int last = fixed ? first+d : ptr[row+1];
    const double* base = blocked ? x + ((row >> sr) << sc) : x;
    double sum = 0;
    for (int k = first; k < last; ++k) sum += a[k]*base[idx[k]];
    y[row] = sum;
}
#define ENTRY(name, fixed, block) \
    extern "C" __global__ void name(const int* ptr, const int* idx, const double* a, \
      const double* x, double* y, int m, int d, int sr, int sc) { \
      row_mv<fixed, block>(ptr,idx,a,x,y,m,d,sr,sc); \
    }
ENTRY(flat_csr, false, false)
ENTRY(block_csr, false, true)
ENTRY(flat_fixed, true, false)
ENTRY(block_fixed, true, true)
""")
WIDTHS = (2, 4, 8, 16, 32, 64)
BLOCKS = (1, 16, 256, 1024)
SIZES = (2**15, 2**18, 2**20)


def pattern(columns, blocks, width, spread, rng):
    m, block_cols = columns // 2, columns // blocks
    mask = block_cols - 1
    count = np.full(m, width, dtype=np.int32)
    if spread != "fixed":
        delta = width // (4 if spread == "mild" else 1)
        delta = min(width - 1, block_cols - width, max(1, delta))
        lengths = np.tile([width - delta, width + delta], m // 2).astype(np.int32)
        rng.shuffle(lengths)
        count = lengths
    ptr = np.r_[0, np.cumsum(count, dtype=np.int32)].astype(np.int32)
    start = rng.integers(block_cols, size=m, dtype=np.int32)
    row_offset = (np.arange(m, dtype=np.int32) // (m // blocks)) * block_cols
    if spread == "fixed":
        index = (start[:, None] + np.arange(width, dtype=np.int32)) & mask
        index.sort(axis=1)
        index += row_offset[:, None]
        index = index.ravel()
    else:
        offset = np.arange(ptr[-1], dtype=np.int32) - np.repeat(ptr[:-1], count)
        index = ((np.repeat(start, count) + offset) & mask) + np.repeat(row_offset, count)
    a = sparse.csr_matrix((rng.uniform(0.25, 1.25, ptr[-1]), index, ptr), shape=(m, columns))
    a.sort_indices()
    return a


def degree_preserving_rewire(a, blocks, rng):
    # Swap the column endpoints of edges on different rows. Reject duplicate edges.
    result = a.copy()
    row = np.repeat(np.arange(a.shape[0]), np.diff(a.indptr))
    col = result.indices
    supports = [set(col[a.indptr[i]:a.indptr[i+1]]) for i in range(a.shape[0])]
    row_group = row // (a.shape[0] // blocks)
    for left, right in rng.integers(a.nnz, size=(2*a.nnz, 2)):
        i, j = row[left], row[right]
        x, y = col[left], col[right]
        if row_group[left] == row_group[right] or y in supports[i] or x in supports[j]:
            continue
        supports[i].remove(x)
        supports[i].add(y)
        supports[j].remove(y)
        supports[j].add(x)
        col[left], col[right] = y, x
    result.has_sorted_indices = False
    result.sort_indices()
    np.testing.assert_array_equal(np.diff(a.indptr), np.diff(result.indptr))
    np.testing.assert_array_equal(np.bincount(a.indices, minlength=a.shape[1]),
                                  np.bincount(result.indices, minlength=a.shape[1]))
    np.testing.assert_array_equal(np.sort(a.data), np.sort(result.data))
    return result


def case_hash(a):
    h = hashlib.sha256()
    for arr in (a.indptr, a.indices, a.data):
        h.update(arr.view(np.uint8))
    return h.hexdigest()


def check_lp_permutation(case, a, permuted, reordered, row, col, grow, gcol, rng):
    """Verify one bounded LP's data and optimal certificate under both permutations."""
    x = rng.choice([0.0, 0.5, 1.0], a.shape[1])
    y = rng.uniform(-1, 1, a.shape[0])
    reduced = (1.0 - 2.0 * x) * rng.uniform(0.1, 1, a.shape[1])
    rhs = a @ x
    cost = a.T @ y + reduced
    objective = cost @ x
    np.testing.assert_allclose(rhs @ y + np.minimum(reduced, 0).sum(), objective,
                               atol=1e-9, rtol=1e-12)
    for matrix, r, c in ((permuted, row, col), (reordered, grow, gcol)):
        np.testing.assert_allclose(matrix @ x[c], rhs[r], atol=1e-11, rtol=1e-12)
        np.testing.assert_allclose(matrix.T @ y[r] + reduced[c], cost[c], atol=1e-11, rtol=1e-12)
        np.testing.assert_allclose(cost[c] @ x[c], objective, atol=1e-9, rtol=1e-12)
    np.savez_compressed(case / "lp_certificate.npz", rhs=rhs, cost=cost, optimal_primal=x,
                        row_dual=y, reduced_cost=reduced, objective=objective)


def graph_fn(fn, calls):
    stream = cp.cuda.Stream(non_blocking=True)
    stream.wait_event(cp.cuda.get_current_stream().record())
    with stream:
        result = fn()
    stream.synchronize()
    with stream:
        stream.begin_capture()
        for _ in range(calls):
            fn()
        graph = stream.end_capture()

    def launch():
        graph.launch(cp.cuda.get_current_stream())
        return result

    return launch


def layouts(a, x, blocks, width, intact, include_separate):
    csr = gpu_sparse.csr_matrix(a)
    xp = cp.asarray(x)
    output = cp.empty(a.shape[0], dtype=np.float64)
    base_args = (csr.indptr, csr.indices, csr.data, xp, output, np.int32(a.shape[0]), np.int32(width))
    block_args = ()
    csr_bytes = int(csr.indptr.nbytes + csr.indices.nbytes + csr.data.nbytes)
    fixed = (np.diff(a.indptr) == width).all()
    if intact:
        rows, cols = a.shape[0] // blocks, a.shape[1] // blocks
        offset = np.repeat((np.arange(a.shape[0], dtype=np.int32) // rows) * cols, np.diff(a.indptr))
        local = a.indices - offset
        if not (np.min(local) >= 0 and np.max(local) < cols):
            raise ValueError("Block bounds do not match CSR data")
        block_args = (csr.indptr, cp.asarray(local), *base_args[2:],
                      np.int32(rows.bit_length() - 1), np.int32(cols.bit_length() - 1))

    methods = [("global_csr", lambda: csr @ xp, csr_bytes)]
    for name, is_blocked, uses_fixed in (("flat_csr", False, False), ("block_csr", True, False),
                                         ("flat_fixed", False, True), ("block_fixed", True, True)):
        if (is_blocked and not intact) or (uses_fixed and not fixed):
            continue
        kernel = KERNELS.get_function(name)
        args = block_args if is_blocked else (*base_args, np.int32(0), np.int32(0))

        def launch(k=kernel, values=args):
            k(((a.shape[0] + 255) // 256,), (256,), values)
            return output

        methods.append((name, launch, csr_bytes - (csr.indptr.nbytes if uses_fixed else 0)))
    if include_separate:
        mr, nc = a.shape[0] // blocks, a.shape[1] // blocks
        parts = [gpu_sparse.csr_matrix(a[i*mr:(i+1)*mr, i*nc:(i+1)*nc]) for i in range(blocks)]
        xparts = [xp[i*nc:(i+1)*nc] for i in range(blocks)]
        methods.append(("separate_csr", lambda: cp.concatenate([b @ u for b, u in zip(parts, xparts)]),
                        csr_bytes + (blocks - 1) * 4))
    return methods


def benchmark(writer, metadata, gpu_layouts, target, args, graph_methods=(), graph_groups=(16,)):
    import itertools

    def validate(actual):
        error = float(np.max(np.abs(actual - target), initial=0))
        np.testing.assert_allclose(actual, target, atol=1e-11, rtol=1e-12)
        return error

    for method, fn, size in gpu_layouts:
        for dispatch, calls, task in itertools.chain(
            [("direct", 1, fn)],
            [(f"graph{count}", count, graph_fn(fn, count)) for count in graph_groups]
            if method in graph_methods else [],
        ):
            check = validate(task().get())
            for repeat, gpu_ms, wall_ms, value in event_time(task, args.warmups, args.repeats):
                writer.writerow(dict(**metadata, method=method, dispatch=dispatch, repeat=repeat,
                                     cuda_us=gpu_ms * 1000 / calls, wall_us=wall_ms * 1000 / calls,
                                     logical_matrix_bytes=size, max_abs_error=check))
    cp.cuda.get_current_stream().synchronize()


def run_case(args, writer, sweep, a, x, blocks, width, spread, layout, seed, intact, separate=False,
             target=None, graph=False):
    start = perf_counter()
    methods = layouts(a, x, blocks, width, intact, separate)
    cp.cuda.get_current_stream().synchronize()
    setup_ms = 1e3 * (perf_counter() - start)
    metadata = dict(sweep=sweep, columns=a.shape[1], rows=a.shape[0], blocks=blocks,
                    width=width, spread=spread, layout=layout, seed=seed, nnz=a.nnz,
                    csr_sha256=case_hash(a), setup_ms=setup_ms)
    if target is None:
        target = a @ x
    benchmark(writer, metadata, methods, target, args,
              ("flat_fixed", "block_fixed", "flat_csr") if graph else ())


def sweeps(args, writer):
    seed = 119
    for n in SIZES:
        for blocks in BLOCKS:
            for width in WIDTHS:
                if width > n // blocks:
                    yield dict(columns=n, blocks=blocks, width=width, skipped="width exceeds distinct columns per block")
                    continue
                rng = np.random.default_rng(seed + blocks)
                a = pattern(n, blocks, width, "fixed", rng)
                x = rng.uniform(0, 1, n)
                anchor = (n == SIZES[0] and width == 8)
                run_case(args, writer, "width", a, x, blocks, width, "fixed", "original",
                         seed, True, separate=anchor, graph=anchor or width in (8, 32))
                del a
                cp.get_default_memory_pool().free_all_blocks()
            print(f"width: N={n} K={blocks}", flush=True)
    n = 2**18
    for blocks in (16, 256):
        for width in (4, 8, 32):
            for spread in ("mild", "high"):
                rng = np.random.default_rng(seed + blocks)
                a = pattern(n, blocks, width, spread, rng)
                run_case(args, writer, "spread", a, rng.uniform(0, 1, n), blocks,
                         width, spread, "original", seed, True, graph=True)
        print(f"spread: N={n} K={blocks}", flush=True)

    n, width = SIZES[0], 8
    for seed in (119, 239, 357):
        for blocks in (16, 256):
            rng = np.random.default_rng(seed + blocks)
            a = pattern(n, blocks, width, "fixed", rng)
            x = rng.uniform(0, 1, n)
            target = a @ x
            b = a.shape[0]
            row, col = rng.permutation(b), rng.permutation(n)
            p = rng.permutation(blocks)
            grouped_row = (p[:, None]*(b//blocks) + np.arange(b//blocks)).ravel()
            grouped_col = (p[:, None]*(n//blocks) + np.arange(n//blocks)).ravel()
            permuted = a[row][:, col].tocsr()
            reordered = permuted[np.argsort(row)[grouped_row]][:, np.argsort(col)[grouped_col]].tocsr()
            reordered.sort_indices()
            rewired = degree_preserving_rewire(a, blocks, rng)
            crossing = np.mean((np.repeat(np.arange(b), np.diff(rewired.indptr)) // (b//blocks))
                               != rewired.indices // (n//blocks))
            case = args.output / f"paired-{seed}-{blocks}"
            case.mkdir()
            for name, matrix in (("original", a), ("permuted", permuted), ("regrouped", reordered), ("rewired", rewired)):
                sparse.save_npz(case / f"{name}.npz", matrix)
            np.savez_compressed(case / "orders.npz", row=row, col=col, regrouped_row=grouped_row,
                                regrouped_col=grouped_col, x=x, target=target)
            check_lp_permutation(case, a, permuted, reordered, row, col, grouped_row, grouped_col, rng)
            (case / "properties.json").write_text(json.dumps(
                {"seed": seed, "blocks": blocks, "off_block_edge_fraction": crossing}, indent=2))
            for name, matrix, vector, expected, intact in (
                ("original", a, x, target, True),
                ("random_permutation", permuted, x[col], target[row], False),
                ("regrouped", reordered, x[grouped_col], target[grouped_row], True),
                ("degree_preserving_rewire", rewired, x, None, False),
            ):
                run_case(args, writer, "pair", matrix, vector, blocks, width, "fixed",
                         name, seed, intact, target=expected, graph=True)
            print(f"paired: seed={seed} K={blocks} crossing={crossing:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    cols = ("sweep columns rows blocks width spread layout seed nnz csr_sha256 setup_ms method "
            "dispatch repeat cuda_us wall_us logical_matrix_bytes max_abs_error").split()
    with (args.output / "operators.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, cols)
        writer.writeheader()
        skips = list(sweeps(args, writer))
    (args.output / "skipped.json").write_text(json.dumps(skips, indent=2))
