"""Vary only row allocation of a fixed labeled multiset of column entries."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import sparse

from attribution import run_case


def make_matrices(n, blocks, width, rng):
    rows, cols_per_block = n // 2, n // blocks
    pair_start = rng.integers(0, cols_per_block, rows // 2, dtype=np.int32)
    starts = np.stack((pair_start, (pair_start + cols_per_block // 2) % cols_per_block), axis=1).ravel()
    indices = ((starts[:, None] + np.arange(width, dtype=np.int32)) % cols_per_block +
               (np.arange(rows, dtype=np.int32) // (rows // blocks) * cols_per_block)[:, None]).ravel()
    coefficients = rng.uniform(0.25, 1.25, indices.size)
    for spread, shift in (("fixed", 0), ("mild", width // 4), ("high", width - 1)):
        count = np.tile([width + shift, width - shift], rows // 2).astype(np.int32)
        ptr = np.r_[0, np.cumsum(count, dtype=np.int32)].astype(np.int32)
        # Within a pair, the next row gives some of its entries to the previous
        # row. Both rows have disjoint supports and stay in the same block.
        matrix = sparse.csr_matrix((coefficients.copy(), indices.copy(), ptr), shape=(rows, n))
        matrix.sort_indices()
        yield spread, matrix


def run(args):
    args.output.mkdir(parents=True)
    columns = ("sweep columns rows blocks width spread layout seed nnz csr_sha256 setup_ms method "
               "dispatch repeat cuda_us wall_us logical_matrix_bytes max_abs_error").split()
    with (args.output / "operators.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        n, seed = 2**18, 271
        for blocks in (16, 256):
            for width in (4, 8, 32):
                rng = np.random.default_rng(seed + blocks)
                x = rng.uniform(0, 1, n)
                counts = None
                for spread, matrix in make_matrices(n, blocks, width, rng):
                    histogram = np.bincount(matrix.indices, minlength=n)
                    if counts is None:
                        counts = histogram
                    np.testing.assert_array_equal(histogram, counts)
                    assert matrix.nnz == n // 2 * width
                    run_case(args, writer, "matched_spread", matrix, x, blocks, width, spread,
                             "same_column_entries", seed, True, graph=True)
                    stream.flush()
                print(f"matched spread: K={blocks} width={width}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    run(parser.parse_args())
