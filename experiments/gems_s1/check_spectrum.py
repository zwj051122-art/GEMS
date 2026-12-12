"""Audit actual cuPDLPx CSR dumps and compute the two largest singular values."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg import eigh_tridiagonal
from scipy.sparse.linalg import LinearOperator, eigsh


def read_csr(path):
    with path.open("rb") as source:
        rows, cols, count = map(int, np.fromfile(source, dtype="<i4", count=3))
        ptr = np.fromfile(source, dtype="<i4", count=rows + 1)
        ind = np.fromfile(source, dtype="<i4", count=count)
        values = np.fromfile(source, dtype="<f8", count=count)
        if len(ptr) != rows + 1 or len(ind) != count or len(values) != count or source.read(1):
            raise ValueError(f"Bad CSR record in {path}")
    return sparse.csr_matrix((values, ind, ptr), shape=(rows, cols))


def leading_singular_values(a):
    if not a.nnz:
        return 0.0, 0.0, 0.0
    m, n = a.shape
    if min(m, n) <= 2:
        sing = np.linalg.svd(a.toarray(), compute_uv=False)
        return float(sing[0]), float(sing[1]) if len(sing) > 1 else 0.0, 0.0
    at = a.T.tocsr()
    product = lambda x: a @ (at @ x)
    if a.nnz <= 4 * m:
        gram = a @ at
        coo = gram.tocoo()
        if not np.any(np.abs(coo.row - coo.col) > 1):
            vals, vecs = eigh_tridiagonal(gram.diagonal(), gram.diagonal(1), select="i",
                                          select_range=(m - 2, m - 1))
        else:
            vals, vecs = eigsh(gram, k=2, which="LA", tol=1e-13,
                               v0=np.random.default_rng(119).standard_normal(m))
    else:
        gram = LinearOperator((m, m), matvec=product, dtype=a.dtype)
        vals, vecs = eigsh(gram, k=2, which="LA", tol=1e-13,
                           v0=np.random.default_rng(119).standard_normal(m))
    order = np.argsort(vals)[::-1]
    error = max(np.linalg.norm(product(vecs[:, j]) - vals[j] * vecs[:, j]) for j in order)
    return float(np.sqrt(max(0, vals[order[0]]))), float(np.sqrt(max(0, vals[order[1]]))), float(error)


def audit(directory):
    before = read_csr(directory / "before_pc.csr")
    norm_input = read_csr(directory / "norm_input.csr")
    unscaled = read_csr(directory / "unscaled.csr")
    if (before.shape != norm_input.shape or not np.array_equal(before.indptr, norm_input.indptr)
            or not np.array_equal(before.indices, norm_input.indices)):
        raise ValueError(f"Different before/after structure in {directory}")
    r = np.asarray(abs(before).sum(axis=1)).ravel()
    c = np.asarray(abs(before).sum(axis=0)).ravel()
    d1 = np.sqrt(np.where(r < 1e-12, 1.0, r))
    d2 = np.sqrt(np.where(c < 1e-12, 1.0, c))
    expected = before.data / np.repeat(d1, np.diff(before.indptr)) / d2[before.indices]
    error = np.max(np.abs(expected - norm_input.data), initial=0.0)
    start = perf_counter()
    sigma1, sigma2, eigen_residual = leading_singular_values(norm_input)
    exact_ms = 1e3 * (perf_counter() - start)
    sigma1_before, sigma2_before, _ = leading_singular_values(before)
    return dict(rows=before.shape[0], columns=before.shape[1], nnz=before.nnz,
                sigma1=sigma1, sigma2=sigma2, q=(sigma2 / sigma1) ** 2 if sigma1 else None,
                sigma1_before_pc=sigma1_before, sigma2_before_pc=sigma2_before,
                unscaled_abs_max=float(np.max(abs(unscaled.data), initial=0.0)),
                norm_input_abs_max=float(np.max(abs(norm_input.data), initial=0.0)),
                pc_max_abs_formula_error=float(error), eigen_residual=eigen_residual,
                nonempty_clamped_rows=int(np.count_nonzero((np.diff(before.indptr) > 0) & (r < 1e-12))),
                nonempty_clamped_cols=int(np.count_nonzero((np.bincount(before.indices, minlength=len(c)) > 0) & (c < 1e-12))),
                offline_norm_ms=exact_ms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.matrix_dir), indent=2))
