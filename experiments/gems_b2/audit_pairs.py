"""Re-check the LP certificates and degree-preserving rewiring from saved matrices."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from attribution import check_lp_permutation


def audit(directory, output):
    results = []
    for case in sorted(directory.glob("paired-*")):
        meta = json.loads((case / "properties.json").read_text())
        a, permuted, regrouped, rewired = (
            sparse.load_npz(case / f"{name}.npz")
            for name in ("original", "permuted", "regrouped", "rewired")
        )
        with np.load(case / "orders.npz") as archive:
            orders = {key: archive[key] for key in archive.files}
        sparse_difference = (a[orders["row"]][:, orders["col"]] - permuted).tocsr()
        np.testing.assert_equal(sparse_difference.nnz, 0)
        sparse_difference = (a[orders["regrouped_row"]][:, orders["regrouped_col"]] - regrouped).tocsr()
        np.testing.assert_equal(sparse_difference.nnz, 0)
        np.testing.assert_array_equal(np.diff(a.indptr), np.diff(rewired.indptr))
        np.testing.assert_array_equal(np.bincount(a.indices, minlength=a.shape[1]),
                                      np.bincount(rewired.indices, minlength=a.shape[1]))
        np.testing.assert_array_equal(np.sort(a.data), np.sort(rewired.data))
        if not (case / "lp_certificate.npz").exists():
            check_lp_permutation(case, a, permuted, regrouped, orders["row"], orders["col"],
                                 orders["regrouped_row"], orders["regrouped_col"],
                                 np.random.default_rng(meta["seed"] + 717))
        with np.load(case / "lp_certificate.npz") as cert:
            x, y, c, rhs, r = (cert[key] for key in ("optimal_primal", "row_dual", "cost", "rhs", "reduced_cost"))
            np.testing.assert_allclose(a @ x, rhs, atol=1e-11, rtol=1e-12)
            np.testing.assert_allclose(a.T @ y + r, c, atol=1e-11, rtol=1e-12)
            np.testing.assert_allclose(rhs @ y + np.minimum(r, 0).sum(), c @ x, atol=1e-9, rtol=1e-12)
            for model, row, col in ((permuted, orders["row"], orders["col"]),
                                    (regrouped, orders["regrouped_row"], orders["regrouped_col"])):
                np.testing.assert_allclose(model @ x[col], rhs[row], atol=1e-11, rtol=1e-12)
                np.testing.assert_allclose(model.T @ y[row] + r[col], c[col], atol=1e-11, rtol=1e-12)
                np.testing.assert_allclose(c[col] @ x[col], c @ x, atol=1e-9, rtol=1e-12)
        results.append(dict(**meta, columns=a.shape[1], rows=a.shape[0], nnz=a.nnz,
                            same_permuted_lp=True, preserves_row_and_col_degrees=True))
    if not results:
        raise ValueError("No paired inputs")
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.directory, args.output)
