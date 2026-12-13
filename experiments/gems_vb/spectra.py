"""Full singular spectra and scaling summaries for the measured LP matrices."""

import numpy as np
from scipy.linalg import eigvalsh, eigvalsh_tridiagonal, svdvals


def full_spectrum(a):
    m, n = a.shape
    if m == n and a.nnz == n * (n + 1) // 2 and np.array_equal(np.diff(a.indptr), np.arange(1, n+1)):
        rows = a.data[a.indptr[:-1]]
        if np.all(rows != 0):
            cols = a.diagonal()/rows
            if (np.all(cols != 0) and np.array_equal(a.indices, np.concatenate([np.arange(i+1) for i in range(n)]))
                    and np.allclose(a.data, np.repeat(rows, np.arange(1, n+1))*cols[a.indices], rtol=2e-12, atol=0)):
                diagonal = 1/(rows*cols)
                below = -1/(cols[1:]*rows[:-1])
                values = eigvalsh_tridiagonal(diagonal**2 + np.r_[0, below**2], below*diagonal[:-1])
                return 1/np.sqrt(values), "inverse_bidiagonal"
    if m <= n and a.nnz <= 4*m:
        gram = a @ a.T
        coo = gram.tocoo()
        if np.all(abs(coo.row-coo.col) <= 1):
            values = eigvalsh_tridiagonal(gram.diagonal(), gram.diagonal(1))
            return np.sqrt(np.maximum(0, values[::-1])), "tridiagonal_gram"
    if min(m, n) <= 850:
        return svdvals(a.toarray(), check_finite=False), "dense_svd"
    matrix = a if m <= n else a.T
    values = eigvalsh((matrix @ matrix.T).toarray(), check_finite=False)
    return np.sqrt(np.maximum(0, values[::-1])), "symmetric_gram"


def distribution(values, prefix):
    v = np.asarray(values).ravel()
    q = np.quantile(v, (.05,.5,.95)) if v.size else np.zeros(3)
    occupied = v[v > 0]
    return {prefix+name: float(val) for name, val in zip(("_min_positive", "_q05", "_median", "_q95", "_max"),
        (occupied.min() if occupied.size else 0., *q, np.max(v, initial=0.)))}


def spectral_summary(a):
    values, method = full_spectrum(a)
    top, second = values[:2] if len(values) >= 2 else (values[0], 0.)
    positive = values[values > 1e-6*top]
    squared = a.multiply(a)
    stats = dict(rows=a.shape[0], cols=a.shape[1], nnz=a.nnz, spectrum_method=method,
                 sigma1=float(top), sigma2=float(second), sigma_min=float(values[-1]),
                 relative_gap=float((top-second)/top) if top else 0., sigma2_over_sigma1=float(second/top) if top else 0.,
                 near_zero_1e6=int(len(values)-len(positive)), structural_rectangular_nullity=int(abs(a.shape[0]-a.shape[1])),
                 condition_full=float(top/positive[-1]) if len(positive)==len(values) and len(positive) else None,
                 condition_effective=float(top/positive[-1]) if len(positive) else None,
                 **distribution(np.sqrt(squared.sum(axis=1)), "row_l2"),
                 **distribution(np.sqrt(squared.sum(axis=0)), "col_l2"))
    return stats, values
