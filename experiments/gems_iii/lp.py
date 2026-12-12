"""Shared LP data and original-problem checks for the GEMS-III experiments."""

from dataclasses import dataclass
from pathlib import Path

import highspy
import numpy as np
from scipy import sparse


@dataclass
class LP:
    a: sparse.csr_matrix
    cost: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    row_lo: np.ndarray
    row_hi: np.ndarray
    offset: float = 0.0


def read_mps(path):
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    if solver.readModel(str(path)) != highspy.HighsStatus.kOk:
        raise ValueError(f"Cannot read {path}")
    lp = solver.getLp()
    if lp.sense_ != highspy.ObjSense.kMinimize:
        raise ValueError("The experiment interface requires a minimization LP")
    matrix = lp.a_matrix_
    constructor = sparse.csc_matrix if matrix.format_ == highspy.MatrixFormat.kColwise else sparse.csr_matrix
    a = constructor((matrix.value_, matrix.index_, matrix.start_),
                    shape=(lp.num_row_, lp.num_col_)).tocsr()
    return LP(a, *(np.asarray(v) for v in (lp.col_cost_, lp.col_lower_, lp.col_upper_,
                                          lp.row_lower_, lp.row_upper_)), offset=lp.offset_)


def write_mps(lp, path):
    a = lp.a.tocsc()
    model = highspy.HighsLp()
    model.num_row_, model.num_col_ = a.shape
    model.col_cost_, model.col_lower_, model.col_upper_ = lp.cost, lp.lo, lp.hi
    model.row_lower_, model.row_upper_, model.offset_ = lp.row_lo, lp.row_hi, lp.offset
    model.col_names_ = [f"x{k}" for k in range(a.shape[1])]
    model.row_names_ = [f"r{k}" for k in range(a.shape[0])]
    model.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    model.a_matrix_.start_, model.a_matrix_.index_, model.a_matrix_.value_ = a.indptr, a.indices, a.data
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    if solver.passModel(model) != highspy.HighsStatus.kOk or solver.writeModel(str(path)) != highspy.HighsStatus.kOk:
        raise ValueError(f"Could not write {path}")


def write_tiny_equality_fixture(lp, path):
    """Write the clamp fixture without HiGHS dropping its sub-tolerance entries."""
    if not np.array_equal(lp.row_lo, lp.row_hi) or lp.offset != 0:
        raise ValueError("Expected a zero-offset equality LP")
    a = lp.a.tocsc()
    with Path(path).open("w") as out:
        print("NAME CLAMP\nROWS\n N COST", file=out)
        for row in range(a.shape[0]):
            print(f" E R{row}", file=out)
        print("COLUMNS", file=out)
        for col in range(a.shape[1]):
            print(f" X{col} COST {lp.cost[col]:.17g}", file=out)
            for k in range(a.indptr[col], a.indptr[col + 1]):
                print(f" X{col} R{a.indices[k]} {a.data[k]:.17g}", file=out)
        print("RHS", file=out)
        for row, value in enumerate(lp.row_lo):
            print(f" RHS1 R{row} {value:.17g}", file=out)
        print("BOUNDS", file=out)
        for col, (lo, hi) in enumerate(zip(lp.lo, lp.hi)):
            print(f" LO BND X{col} {lo:.17g}\n UP BND X{col} {hi:.17g}", file=out)
        print("ENDATA", file=out)


def known_optimum(a, seed, cap=1.0):
    """Construct a bounded LP and a primal-dual KKT certificate."""
    a = sparse.csr_matrix(a, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = a.shape[1]
    x = cap * rng.choice((0.0, 0.5, 1.0), n)
    y = rng.uniform(-0.75, 0.75, a.shape[0])
    r = (1 - 2 * x / cap) * rng.uniform(0.25, 1, n)
    cost = a.T @ y + r
    b = a @ x
    return LP(a, cost, np.zeros(n), np.full(n, cap), b, b), x, y


def quality(lp, result, reference):
    x, orig_y = np.asarray(result["primal"]), np.asarray(result["dual"])
    if x.shape != lp.cost.shape or orig_y.shape != lp.row_lo.shape:
        return dict(objective=None, primal_residual=None, dual_residual=None, relative_gap=None,
                    relative_objective_error=None, passes=False)
    ax = lp.a @ x
    primal = float(max(0., (lp.lo - x).max(), (x - lp.hi).max(),
                       (lp.row_lo - ax).max(), (ax - lp.row_hi).max()))
    # Make row prices legal for one-sided and free rows before evaluating
    # the original dual bound. Retain the price corrections in the residual.
    y = np.where(np.isneginf(lp.row_lo), np.minimum(orig_y, 0), orig_y)
    y = np.where(np.isposinf(lp.row_hi), np.maximum(y, 0), y)
    reduced = lp.cost - lp.a.T @ y
    reported = np.asarray(result["reduced_cost"])
    rc_error = (np.max(abs(reduced - reported)) if reported.shape == reduced.shape else float("inf"))
    dual = float(max(np.max(abs(orig_y - y)), rc_error))
    obj = float(lp.cost @ x + lp.offset)
    # The tested LPs have finite variable bounds. Exclude zero price terms
    # explicitly so that unused infinite row bounds cannot produce NaNs.
    if not np.isfinite(lp.lo).all() or not np.isfinite(lp.hi).all():
        raise ValueError("The independent dual-bound check requires finite variable bounds")
    lower = float(lp.row_lo[y > 0] @ y[y > 0] + lp.row_hi[y < 0] @ y[y < 0]
                  + lp.lo[reduced > 0] @ reduced[reduced > 0] + lp.hi[reduced < 0] @ reduced[reduced < 0]
                  + lp.offset)
    scale = max(1., abs(obj if reference is None else reference))
    gap = abs(obj - lower) / scale
    error = None if reference is None else abs(obj - reference) / scale
    valid = bool(result["optimal"] and primal <= 1e-4 and dual <= 1e-4 and gap <= 1e-6
                 and (error is None or error <= 1e-6))
    return dict(objective=obj, primal_residual=primal, dual_residual=dual, relative_gap=gap,
                relative_objective_error=error, passes=valid)
