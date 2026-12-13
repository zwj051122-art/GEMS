"""Recognize, compose, and verify the GEMS-IV LP rules."""

from dataclasses import dataclass, field, replace
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Callable

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gems_iii"))
import b3_decision
from lp import LP
import r3
import sc1


BOOK = Path(__file__).resolve().parents[2] / "rulebook" / "gems-v0.2.json"


@dataclass(frozen=True)
class Candidate:
    name: str
    backend: str
    initializer: str | None
    rule_ids: tuple[str, ...]
    form: str = "original"
    compatible: bool = True
    reason: str = "identity"


@dataclass(frozen=True)
class Block:
    rows: np.ndarray
    columns: np.ndarray
    model: r3.Cumulative


@dataclass(frozen=True)
class Analysis:
    features: dict
    cumulative: tuple[Block, ...] | None
    crossing_rows: tuple[int, ...]
    candidates: tuple[Candidate, ...]
    conflicts: tuple[str, ...]
    source: LP = field(repr=False, compare=False)


@dataclass(frozen=True)
class Prepared:
    lp: LP
    recover: Callable[[dict], dict]
    proof: dict
    local_rows: int | None = None


def registry(path=BOOK):
    """Return the versioned rule definitions indexed by stable rule ID."""
    book = json.loads(Path(path).read_text(encoding="utf-8"))
    return {rule["rule_id"]: rule for rule in book["entries"]}


@lru_cache(maxsize=1)
def default_rule_ids():
    return frozenset(registry())


def take(lp, rows, columns):
    a = lp.a[rows, :][:, columns].tocsr()
    a.sort_indices()
    return LP(a, lp.cost[columns], lp.lo[columns], lp.hi[columns], lp.row_lo[rows], lp.row_hi[rows], lp.offset)


def parts(a):
    """Connected components of the nonzero row/column bipartite graph."""
    m, n = a.shape
    upper = sparse.csr_matrix((np.ones(a.nnz, dtype=np.int8), a.indices + m,
                              np.r_[a.indptr, np.full(n, a.nnz)]), shape=(m+n, m+n))
    count, labels = connected_components(upper, directed=False)
    row_groups = [[] for _ in range(count)]
    col_groups = [[] for _ in range(count)]
    for i, label in enumerate(labels[:m]):
        row_groups[label].append(i)
    for j, label in enumerate(labels[m:]):
        col_groups[label].append(j)
    return tuple((np.asarray(rows, dtype=int), np.asarray(cols, dtype=int))
                 for rows, cols in zip(row_groups, col_groups))


def recurrence_order(a):
    """Recover period order from signed path edges and one production pivot per row."""
    m, n = a.shape
    at = a.tocsc()
    x = np.full(m, -1)
    z = np.full(m, -1)
    after = np.full(m, -1)
    incoming = np.zeros(m, dtype=int)
    for column in range(n):
        start, stop = at.indptr[column:column+2]
        rows, values = at.indices[start:stop], at.data[start:stop]
        if len(rows) == 1 and values[0] == -1 and x[rows[0]] == -1:
            x[rows[0]] = column
        elif len(rows) == 1 and values[0] == 1 and z[rows[0]] == -1:
            z[rows[0]] = column
        elif len(rows) == 2 and np.count_nonzero(values == 1) == np.count_nonzero(values == -1) == 1:
            start_row, end_row = rows[values == 1][0], rows[values == -1][0]
            if z[start_row] != -1 or incoming[end_row]:
                return None
            z[start_row], after[start_row], incoming[end_row] = column, end_row, 1
        else:
            return None
    starts = np.flatnonzero(incoming == 0)
    if len(starts) != 1 or (x < 0).any() or (z < 0).any():
        return None
    order = []
    row = int(starts[0])
    while row != -1 and len(order) < m:
        order.append(row)
        row = int(after[row])
    if row != -1 or len(order) != m:
        return None
    rows = np.asarray(order)
    return rows, np.r_[x[rows], z[rows]]


def ordered(lp):
    a = lp.a
    m, n = a.shape
    canonical = r3.recognize(lp)
    if canonical is not None:
        return Block(np.arange(m), np.arange(n), canonical)
    if m == n and a.nnz == m*(m+1)//2 and np.all(a.data == 1):
        rows = np.argsort(np.diff(a.indptr), kind="stable")
        degrees = np.bincount(a.indices, minlength=n)
        columns = np.argsort(-degrees, kind="stable")
        if not np.array_equal(np.diff(a.indptr)[rows], np.arange(1, m+1)):
            return None
    elif n == 2*m and m > 0 and a.nnz == 3*m-1 and np.all(abs(a.data) == 1):
        order = recurrence_order(a)
        if order is None:
            return None
        rows, columns = order
    else:
        return None
    model = r3.recognize(take(lp, rows, columns))
    return Block(rows, columns, model) if model is not None else None


def analyze(lp, hardware="", blocks=None, enabled_rules=None):
    """Extract exact structural evidence, eligible candidates and conflicts."""
    source = lp
    a = lp.a
    if not a.has_canonical_format or np.any(a.data == 0):
        a = a.copy()
        a.sum_duplicates()
        a.eliminate_zeros()
        lp = replace(lp, a=a)
    m, n = a.shape
    row_degree = np.diff(a.indptr)
    col_degree = np.bincount(a.indices, minlength=n)
    canonical = ordered(lp)
    components = ((canonical.rows, canonical.columns),) if canonical else parts(a)
    cumulative = (canonical,) if canonical else None
    if not cumulative and len(components) > 1 and m <= n <= 2*m:
        matches = []
        for rows, columns in components:
            if len(rows) == 0 or len(columns) not in (len(rows), 2*len(rows)):
                break
            block = ordered(take(lp, rows, columns))
            if block is None:
                break
            matches.append(Block(rows[block.rows], columns[block.columns], block.model))
        else:
            cumulative = tuple(matches)

    finite = bool(np.isfinite(a.data).all())
    balanced = bool(a.nnz and finite and ((a.data > 0).all() or (a.data < 0).all()
                                           or sc1.balanced(a) is not None))
    features = dict(rows=m, cols=n, nnz=a.nnz, density=a.nnz/(m*n) if m and n else 0.,
                    max_row_nnz=int(row_degree.max(initial=0)), max_col_nnz=int(col_degree.max(initial=0)),
                    mean_row_nnz=float(row_degree.mean()) if m else 0., mean_col_nnz=float(col_degree.mean()) if n else 0.,
                    std_row_nnz=float(row_degree.std()) if m else 0., std_col_nnz=float(col_degree.std()) if n else 0.,
                    component_count=len(components), balanced=int(balanced), blocks=blocks or 0,
                    cumulative_periods=sum(b.model.periods for b in cumulative) if cumulative else 0,
                    coupling_nnz=0, rho=0., coupling_topology="unavailable", hardware=hardware)
    candidates = [Candidate("original_csr_power_iteration", "csr", "A", ()),
                  Candidate("original_cpu_highs", "highs", None, ())]
    if a.nnz and finite:
        if balanced:
            candidates.append(Candidate("original_csr_sc1_sign_certificate", "csr", "D", ("GEMS-SC1",),
                                        reason="raw_sign_balance; recheck scaled operator in native solver"))
        else:
            candidates.append(Candidate("original_csr_sc1_pc_upper_bound", "csr", "C", ("GEMS-SC1",),
                                        reason="sign balance absent; validate PC upper bound at runtime"))
    conflicts = []
    crossing_rows = ()
    if blocks and blocks >= 2 and n and n % blocks == 0:
        coupling, crossing_rows = b3_decision.observed_decomposition(a, blocks)
        crossing_rows = tuple(crossing_rows)
        if crossing_rows:
            topology = b3_decision.features(coupling, blocks, n // blocks)
            features.update(topology)
            features.update(coupling_nnz=coupling.nnz, rho=coupling.nnz/a.nnz,
                            coupling_topology=b3_decision.identify(topology, blocks))
        else:
            features["coupling_topology"] = "uncoupled"
        if 0 < len(crossing_rows) < m:
            candidates.append(Candidate("coupled_fused_sc1_candidate", "fused", "D" if balanced else "C",
                                        ("GEMS-B3", "GEMS-SC1"), "coupled",
                                        reason="candidate after exact row regrouping; requires target measurement"))
    if cumulative:
        candidates.extend([
            Candidate("recurrence_csr_power_iteration", "csr", "A", ("GEMS-R3",), "recurrence"),
            Candidate("recurrence_csr_sc1_sign_certificate", "csr", "D", ("GEMS-R3", "GEMS-SC1"), "recurrence",
                      reason="exact period map; apply SC1 after conversion"),
        ])
        if len(cumulative) == 1 and cumulative[0].model.original_form == "explicit":
            candidates.append(Candidate("explicit_cumulative_scan_power_iteration", "scan", "A", ("GEMS-R3",), "explicit",
                                        reason="strict canonical unit prefix after permutation"))
        conflicts.append("The single-prefix Scan backend requires an explicit unit-prefix operator; recurrence uses CSR.")
        if crossing_rows:
            conflicts.append("Recompute the coupling partition after introducing recurrence columns; the old row split is stale.")
        if len(cumulative) > 1:
            conflicts.append("Apply Scan only per component after verification; the native kernel implements one prefix.")
    enabled = default_rule_ids() if enabled_rules is None else default_rule_ids().intersection(enabled_rules)
    candidates = tuple(c for c in candidates if enabled.issuperset(c.rule_ids))
    return Analysis(features, cumulative, crossing_rows, candidates, tuple(conflicts), source)


def scatter(value, indices):
    if value is None:
        return None
    restored = np.empty_like(value)
    restored[indices] = value
    return restored


def recover_blocks(result, blocks, form, shape):
    values = ("primal", "dual", "reduced_cost")
    if any(result.get(key) is None for key in values):
        return result
    m, n = shape
    primal, dual, reduced = np.empty(n), np.empty(m), np.empty(n)
    row_start = col_start = 0
    for block in blocks:
        t = block.model.periods
        nvars = t*(2 if form == "recurrence" else 1)
        cols = slice(col_start, col_start+nvars)
        restored = r3.recover(dict(primal=result["primal"][cols],
                                   dual=result["dual"][row_start:row_start+t],
                                   reduced_cost=result["reduced_cost"][cols]), block.model.original_form, form, t)
        primal[block.columns] = restored["primal"]
        dual[block.rows] = restored["dual"]
        reduced[block.columns] = restored["reduced_cost"]
        row_start += t
        col_start += nvars
    return dict(result, primal=primal, dual=dual, reduced_cost=reduced)


def assemble(lp, blocks, form):
    reformulated = [r3.materialize(block.model, form) for block in blocks]
    a = sparse.block_diag([block.a for block in reformulated], format="csr") if len(blocks) > 1 else reformulated[0].a
    values = [np.concatenate([getattr(block, attribute) for block in reformulated])
              for attribute in ("cost", "lo", "hi", "row_lo", "row_hi")]
    return LP(a, *values, lp.offset)


def materialize(lp, analysis, candidate):
    """Prepare one checked candidate with inverse primal and dual maps."""
    if candidate not in analysis.candidates or not candidate.compatible:
        raise ValueError("Expected a compatible candidate from analyze")
    if lp is not analysis.source:
        raise ValueError("Run analysis again after replacing the LP")
    if candidate.form == "original":
        return Prepared(lp, lambda result: result, dict(verified=True, kind="identity"))
    if candidate.form == "coupled":
        m, n = lp.a.shape
        nonlocal_rows = np.asarray(analysis.crossing_rows)
        local = np.setdiff1d(np.arange(m), nonlocal_rows, assume_unique=True)
        rows = np.r_[local, nonlocal_rows]
        if len(rows) != m or len(set(rows)) != m:
            raise ValueError("Coupling row permutation does not cover the model")
        prepared = take(lp, rows, np.arange(n)) if np.any(rows != np.arange(m)) else lp
        return Prepared(prepared, lambda result: dict(result, dual=scatter(result["dual"], rows)),
                        dict(verified=True, kind="row_permutation", local_rows=len(local),
                             crossing_rows=len(nonlocal_rows), rule="GEMS-B3"), local_rows=len(local))

    blocks = analysis.cumulative
    if not blocks:
        raise ValueError("No exact cumulative structure")
    proof = dict(verified=True, kind="cumulative_equivalence", form=candidate.form,
                 periods=[block.model.periods for block in blocks],
                 algebra="D @ unit_prefix = I; additive objective and inverse primal/dual map")
    if len(blocks) == 1 and blocks[0].model.original_form == candidate.form:
        block = blocks[0]
        normal_order = (np.array_equal(block.rows, np.arange(lp.a.shape[0]))
                        and np.array_equal(block.columns, np.arange(lp.a.shape[1])))
        if normal_order:
            return Prepared(lp, lambda result: result, proof)
        reformulated = take(lp, block.rows, block.columns)
    else:
        reformulated = assemble(lp, blocks, candidate.form)
    return Prepared(reformulated, lambda result: recover_blocks(result, blocks, candidate.form, lp.a.shape), proof)


def lift_original_coordinates(lp, blocks):
    """Lift all prefix rows before partitioning the enlarged matrix."""
    m, n = lp.a.shape
    coordinates = []
    for block in blocks:
        rows = block.rows
        columns = np.r_[block.columns, n+rows, n+rows[:-1]]
        r = np.r_[rows, rows, rows[1:]]
        values = np.r_[-np.ones(len(rows)), np.ones(len(rows)), -np.ones(len(rows)-1)]
        coordinates.append((r, columns, values))
    r, c, values = [np.concatenate(group) for group in zip(*coordinates)]
    a = sparse.csr_matrix((values, (r, c)), shape=(m, n+m))
    return LP(a, np.r_[lp.cost, np.zeros(m)], np.r_[lp.lo, lp.row_lo],
              np.r_[lp.hi, lp.row_hi], np.zeros(m), np.zeros(m), lp.offset)


def compare_orders(lp):
    """Exercise both rule orders on an exact independent explicit-prefix family."""
    started = perf_counter()
    analysis = analyze(lp)
    elapsed_analysis = perf_counter() - started
    blocks = analysis.cumulative
    if not blocks or len(blocks) < 2 or any(b.model.original_form != "explicit" for b in blocks):
        return dict(compatible=False, reason="requires multiple independent exact explicit prefixes")
    candidate = next(c for c in analysis.candidates if c.name == "recurrence_csr_power_iteration")
    started = perf_counter()
    first = materialize(lp, analysis, candidate).lp
    elapsed_first = perf_counter() - started

    started = perf_counter()
    lifted = lift_original_coordinates(lp, blocks)
    partitions = parts(lifted.a)
    expected = {(tuple(sorted(b.rows)), tuple(sorted(np.r_[b.columns, lp.a.shape[1]+b.rows]))) for b in blocks}
    found = {(tuple(rows), tuple(columns)) for rows, columns in partitions}
    rows = np.concatenate([b.rows for b in blocks])
    columns = np.concatenate([np.r_[b.columns, lp.a.shape[1]+b.rows] for b in blocks])
    second = take(lifted, rows, columns)
    matches = (found == expected and (first.a != second.a).nnz == 0 and first.offset == second.offset
               and all(np.array_equal(getattr(first, attr), getattr(second, attr))
                       for attr in ("cost", "lo", "hi", "row_lo", "row_hi")))
    elapsed_second = perf_counter() - started
    return dict(compatible=bool(matches), structure_verified=True, found_components=len(found),
                rows=first.a.shape[0], cols=first.a.shape[1], nnz=first.a.nnz,
                recognition_ms=1000*elapsed_analysis,
                decompose_then_recur_ms=1000*elapsed_first,
                global_recur_then_decompose_ms=1000*elapsed_second)
