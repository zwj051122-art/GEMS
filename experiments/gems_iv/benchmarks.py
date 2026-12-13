"""Structurally checked IV-B LP families, transforms, and original-solution maps."""

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Callable

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gems_iii"))
from lp import LP
from r3 import materialize, stock


@dataclass
class BenchmarkCase:
    name: str
    family: str
    seed: int
    lp: LP
    known_objective: float | None
    metadata: dict


@dataclass
class Reformulation:
    name: str
    lp: LP
    recover: Callable[[dict], dict]
    evidence: dict


@dataclass
class NetworkStructure:
    conservation_rows: np.ndarray
    capacity_rows: np.ndarray
    commodity: np.ndarray
    dropped: np.ndarray
    rhs_balanced: bool

    def evidence(self):
        return dict(structure="signed_node_arc_incidence_with_shared_capacities",
                    conservation_rows=len(self.conservation_rows), capacity_rows=len(self.capacity_rows),
                    commodities=len(self.dropped), exact_component_balance=self.rhs_balanced,
                    dropped_rows=self.dropped.tolist())


def equality_rows(lp):
    return (lp.row_lo == lp.row_hi) & np.isfinite(lp.row_lo)


def network_structure(lp):
    """Recover commodities from actual unit signed incidence, independent of LP ordering."""
    equal = equality_rows(lp)
    capacity = np.isneginf(lp.row_lo) & np.isfinite(lp.row_hi)
    if not np.any(equal) or not np.any(capacity) or not np.all(equal | capacity):
        return None
    a = lp.a.tocsc()
    if not a.shape[1] or not np.all(np.diff(a.indptr) == 3):
        return None
    rows, values = a.indices.reshape(-1, 3), a.data.reshape(-1, 3)
    positive = equal[rows] & (values == 1)
    negative = equal[rows] & (values == -1)
    bound = capacity[rows] & (values == 1)
    if not all(np.all(mask.sum(axis=1) == 1) for mask in (positive, negative, bound)):
        return None
    node_rows = np.flatnonzero(equal)
    arc_rows = np.flatnonzero(capacity)
    plus, minus, cap = rows[positive], rows[negative], rows[bound]
    left, right = (np.searchsorted(node_rows, edge) for edge in (plus, minus))
    adjacency = sparse.csr_matrix((np.ones(len(left)), (left, right)), shape=(len(node_rows), len(node_rows)))
    commodities, labels = connected_components(adjacency, directed=False)
    commodity = labels[left]
    counts = np.bincount(np.searchsorted(arc_rows, cap), minlength=len(arc_rows))
    if (commodities < 2 or not np.all(np.bincount(labels) >= 2) or not np.all(counts == commodities)
            or len(np.unique(np.column_stack((cap, commodity)), axis=0)) != a.shape[1]):
        return None
    by_commodity = [node_rows[labels == k] for k in range(commodities)]
    roots = np.array([block[0] for block in by_commodity])
    balanced = all(math.fsum(lp.row_lo[block]) == 0. for block in by_commodity)
    return NetworkStructure(node_rows, arc_rows, commodity, roots, balanced)


def network_candidate(lp, structure):
    """A missing conservation equation is the negative sum of the others in its component."""
    if structure is None or not structure.rhs_balanced:
        return None
    keep = np.ones(lp.a.shape[0], dtype=bool)
    keep[structure.dropped] = False
    candidate = LP(lp.a[keep], lp.cost, lp.lo, lp.hi, lp.row_lo[keep], lp.row_hi[keep], lp.offset)

    def recover(result):
        if result["dual"] is None:
            return result
        y = np.zeros(len(keep))
        y[keep] = result["dual"]
        return dict(result, dual=y)

    return Reformulation("network_remove_redundant_conservation", candidate, recover, structure.evidence())


def plant(a, x, y, seed, row_lo, row_hi):
    """Set the cost from a feasible point and an explicit bounded-LP KKT witness."""
    rng = np.random.default_rng(seed)
    lo, hi = np.zeros(a.shape[1]), np.full(a.shape[1], 2.)
    r = np.where(x == lo, 1., np.where(x == hi, -1., 0.)) * rng.uniform(.125, .5, len(x))
    lp = LP(a, a.T @ y + r, lo, hi, row_lo, row_hi)
    return lp, float(lp.cost @ x)


def network_case(nodes, commodities, seed, holdout=False):
    rng = np.random.default_rng(seed)
    node = np.arange(nodes)
    # A directed ring gives each commodity one connected component. Chords vary by seed.
    chord = (node + rng.integers(2, nodes - 1, size=nodes)) % nodes
    tail, head = np.tile(node, 2), np.r_[(node + 1) % nodes, chord]
    edges = len(tail)
    column = np.arange(edges * commodities)
    block = np.repeat(np.arange(commodities) * nodes, edges)
    a = sparse.csr_matrix((np.repeat([-1., 1., 1.], len(column)),
                           (np.r_[block + np.tile(tail, commodities), block + np.tile(head, commodities),
                                  commodities * nodes + np.tile(np.arange(edges), commodities)],
                            np.tile(column, 3))), shape=(commodities * nodes + edges, len(column)))
    x = rng.choice([0., .5, 1., 1.5, 2.], len(column), p=[.25, .15, .15, .15, .30])
    rhs = a @ x
    nlocal = nodes * commodities
    active_cap = rng.random(edges) < .65
    lo = np.r_[rhs[:nlocal], np.full(edges, -np.inf)]
    hi = np.r_[rhs[:nlocal], rhs[nlocal:] + np.where(active_cap, 0., .5)]
    y = np.r_[rng.uniform(-.5, .5, nlocal), -rng.uniform(.1, .4, edges) * active_cap]
    lp, objective = plant(a, x, y, seed + 711, lo, hi)
    return BenchmarkCase(f"network-n{nodes}-k{commodities}-s{seed}", "network", seed, lp, objective,
                         dict(nodes=nodes, arcs=edges, blocks=commodities, block_width=edges,
                              local_rows=nlocal, holdout=holdout))


@dataclass
class ScenarioStructure:
    tied_rows: np.ndarray
    keep: np.ndarray
    column_group: np.ndarray
    scenarios: int
    column_scenario: np.ndarray
    tree: list[tuple[int, int, int, float]]

    def evidence(self):
        return dict(structure="scenario_blocks_with_tree_nonanticipativity", scenarios=self.scenarios,
                    tied_rows=self.tied_rows.tolist(), local_rows=len(self.keep) - len(self.tied_rows),
                    merged_groups=int(np.sum(np.bincount(self.column_group) > 1)),
                    equality_forest=True)


def scenario_structure(lp):
    """Find unit copy equalities and validate the local scenario decomposition."""
    a = lp.a
    possible = np.flatnonzero(equality_rows(lp) & (lp.row_lo == 0.) & (np.diff(a.indptr) == 2))
    positions = np.column_stack((a.indptr[possible], a.indptr[possible] + 1))
    values = a.data[positions]
    matching = ((values[:, 0] == 1.) & (values[:, 1] == -1.)) | (
        (values[:, 0] == -1.) & (values[:, 1] == 1.))
    rows, positions, values = possible[matching], positions[matching], values[matching]
    if not len(rows):
        return None
    keep = np.ones(a.shape[0], dtype=bool)
    keep[rows] = False
    local = a[keep]
    support = local.copy()
    support.data[:] = 1.
    bipartite = sparse.bmat(((None, support), (support.T, None)), format="csr")
    scenarios, labels = connected_components(bipartite, directed=False)
    column_scenario = labels[local.shape[0]:]
    if (scenarios < 2 or not np.all(np.bincount(column_scenario, minlength=scenarios) >= 2)
            or not len(labels[:local.shape[0]]) or len(np.unique(labels[:local.shape[0]])) != scenarios):
        return None
    connections = a.indices[positions]
    left, right = connections.T
    linked = sparse.csr_matrix((np.ones(len(left)), (left, right)), shape=(a.shape[1], a.shape[1]))
    groups, column_group = connected_components(linked, directed=False)
    group_sizes = np.bincount(column_group)
    if (len(rows) != a.shape[1] - groups or not np.all((group_sizes == 1) | (group_sizes == scenarios))
            or len(np.unique(np.column_stack((column_group, column_scenario)), axis=0)) != a.shape[1]):
        return None

    graph = [[] for _ in range(a.shape[1])]
    for row, (u, v), (u_sign, v_sign) in zip(rows, connections, values):
        graph[u].append((v, row, v_sign))
        graph[v].append((u, row, u_sign))
    visited = np.zeros(a.shape[1], dtype=bool)
    tree = []
    for root, neighbors in enumerate(graph):
        if visited[root] or not neighbors:
            continue
        visited[root] = True
        queue = [root]
        for parent in queue:
            for child, row, child_sign in graph[parent]:
                if not visited[child]:
                    visited[child] = True
                    tree.append((parent, child, row, child_sign))
                    queue.append(child)
    return ScenarioStructure(rows, keep, column_group, scenarios, column_scenario, tree)


def scenario_candidate(lp, structure):
    """Substitute one decision per copy group and recover original KKT quantities."""
    if structure is None or not np.isfinite(lp.lo).all() or not np.isfinite(lp.hi).all():
        return None
    group = structure.column_group
    sizes = np.bincount(group)
    columns = np.arange(len(group))
    lo, hi = np.full(len(sizes), -np.inf), np.full(len(sizes), np.inf)
    np.maximum.at(lo, group, lp.lo)
    np.minimum.at(hi, group, lp.hi)
    if np.any(lo > hi):
        return None
    lower_owner, upper_owner = np.full(len(sizes), len(group)), np.full(len(sizes), len(group))
    at_lower, at_upper = lp.lo == lo[group], lp.hi == hi[group]
    np.minimum.at(lower_owner, group[at_lower], columns[at_lower])
    np.minimum.at(upper_owner, group[at_upper], columns[at_upper])
    substitution = sparse.csr_matrix((np.ones(len(group)), (columns, group)), shape=(len(group), len(sizes)))
    local = lp.a[structure.keep]
    candidate = LP(local @ substitution, np.bincount(group, weights=lp.cost), lo, hi,
                   lp.row_lo[structure.keep], lp.row_hi[structure.keep], lp.offset)

    def recover(result):
        if result["dual"] is None or result["primal"] is None:
            return result
        reduced = np.asarray(result["reduced_cost"])
        prices = np.asarray(result["dual"])
        y = np.zeros(len(structure.keep))
        y[structure.keep] = prices
        owners = np.where(reduced >= 0., lower_owner, upper_owner)
        target_reduced = np.zeros(len(group))
        target_reduced[owners] = reduced
        # A copy group has zero net imbalance. Route subtree sums to the root.
        balances = lp.cost - local.T @ prices - target_reduced
        for parent, child, row, child_sign in reversed(structure.tree):
            y[row] = child_sign * balances[child]
            balances[parent] += balances[child]
        return dict(result, primal=np.asarray(result["primal"])[group], dual=y, reduced_cost=target_reduced)

    return Reformulation("scenario_merge_nonanticipative_copies", candidate, recover, structure.evidence())


def scenario_case(decisions, scenarios, seed, holdout=False):
    rng = np.random.default_rng(seed)
    rows = np.arange(decisions * scenarios)
    ix = np.tile(np.arange(decisions), scenarios)
    start = np.repeat(np.arange(scenarios) * (2 * decisions), decisions)
    tied_x = start[decisions:] + ix[decisions:]
    tie_rows = len(rows) + np.arange(len(tied_x))
    a = sparse.csr_matrix((np.r_[rng.choice([.75, 1., 1.25], len(rows)), np.ones(len(rows)),
                                 np.full(len(rows), .5), np.ones(len(tied_x)), -np.ones(len(tied_x))],
                           (np.r_[rows, rows, rows, tie_rows, tie_rows],
                            np.r_[start+ix, start+decisions+ix, start+decisions+(ix+1) % decisions,
                                  tied_x, ix[decisions:]])),
                          shape=(len(rows) + len(tied_x), 2 * decisions * scenarios))
    levels = np.array([0., .5, 1., 1.5, 2.])
    shared = rng.choice(levels, decisions)
    recourse = rng.choice(levels, (scenarios, decisions))
    x = np.hstack((np.broadcast_to(shared, recourse.shape), recourse)).ravel()
    y = rng.uniform(-.5, .5, a.shape[0]) / scenarios
    rhs = a @ x
    lp, objective = plant(a, x, y, seed + 831, rhs, rhs.copy())
    return BenchmarkCase(f"scenario-d{decisions}-s{scenarios}-seed{seed}", "scenario", seed, lp, objective,
                         dict(decisions=decisions, blocks=scenarios, block_width=2*decisions,
                              local_rows=len(rows), holdout=holdout))


def inventory_case(periods, seed, holdout=False):
    model = materialize(stock(periods, seed), "explicit")
    return BenchmarkCase(f"inventory-t{periods}-s{seed}", "inventory", seed, model, None,
                         dict(periods=periods, blocks=1, block_width=periods,
                              local_rows=periods, holdout=holdout))


def suite_cases():
    for seed in (1709, 3251, 7933):
        held_out = seed == 7933
        for n, k in ((16, 3), (32, 4), (64, 6)):
            yield network_case(n, k, seed, held_out)
        for periods in (64, 192, 512):
            yield inventory_case(periods, seed, held_out)
        for decisions, scenarios in ((16, 3), (32, 5), (48, 8)):
            yield scenario_case(decisions, scenarios, seed, held_out)


def algebraic_candidates(lp):
    """Offer exact transforms with their independent recognition evidence and inverse maps."""
    candidates = (network_candidate(lp, network_structure(lp)), scenario_candidate(lp, scenario_structure(lp)))
    return [candidate for candidate in candidates if candidate is not None]
