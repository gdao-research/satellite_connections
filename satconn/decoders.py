"""Constraint decoders for converting pairwise edge scores into valid b-matchings."""

from typing import Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp


def decode_row_topk(
    scores: np.ndarray,
    mask: np.ndarray,
    max_ports: np.ndarray,
    threshold: float = 0.0,
    require_mutual: bool = True,
) -> np.ndarray:
    """Decode an asymmetric or symmetric score matrix using row-wise top-k.

    Each node i selects up to max_ports[i] feasible neighbors j with
    scores[i, j] > threshold. If require_mutual=True, an undirected link (i, j)
    is formed only when both i selects j and j selects i.
    """
    n = scores.shape[0]
    feasible = mask.astype(bool) & ~np.eye(n, dtype=bool)
    directed = np.zeros((n, n), dtype=bool)

    for i in range(n):
        cap = int(max_ports[i])
        if cap <= 0:
            continue
        candidates = np.where(feasible[i] & (scores[i] > threshold))[0]
        if candidates.size == 0:
            continue
        if candidates.size > cap:
            order = np.argsort(-scores[i, candidates], kind="mergesort")
            candidates = candidates[order[:cap]]
        directed[i, candidates] = True

    if require_mutual:
        adj = directed & directed.T
    else:
        # Union can violate degree caps, so keep only mutual or resolve greedily;
        # here we project union by keeping mutual first then greedy if needed,
        # though mutual is the physical default for directional links.
        adj = directed | directed.T
        adj = decode_greedy_b_matching(
            np.where(adj, 0.5 * (scores + scores.T) + 1e3, -1e9),
            mask,
            max_ports,
            threshold=0.0,
        ).astype(bool)
    return adj.astype(np.float32)


def decode_greedy_b_matching(
    scores: np.ndarray,
    mask: np.ndarray,
    max_ports: np.ndarray,
    threshold: float = 0.0,
) -> np.ndarray:
    """Symmetrize scores and greedily construct a valid heterogeneous b-matching."""
    n = scores.shape[0]
    sym_scores = 0.5 * (scores + scores.T)
    feasible = mask.astype(bool) & ~np.eye(n, dtype=bool)

    iu, ju = np.triu_indices(n, k=1)
    edge_mask = feasible[iu, ju] & (sym_scores[iu, ju] > threshold)
    iu = iu[edge_mask]
    ju = ju[edge_mask]

    adj = np.zeros((n, n), dtype=np.float32)
    if iu.size == 0:
        return adj

    weights = sym_scores[iu, ju]
    order = np.argsort(-weights, kind="mergesort")
    deg = np.zeros(n, dtype=np.int64)
    caps = max_ports.astype(np.int64)

    for idx in order:
        u = int(iu[idx])
        v = int(ju[idx])
        if deg[u] < caps[u] and deg[v] < caps[v]:
            adj[u, v] = 1.0
            adj[v, u] = 1.0
            deg[u] += 1
            deg[v] += 1

    return adj


def decode_exact_b_matching(
    scores: np.ndarray,
    mask: np.ndarray,
    max_ports: np.ndarray,
    threshold: float = 0.0,
    time_limit: float = 0.25,
) -> np.ndarray:
    """Solve exact maximum-weight b-matching via HiGHS MILP."""
    n = scores.shape[0]
    sym_scores = 0.5 * (scores + scores.T)
    feasible = mask.astype(bool) & ~np.eye(n, dtype=bool)

    iu, ju = np.triu_indices(n, k=1)
    edge_mask = feasible[iu, ju] & (sym_scores[iu, ju] > threshold)
    iu = iu[edge_mask]
    ju = ju[edge_mask]

    adj = np.zeros((n, n), dtype=np.float32)
    m = int(iu.size)
    if m == 0:
        return adj

    weights = sym_scores[iu, ju].astype(np.float64)
    # Maximize weights^T x  <=>  minimize -weights^T x
    c = -weights

    # Node incidence matrix A of shape (n, m)
    rows = np.concatenate([iu, ju])
    cols = np.concatenate([np.arange(m), np.arange(m)])
    vals = np.ones(2 * m, dtype=np.float64)
    A = sparse.csc_matrix((vals, (rows, cols)), shape=(n, m))

    constraints = LinearConstraint(A, lb=-np.inf * np.ones(n), ub=max_ports.astype(np.float64))
    integrality = np.ones(m, dtype=np.int64)
    bounds = Bounds(lb=np.zeros(m), ub=np.ones(m))

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": time_limit, "mip_rel_gap": 1e-4},
    )
    if not res.success or res.x is None:
        return decode_greedy_b_matching(scores, mask, max_ports, threshold=threshold)

    chosen = res.x > 0.5
    for u, v in zip(iu[chosen], ju[chosen]):
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    return adj


def count_constraint_violations(
    adj: np.ndarray,
    mask: np.ndarray,
    max_ports: np.ndarray,
) -> Tuple[int, dict]:
    """Count symmetry, feasibility, self-loop, and degree-cap violations."""
    n = adj.shape[0]
    binary = adj > 0.5
    sym_err = int(np.sum(binary != binary.T) // 2)
    diag_err = int(np.sum(np.diag(binary)))
    infeasible_err = int(np.sum(np.triu(binary & ~(mask > 0.5), k=1)))
    deg = np.sum(binary, axis=1)
    deg_err = int(np.sum(np.maximum(0, deg - max_ports)))
    total = sym_err + diag_err + infeasible_err + deg_err
    return total, {
        "symmetry": sym_err,
        "self_loop": diag_err,
        "infeasible": infeasible_err,
        "degree": deg_err,
    }
