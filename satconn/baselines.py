"""Baseline heuristics and exact joint L1-L3 MILP oracle."""

from typing import Dict

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from satconn.config import SimConfig
from satconn.decoders import decode_greedy_b_matching
from satconn.env import NODE_GROUND, NODE_MOBILE, NODE_SAT


class GreedyCapacityPolicy:
    """Myopic greedy baseline scoring edges purely by instantaneous raw capacity."""

    name = "GreedyCapacity"

    def select_action(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        scores = obs["raw_capacity_gbps"]
        return decode_greedy_b_matching(
            scores, obs["mask"], obs["max_ports"], threshold=0.0
        )


class LookaheadHeuristicPolicy:
    """Temporospatial heuristic combining effective capacity, lookahead visibility, queue urgency, and link retention."""

    name = "LookaheadHeuristic"

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg

    def select_action(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        mask = obs["mask"]
        eff_cap = obs["eff_capacity_gbps"]
        rem_vis = obs["remaining_visibility"]
        was_active = obs["prev_adj"]
        queues = obs["queues_gb"]
        node_types = obs["node_types"]

        max_q = max(self.cfg.max_queue_gb, 1.0)
        urgency = np.where(
            node_types == NODE_MOBILE,
            1.0 + 1.5 * (queues / max_q),
            np.where(node_types == NODE_GROUND, 1.25, 1.0),
        )
        pair_boost = 0.5 * (urgency[:, None] + urgency[None, :])

        # Penalize short-lived links and reward retaining active links
        scores = (
            eff_cap * (0.7 + 0.5 * rem_vis) * pair_boost
            + 2.0 * was_active
            - 0.05 * obs["propagation_ms"]
        )
        scores = np.where(mask > 0.5, scores, -1e9)
        return decode_greedy_b_matching(
            scores, mask, obs["max_ports"], threshold=0.0
        )


class ExactMILPOracle:
    """Exact joint L1 topology (b-matching) + L3 multi-hop flow MILP oracle using HiGHS."""

    name = "ExactMILPOracle"

    def __init__(self, cfg: SimConfig, time_limit: float = 0.5):
        self.cfg = cfg
        self.time_limit = time_limit
        self.fallback = LookaheadHeuristicPolicy(cfg)
        self.fallback_count = 0
        self.solve_count = 0

    def select_action(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        self.solve_count += 1
        mask = obs["mask"] > 0.5
        n = mask.shape[0]
        iu, ju = np.triu_indices(n, k=1)
        valid = mask[iu, ju]
        iu = iu[valid]
        ju = ju[valid]
        m_edges = int(iu.size)

        if m_edges == 0:
            return np.zeros((n, n), dtype=np.float32)

        node_types = obs["node_types"]
        mobile_nodes = np.where(node_types == NODE_MOBILE)[0]
        n_mob = int(mobile_nodes.size)
        mob_lookup = {int(node): idx for idx, node in enumerate(mobile_nodes)}

        eff_cap_gb = obs["eff_capacity_gbps"][iu, ju] * self.cfg.slot_duration_sec
        prop_ms = obs["propagation_ms"][iu, ju]
        rem_vis = obs["remaining_visibility"][iu, ju]
        was_active = obs["prev_adj"][iu, ju]
        queues = obs["queues_gb"]
        max_ports = obs["max_ports"].astype(np.float64)

        # Decision variables:
        # [0 .. E-1]: x_e in {0, 1}
        # [E .. 2E-1]: f_plus_e >= 0 (u -> v)
        # [2E .. 3E-1]: f_minus_e >= 0 (v -> u)
        # [3E .. 3E+M-1]: y_m in [0, queue_m] (delivered from mobile m)
        n_vars = 3 * m_edges + n_mob

        c = np.zeros(n_vars, dtype=np.float64)
        # Link activation: churn + tiny tie-break cost - visibility bonus
        c[:m_edges] = (
            self.cfg.w_churn * (1.0 - was_active)
            - self.cfg.w_visibility * rem_vis
            + 0.005
        )
        # Flow latency penalty
        lat_coef = self.cfg.w_latency / (10.0 * self.cfg.slot_duration_sec)
        c[m_edges : 2 * m_edges] = lat_coef * prop_ms
        c[2 * m_edges : 3 * m_edges] = lat_coef * prop_ms

        # Delivered mobile throughput reward (prioritize high-queue mobile nodes)
        q_mob = queues[mobile_nodes]
        urgency_weight = 1.0 + 0.35 * (q_mob / max(self.cfg.max_queue_gb, 1.0))
        c[3 * m_edges :] = -(self.cfg.w_throughput / self.cfg.slot_duration_sec) * urgency_weight

        integrality = np.zeros(n_vars, dtype=np.int64)
        integrality[:m_edges] = 1

        lb = np.zeros(n_vars, dtype=np.float64)
        ub = np.full(n_vars, np.inf, dtype=np.float64)
        ub[:m_edges] = 1.0
        ub[3 * m_edges :] = np.maximum(0.0, q_mob)

        # Prevent ground stations from sending outgoing flow and mobile nodes from receiving transit flow
        for e_idx in range(m_edges):
            u = int(iu[e_idx])
            v = int(ju[e_idx])
            if node_types[u] == NODE_GROUND or node_types[v] == NODE_MOBILE:
                ub[m_edges + e_idx] = 0.0
            if node_types[v] == NODE_GROUND or node_types[u] == NODE_MOBILE:
                ub[2 * m_edges + e_idx] = 0.0
            # Bound flow by eff_cap_gb when feasible
            if ub[m_edges + e_idx] > 0.0:
                ub[m_edges + e_idx] = eff_cap_gb[e_idx]
            if ub[2 * m_edges + e_idx] > 0.0:
                ub[2 * m_edges + e_idx] = eff_cap_gb[e_idx]

        # Build sparse constraint matrix
        rows = []
        cols = []
        vals = []
        row_lb = []
        row_ub = []
        row_idx = 0

        # 1. Degree constraints: sum_{e incident to v} x_e <= max_ports[v]
        for e_idx in range(m_edges):
            u = int(iu[e_idx])
            v = int(ju[e_idx])
            rows.extend([u, v])
            cols.extend([e_idx, e_idx])
            vals.extend([1.0, 1.0])
        row_lb.extend([-np.inf] * n)
        row_ub.extend(max_ports.tolist())
        row_idx += n

        # 2. Capacity coupling: f_plus + f_minus - cap * x_e <= 0
        for e_idx in range(m_edges):
            r = row_idx + e_idx
            rows.extend([r, r, r])
            cols.extend([e_idx, m_edges + e_idx, 2 * m_edges + e_idx])
            vals.extend([-eff_cap_gb[e_idx], 1.0, 1.0])
        row_lb.extend([-np.inf] * m_edges)
        row_ub.extend([0.0] * m_edges)
        row_idx += m_edges

        # 3. Flow conservation for satellites (== 0) and mobile nodes (out - in - y_m == 0)
        non_ground_nodes = np.where(node_types != NODE_GROUND)[0]
        node_to_flow_row = {int(node): row_idx + k for k, node in enumerate(non_ground_nodes)}
        for e_idx in range(m_edges):
            u = int(iu[e_idx])
            v = int(ju[e_idx])
            if u in node_to_flow_row:
                ru = node_to_flow_row[u]
                rows.extend([ru, ru])
                cols.extend([m_edges + e_idx, 2 * m_edges + e_idx])
                vals.extend([1.0, -1.0])
            if v in node_to_flow_row:
                rv = node_to_flow_row[v]
                rows.extend([rv, rv])
                cols.extend([m_edges + e_idx, 2 * m_edges + e_idx])
                vals.extend([-1.0, 1.0])
        for m_node, m_k in mob_lookup.items():
            rm = node_to_flow_row[m_node]
            rows.append(rm)
            cols.append(3 * m_edges + m_k)
            vals.append(-1.0)

        n_flow_rows = len(non_ground_nodes)
        row_lb.extend([0.0] * n_flow_rows)
        row_ub.extend([0.0] * n_flow_rows)
        row_idx += n_flow_rows

        A = sparse.csc_matrix((vals, (rows, cols)), shape=(row_idx, n_vars))
        constraints = LinearConstraint(A, lb=np.array(row_lb), ub=np.array(row_ub))
        bounds = Bounds(lb=lb, ub=ub)

        res = milp(
            c=c,
            integrality=integrality,
            bounds=bounds,
            constraints=constraints,
            options={"time_limit": self.time_limit, "mip_rel_gap": 0.01},
        )
        if res.x is None:
            self.fallback_count += 1
            return self.fallback.select_action(obs)

        adj = np.zeros((n, n), dtype=np.float32)
        chosen = res.x[:m_edges] > 0.5
        for u, v in zip(iu[chosen], ju[chosen]):
            adj[u, v] = 1.0
            adj[v, u] = 1.0
        return adj
