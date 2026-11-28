"""3D Temporospatial Satellite-Ground-Mobile Network Simulator (ECEF kinematics)."""

import heapq
from typing import Dict, List, Optional, Tuple

import numpy as np

from satconn.config import SimConfig
from satconn.decoders import count_constraint_violations

NODE_SAT = 0
NODE_GROUND = 1
NODE_MOBILE = 2

EARTH_MU_KM3_S2 = 398600.4418
EARTH_OMEGA_RAD_S = 7.2921159e-5
SPEED_OF_LIGHT_KM_MS = 299.792458


def _latlon_alt_to_ecef(
    lat_rad: np.ndarray, lon_rad: np.ndarray, alt_km: np.ndarray, earth_radius_km: float
) -> np.ndarray:
    """Convert geocentric (lat, lon, alt) to 3D ECEF coordinates in km."""
    r = earth_radius_km + alt_km
    cos_lat = np.cos(lat_rad)
    x = r * cos_lat * np.cos(lon_rad)
    y = r * cos_lat * np.sin(lon_rad)
    z = r * np.sin(lat_rad)
    return np.stack([x, y, z], axis=-1)


class SatelliteNetworkEnv:
    """Simulated multi-domain network of LEO satellites, ground stations, and moving objects."""

    def __init__(self, cfg: Optional[SimConfig] = None):
        self.cfg = cfg or SimConfig()
        self.n_sats = self.cfg.num_sats
        self.n_ground = self.cfg.num_ground
        self.n_mobile = self.cfg.num_mobile
        self.n_nodes = self.cfg.num_nodes

        self.node_types = np.concatenate(
            [
                np.full(self.n_sats, NODE_SAT, dtype=np.int64),
                np.full(self.n_ground, NODE_GROUND, dtype=np.int64),
                np.full(self.n_mobile, NODE_MOBILE, dtype=np.int64),
            ]
        )
        self.max_ports = np.concatenate(
            [
                np.full(self.n_sats, self.cfg.sat_ports, dtype=np.int64),
                np.full(self.n_ground, self.cfg.ground_ports, dtype=np.int64),
                np.full(self.n_mobile, self.cfg.mobile_ports, dtype=np.int64),
            ]
        )

        self.sat_idx = np.arange(0, self.n_sats)
        self.ground_idx = np.arange(self.n_sats, self.n_sats + self.n_ground)
        self.mobile_idx = np.arange(self.n_sats + self.n_ground, self.n_nodes)

        self.rng = np.random.default_rng(0)
        self.t = 0
        self.queues_gb = np.zeros(self.n_nodes, dtype=np.float64)
        self.prev_adj = np.zeros((self.n_nodes, self.n_nodes), dtype=np.float32)

        # State arrays initialized in reset()
        self._sat_raan0 = np.zeros(self.n_sats)
        self._sat_u0 = np.zeros(self.n_sats)
        self._sat_inc = np.deg2rad(self.cfg.inclination_deg)
        self._sat_r = self.cfg.earth_radius_km + self.cfg.altitude_km
        self._sat_omega = np.sqrt(EARTH_MU_KM3_S2 / (self._sat_r ** 3))

        self._ground_pos = np.zeros((self.n_ground, 3))
        self._mobile_p0 = np.zeros((self.n_mobile, 3))
        self._mobile_tangent0 = np.zeros((self.n_mobile, 3))
        self._mobile_ang_speed = np.zeros(self.n_mobile)
        self._mobile_alt = np.zeros(self.n_mobile)

        self._storm_p0 = np.zeros((self.cfg.num_storms, 3))
        self._storm_tangent0 = np.zeros((self.cfg.num_storms, 3))
        self._storm_ang_speed = np.zeros(self.cfg.num_storms)
        self._storm_severity = np.zeros(self.cfg.num_storms)

        self._cached_step = -1
        self._cached_physics: Optional[dict] = None

    def reset(self, seed: Optional[int] = None) -> Dict[str, np.ndarray]:
        """Reset orbital phases, mobile tracks, storms, and queues for a new episode."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.t = 0
        self._cached_step = -1
        self._cached_physics = None
        self.prev_adj = np.zeros((self.n_nodes, self.n_nodes), dtype=np.float32)

        # Walker-Delta constellation with small randomized global phase offset
        phase_offset = self.rng.uniform(0.0, 2.0 * np.pi)
        raan_list, u_list = [], []
        for p in range(self.cfg.num_planes):
            raan = phase_offset + 2.0 * np.pi * p / self.cfg.num_planes
            for s in range(self.cfg.sats_per_plane):
                # Phasing factor F=1 staggered across planes
                u = (
                    2.0 * np.pi * s / self.cfg.sats_per_plane
                    + 2.0 * np.pi * p / self.n_sats
                )
                raan_list.append(raan)
                u_list.append(u)
        self._sat_raan0 = np.array(raan_list, dtype=np.float64)
        self._sat_u0 = np.array(u_list, dtype=np.float64)

        # Ground stations distributed globally across mid-latitudes with slight jitter
        base_lats_deg = np.array(
            [37.0, 51.0, 35.0, -33.0, 25.0, -23.0, 40.7, 50.1, 1.3, -26.2, 19.1, -33.4]
        )
        base_lons_deg = np.array(
            [-122.0, -0.1, 139.7, 151.2, 55.3, -46.6, -74.0, 8.7, 103.8, 28.0, 72.9, -70.7]
        )
        if self.n_ground <= len(base_lats_deg):
            g_lats = np.deg2rad(base_lats_deg[: self.n_ground] + self.rng.normal(0.0, 4.0, self.n_ground))
            g_lons = np.deg2rad(base_lons_deg[: self.n_ground] + self.rng.normal(0.0, 6.0, self.n_ground))
        else:
            g_lats = np.deg2rad(self.rng.uniform(-50.0, 50.0, self.n_ground))
            g_lons = np.deg2rad(self.rng.uniform(-180.0, 180.0, self.n_ground))
        self._ground_pos = _latlon_alt_to_ecef(
            g_lats, g_lons, np.zeros(self.n_ground), self.cfg.earth_radius_km
        )

        # Moving objects: half aircraft (10 km, 900 km/h), half ships (0 km, 45 km/h)
        m_lats = np.deg2rad(self.rng.uniform(-48.0, 48.0, self.n_mobile))
        m_lons = np.deg2rad(self.rng.uniform(-180.0, 180.0, self.n_mobile))
        self._mobile_alt = np.array(
            [10.0 if i < self.n_mobile // 2 else 0.0 for i in range(self.n_mobile)],
            dtype=np.float64,
        )
        speeds_km_s = np.array(
            [900.0 / 3600.0 if i < self.n_mobile // 2 else 45.0 / 3600.0 for i in range(self.n_mobile)],
            dtype=np.float64,
        )
        m_pos = _latlon_alt_to_ecef(m_lats, m_lons, self._mobile_alt, self.cfg.earth_radius_km)
        self._mobile_p0, self._mobile_tangent0 = self._init_great_circle_tracks(m_pos)
        self._mobile_ang_speed = speeds_km_s / (self.cfg.earth_radius_km + self._mobile_alt)

        # Drifting weather storm cells (30-60 km/h)
        if self.cfg.num_storms > 0:
            s_lats = np.deg2rad(self.rng.uniform(-48.0, 48.0, self.cfg.num_storms))
            s_lons = np.deg2rad(self.rng.uniform(-180.0, 180.0, self.cfg.num_storms))
            s_pos = _latlon_alt_to_ecef(
                s_lats, s_lons, np.zeros(self.cfg.num_storms), self.cfg.earth_radius_km
            )
            self._storm_p0, self._storm_tangent0 = self._init_great_circle_tracks(s_pos)
            self._storm_ang_speed = self.rng.uniform(25.0, 65.0, self.cfg.num_storms) / (
                3600.0 * self.cfg.earth_radius_km
            )
            self._storm_severity = self.rng.uniform(0.35, 0.75, self.cfg.num_storms)

        # Initial mobile queues so step 0 already has traffic to route
        self.queues_gb = np.zeros(self.n_nodes, dtype=np.float64)
        self.queues_gb[self.mobile_idx] = self.rng.uniform(
            5.0, 25.0, size=self.n_mobile
        )

        return self.get_observation()

    def _init_great_circle_tracks(self, pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Given 3D positions, generate unit position and orthogonal unit tangent vectors."""
        norms = np.linalg.norm(pos, axis=-1, keepdims=True)
        p_hat = pos / np.maximum(norms, 1e-9)
        rand_vec = self.rng.normal(size=pos.shape)
        # Project out radial component
        proj = rand_vec - np.sum(rand_vec * p_hat, axis=-1, keepdims=True) * p_hat
        proj_norm = np.linalg.norm(proj, axis=-1, keepdims=True)
        # Guard degenerate collinear random draw
        bad = (proj_norm[:, 0] < 1e-6)
        if np.any(bad):
            fallback = np.array([1.0, 0.0, 0.0])
            proj[bad] = fallback - np.sum(fallback * p_hat[bad], axis=-1, keepdims=True) * p_hat[bad]
            proj_norm = np.linalg.norm(proj, axis=-1, keepdims=True)
        t_hat = proj / proj_norm
        return p_hat, t_hat

    def _compute_kinematics(self, step_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pure function computing 3D positions (N,3), velocities (N,3), and storm centers (S,3) at step_idx."""
        t_sec = step_idx * self.cfg.slot_duration_sec

        # Satellites in Earth-fixed frame
        raan = self._sat_raan0 - EARTH_OMEGA_RAD_S * t_sec
        u = self._sat_u0 + self._sat_omega * t_sec
        cos_u, sin_u = np.cos(u), np.sin(u)
        cos_o, sin_o = np.cos(raan), np.sin(raan)
        cos_i, sin_i = np.cos(self._sat_inc), np.sin(self._sat_inc)

        r = self._sat_r
        sat_pos = np.stack(
            [
                r * (cos_o * cos_u - sin_o * sin_u * cos_i),
                r * (sin_o * cos_u + cos_o * sin_u * cos_i),
                r * (sin_u * sin_i),
            ],
            axis=-1,
        )
        # Orbital velocity in ECEF (time derivative of above)
        du = self._sat_omega
        draan = -EARTH_OMEGA_RAD_S
        sat_vel = np.stack(
            [
                r
                * (
                    (-sin_o * draan * cos_u - cos_o * sin_u * du)
                    - (cos_o * draan * sin_u * cos_i + sin_o * cos_u * du * cos_i)
                ),
                r
                * (
                    (cos_o * draan * cos_u - sin_o * sin_u * du)
                    + (-sin_o * draan * sin_u * cos_i + cos_o * cos_u * du * cos_i)
                ),
                r * (cos_u * du * sin_i),
            ],
            axis=-1,
        )

        # Fixed ground stations (zero velocity in ECEF)
        ground_pos = self._ground_pos
        ground_vel = np.zeros_like(ground_pos)

        # Moving objects along great circles
        theta_m = self._mobile_ang_speed * t_sec
        r_m = (self.cfg.earth_radius_km + self._mobile_alt)[:, None]
        cos_tm, sin_tm = np.cos(theta_m)[:, None], np.sin(theta_m)[:, None]
        mobile_pos = r_m * (cos_tm * self._mobile_p0 + sin_tm * self._mobile_tangent0)
        mobile_vel = (
            r_m
            * self._mobile_ang_speed[:, None]
            * (-sin_tm * self._mobile_p0 + cos_tm * self._mobile_tangent0)
        )

        pos = np.concatenate([sat_pos, ground_pos, mobile_pos], axis=0)
        vel = np.concatenate([sat_vel, ground_vel, mobile_vel], axis=0)

        if self.cfg.num_storms > 0:
            theta_s = self._storm_ang_speed * t_sec
            cos_ts, sin_ts = np.cos(theta_s)[:, None], np.sin(theta_s)[:, None]
            storm_pos = self.cfg.earth_radius_km * (
                cos_ts * self._storm_p0 + sin_ts * self._storm_tangent0
            )
        else:
            storm_pos = np.zeros((0, 3), dtype=np.float64)

        return pos, vel, storm_pos

    def compute_positions_and_mask(
        self, step_offset: int = 0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute positions, velocities, distances, feasibility mask, and node weather attenuation at t + step_offset."""
        pos, vel, storm_pos = self._compute_kinematics(self.t + step_offset)
        n = self.n_nodes

        # Pairwise difference and Euclidean distance
        diff = pos[None, :, :] - pos[:, None, :]  # (N, N, 3): vector from i to j
        dist_km = np.linalg.norm(diff, axis=-1)

        mask = np.zeros((n, n), dtype=bool)
        min_sin_el = np.sin(np.deg2rad(self.cfg.min_elevation_deg))
        min_grazing_r = self.cfg.earth_radius_km + self.cfg.min_isl_grazing_alt_km

        # 1. Sat-Sat ISLs: range check + exact segment-to-origin Earth-occlusion check
        ns = self.n_sats
        p_sat = pos[:ns]
        d_sat = diff[:ns, :ns]  # p_j - p_i
        seg_len_sq = np.sum(d_sat * d_sat, axis=-1)
        # Parameter t* minimizing ||p_i + t*(p_j - p_i)||^2 on t in [0, 1]
        dot_pi_d = np.sum(p_sat[:, None, :] * d_sat, axis=-1)
        t_star = np.clip(-dot_pi_d / np.maximum(seg_len_sq, 1e-9), 0.0, 1.0)
        closest = p_sat[:, None, :] + t_star[:, :, None] * d_sat
        closest_r = np.linalg.norm(closest, axis=-1)

        isl_ok = (
            (dist_km[:ns, :ns] <= self.cfg.max_isl_range_km)
            & (closest_r >= min_grazing_r)
        )
        np.fill_diagonal(isl_ok, False)
        mask[:ns, :ns] = isl_ok

        # 2. Sat-Surface (Ground + Mobile): range check + elevation angle check
        surf_pos = pos[ns:]
        surf_norm = surf_pos / np.maximum(np.linalg.norm(surf_pos, axis=-1, keepdims=True), 1e-9)
        vec_surf_to_sat = p_sat[None, :, :] - surf_pos[:, None, :]  # (N_surf, N_sat, 3)
        dist_surf_sat = dist_km[ns:, :ns]
        sin_el = np.sum(vec_surf_to_sat * surf_norm[:, None, :], axis=-1) / np.maximum(
            dist_surf_sat, 1e-9
        )
        access_ok = (dist_surf_sat <= self.cfg.max_access_range_km) & (sin_el >= min_sin_el)
        mask[ns:, :ns] = access_ok
        mask[:ns, ns:] = access_ok.T

        # Storm attenuation per node (1.0 = clear sky, < 1.0 = storm fade)
        weather_atten = np.ones(n, dtype=np.float64)
        if self.cfg.num_storms > 0:
            surf_to_storm = np.linalg.norm(
                surf_pos[:, None, :] - storm_pos[None, :, :], axis=-1
            )
            # Smooth Gaussian-like attenuation inside storm radius
            within = surf_to_storm < self.cfg.storm_radius_km
            if np.any(within):
                fade = (
                    1.0
                    - (1.0 - (surf_to_storm / self.cfg.storm_radius_km) ** 2)
                    * self._storm_severity[None, :]
                )
                fade = np.where(within, fade, 1.0)
                weather_atten[ns:] = np.clip(np.min(fade, axis=1), 0.2, 1.0)

        return pos, vel, dist_km, mask, weather_atten

    def _compute_physics_at(self, step_offset: int, prev_adj: np.ndarray) -> dict:
        """Compute full physics and lookahead matrices at t + step_offset without mutating self."""
        pos, vel, dist_km, mask, weather_atten = self.compute_positions_and_mask(step_offset)
        n = self.n_nodes
        ns = self.n_sats

        # Propagation delay (ms)
        prop_ms = dist_km / SPEED_OF_LIGHT_KM_MS

        # Raw link capacity (Gbps) with distance falloff and weather fade
        raw_cap = np.zeros((n, n), dtype=np.float64)

        # ISL capacity
        isl_dist_factor = np.clip(
            1.15 - 0.55 * (dist_km[:ns, :ns] / max(self.cfg.max_isl_range_km, 1.0)),
            0.35,
            1.0,
        )
        raw_cap[:ns, :ns] = np.where(
            mask[:ns, :ns], self.cfg.base_isl_capacity_gbps * isl_dist_factor, 0.0
        )

        # Access link capacity (Sat <-> Ground/Mobile)
        access_dist_factor = np.clip(
            1.2 - 0.65 * (dist_km[ns:, :ns] / max(self.cfg.max_access_range_km, 1.0)),
            0.25,
            1.0,
        )
        access_cap = (
            self.cfg.base_access_capacity_gbps
            * access_dist_factor
            * weather_atten[ns:, None]
        )
        access_cap = np.where(mask[ns:, :ns], access_cap, 0.0)
        raw_cap[ns:, :ns] = access_cap
        raw_cap[:ns, ns:] = access_cap.T

        # Lookahead remaining visibility across 1..lookahead_steps
        rem_vis = np.zeros((n, n), dtype=np.float64)
        still_visible = mask.copy()
        for h in range(1, self.cfg.lookahead_steps + 1):
            _, _, _, future_mask, _ = self.compute_positions_and_mask(step_offset + h)
            still_visible = still_visible & future_mask
            rem_vis += still_visible.astype(np.float64)
        rem_vis_norm = rem_vis / max(self.cfg.lookahead_steps, 1)

        was_active = prev_adj.astype(np.float64)
        eff_cap = raw_cap * (1.0 - self.cfg.pat_penalty * (1.0 - was_active))

        return {
            "pos": pos,
            "vel": vel,
            "dist_km": dist_km,
            "mask": mask,
            "weather_atten": weather_atten,
            "propagation_ms": prop_ms,
            "raw_capacity_gbps": raw_cap,
            "eff_capacity_gbps": eff_cap,
            "remaining_visibility": rem_vis_norm,
            "was_active": was_active,
        }

    def _compute_step_physics(self) -> dict:
        """Compute and cache full physics and lookahead matrices for the current step self.t."""
        if self._cached_step == self.t and self._cached_physics is not None:
            return self._cached_physics

        physics = self._compute_physics_at(0, self.prev_adj)
        self._cached_step = self.t
        self._cached_physics = physics
        return physics

    def _build_obs_from_state(
        self, p: dict, queues_gb: np.ndarray, prev_adj: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Construct the observation dict from physics dict, queue state, and previous adjacency."""
        n = self.n_nodes
        prev_deg = np.sum(prev_adj > 0.5, axis=1).astype(np.float32)
        node_features = np.zeros((n, 10), dtype=np.float32)
        node_features[:, 0:3] = (p["pos"] / 7000.0).astype(np.float32)
        node_features[:, 3:6] = (p["vel"] / 8.0).astype(np.float32)
        node_features[:, 6] = (queues_gb / max(self.cfg.max_queue_gb, 1.0)).astype(
            np.float32
        )
        node_features[:, 7] = (self.max_ports / 4.0).astype(np.float32)
        node_features[:, 8] = (prev_deg / np.maximum(self.max_ports, 1)).astype(np.float32)
        node_features[:, 9] = p["weather_atten"].astype(np.float32)

        # Edge type indicators
        is_sat = (self.node_types == NODE_SAT)
        is_gnd = (self.node_types == NODE_GROUND)
        is_mob = (self.node_types == NODE_MOBILE)
        is_isl = (is_sat[:, None] & is_sat[None, :]).astype(np.float32)
        is_sat_gnd = ((is_sat[:, None] & is_gnd[None, :]) | (is_gnd[:, None] & is_sat[None, :])).astype(np.float32)
        is_sat_mob = ((is_sat[:, None] & is_mob[None, :]) | (is_mob[:, None] & is_sat[None, :])).astype(np.float32)

        mask_f = p["mask"].astype(np.float32)
        max_cap = max(self.cfg.base_isl_capacity_gbps, self.cfg.base_access_capacity_gbps, 1.0)
        max_dist = max(self.cfg.max_isl_range_km, self.cfg.max_access_range_km, 1.0)

        edge_features = np.zeros((n, n, 10), dtype=np.float32)
        edge_features[:, :, 0] = mask_f
        edge_features[:, :, 1] = np.where(p["mask"], p["dist_km"] / max_dist, 0.0).astype(np.float32)
        edge_features[:, :, 2] = np.where(p["mask"], p["propagation_ms"] / 20.0, 0.0).astype(np.float32)
        edge_features[:, :, 3] = (p["raw_capacity_gbps"] / max_cap).astype(np.float32)
        edge_features[:, :, 4] = (p["eff_capacity_gbps"] / max_cap).astype(np.float32)
        edge_features[:, :, 5] = p["remaining_visibility"].astype(np.float32)
        edge_features[:, :, 6] = p["was_active"].astype(np.float32)
        edge_features[:, :, 7] = is_isl
        edge_features[:, :, 8] = is_sat_gnd
        edge_features[:, :, 9] = is_sat_mob

        return {
            "node_types": self.node_types.copy(),
            "node_features": node_features,
            "edge_features": edge_features,
            "mask": p["mask"].astype(np.float32),
            "max_ports": self.max_ports.copy(),
            "prev_adj": prev_adj.copy(),
            "raw_capacity_gbps": p["raw_capacity_gbps"].copy(),
            "eff_capacity_gbps": p["eff_capacity_gbps"].copy(),
            "propagation_ms": p["propagation_ms"].copy(),
            "remaining_visibility": p["remaining_visibility"].copy(),
            "queues_gb": queues_gb.copy(),
            "pos": p["pos"].copy(),
        }

    def get_observation(self) -> Dict[str, np.ndarray]:
        """Build the graph observation dictionary for the current step."""
        p = self._compute_step_physics()
        return self._build_obs_from_state(p, self.queues_gb, self.prev_adj)

    def clone_state(self) -> dict:
        """Return a lightweight snapshot of the simulator's mutable step state."""
        return {
            "t": int(self.t),
            "queues_gb": self.queues_gb.copy(),
            "prev_adj": self.prev_adj.copy(),
        }

    def restore_state(self, state: dict) -> None:
        """Restore simulator step state from a snapshot created by clone_state()."""
        self.t = int(state["t"])
        self.queues_gb = state["queues_gb"].copy()
        self.prev_adj = state["prev_adj"].copy()
        self._cached_step = -1
        self._cached_physics = None

    def _simulate_expected_step(
        self, adj: np.ndarray, strict: bool = False
    ) -> Tuple[float, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """Simulate one slot with deterministic expected arrivals without mutating env state."""
        p = self._compute_step_physics()
        mask = p["mask"]
        if strict:
            violations, violation_detail = count_constraint_violations(adj, mask, self.max_ports)
            if violations > 0:
                raise ValueError(f"Invalid adjacency matrix: {violation_detail}")
        binary_adj = ((adj > 0.5) & (adj.T > 0.5) & mask).astype(np.float32)
        np.fill_diagonal(binary_adj, 0.0)

        eff_cap_gb = p["eff_capacity_gbps"] * self.cfg.slot_duration_sec
        delivered_vec, mean_lat_ms, _, _ = self._route_flows(
            binary_adj, eff_cap_gb, p["propagation_ms"], self.queues_gb
        )
        total_delivered_gb = float(np.sum(delivered_vec))

        preview_queues = self.queues_gb.copy()
        preview_queues[self.mobile_idx] = np.maximum(
            0.0, preview_queues[self.mobile_idx] - delivered_vec
        )

        # Expected arrival rate (mean uniform * expected burst multiplier)
        expected_arr_gbps = self.cfg.mean_arrival_gbps * (
            1.0 + self.cfg.burst_prob * (self.cfg.burst_multiplier - 1.0)
        )
        expected_arr_gb = expected_arr_gbps * self.cfg.slot_duration_sec
        new_queues = preview_queues[self.mobile_idx] + expected_arr_gb
        dropped_vec = np.maximum(0.0, new_queues - self.cfg.max_queue_gb)
        preview_queues[self.mobile_idx] = np.minimum(new_queues, self.cfg.max_queue_gb)
        total_dropped_gb = float(np.sum(dropped_vec))

        prev_binary = self.prev_adj > 0.5
        newly_activated = int(np.sum(np.triu((binary_adj > 0.5) & ~prev_binary, k=1)))

        delivered_gbps = total_delivered_gb / self.cfg.slot_duration_sec
        dropped_gbps = total_dropped_gb / self.cfg.slot_duration_sec
        reward = (
            self.cfg.w_throughput * delivered_gbps
            - self.cfg.w_latency * (mean_lat_ms * (delivered_gbps / 10.0))
            - self.cfg.w_drop * dropped_gbps
            - self.cfg.w_churn * float(newly_activated)
            + self.cfg.w_visibility * float(np.sum(np.triu(binary_adj * p["remaining_visibility"], k=1)))
        )

        next_p = self._compute_physics_at(1, binary_adj)
        next_obs = self._build_obs_from_state(next_p, preview_queues, binary_adj)
        return float(reward), preview_queues, binary_adj, next_obs

    def evaluate_candidate_action(
        self, adj: np.ndarray
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """Evaluate a candidate action without mutating environment state.

        Uses deterministic expected traffic arrivals to compute immediate reward
        and a preview of next_obs (t + 1) for 1-step Bellman Q-target estimation.
        """
        reward, _, _, next_obs = self._simulate_expected_step(adj, strict=False)
        return reward, next_obs

    def step_expected(
        self, adj: np.ndarray, strict: bool = False
    ) -> Tuple[Dict[str, np.ndarray], float, bool]:
        """Advance the environment deterministically using expected traffic arrivals."""
        reward, preview_queues, binary_adj, next_obs = self._simulate_expected_step(
            adj, strict=strict
        )
        self.queues_gb = preview_queues
        self.prev_adj = binary_adj
        self.t += 1
        self._cached_step = -1
        self._cached_physics = None
        done = self.t >= self.cfg.episode_steps
        return next_obs, float(reward), done

    def _route_flows(
        self,
        adj: np.ndarray,
        eff_cap_gb: np.ndarray,
        prop_ms: np.ndarray,
        queues: np.ndarray,
    ) -> Tuple[np.ndarray, float, float, float]:
        """Route traffic from mobile sources to ground sinks via min-latency shortest paths.

        Uses round-robin urgency-ordered micro-chunks over residual capacities so
        competing mobile sources share bottleneck links smoothly.
        """
        n = self.n_nodes
        active = adj > 0.5
        res_cap = np.where(active, eff_cap_gb, 0.0)

        # Build adjacency list of active links
        neighbors: List[List[int]] = [[] for _ in range(n)]
        rows, cols = np.where(active)
        for u, v in zip(rows.tolist(), cols.tolist()):
            neighbors[u].append(v)

        ground_set = set(self.ground_idx.tolist())
        rem_queue = queues[self.mobile_idx].copy()
        delivered = np.zeros(self.n_mobile, dtype=np.float64)
        total_flow_lat = 0.0
        total_geodesic_lat = 0.0

        # Compute geodesic lower-bound delay (mobile -> nearest ground station)
        p = self._compute_step_physics()
        mob_pos = p["pos"][self.mobile_idx]
        gnd_pos = p["pos"][self.ground_idx]
        # Straight-line / chord distance as conservative physical speed-of-light lower bound
        mob_gnd_dist = np.linalg.norm(mob_pos[:, None, :] - gnd_pos[None, :, :], axis=-1)
        min_geodesic_ms = np.maximum(np.min(mob_gnd_dist, axis=1) / SPEED_OF_LIGHT_KM_MS, 0.5)

        def shortest_path(src: int) -> Optional[Tuple[List[int], float, float]]:
            dist = [np.inf] * n
            parent = [-1] * n
            dist[src] = 0.0
            pq: List[Tuple[float, int]] = [(0.0, src)]
            target = -1
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist[u]:
                    continue
                if u in ground_set:
                    target = u
                    break
                for v in neighbors[u]:
                    if res_cap[u, v] <= 1e-7:
                        continue
                    nd = d + float(prop_ms[u, v])
                    if nd < dist[v]:
                        dist[v] = nd
                        parent[v] = u
                        heapq.heappush(pq, (nd, v))
            if target == -1:
                return None
            path = []
            cur = target
            bn = np.inf
            while cur != -1:
                path.append(cur)
                par = parent[cur]
                if par != -1:
                    bn = min(bn, float(res_cap[par, cur]))
                cur = par
            path.reverse()
            return path, float(dist[target]), float(bn)

        # Round-robin micro-chunk water-filling (chunk cap = 5.0 Gb per pass)
        chunk_limit = 5.0
        has_path = np.zeros(self.n_mobile, dtype=bool)
        # First check initial connectivity for all mobile nodes
        for k, m_node in enumerate(self.mobile_idx.tolist()):
            if shortest_path(m_node) is not None:
                has_path[k] = True

        active_sources = [k for k in range(self.n_mobile) if rem_queue[k] > 1e-7 and has_path[k]]
        while active_sources:
            # Highest remaining queue first within each round
            active_sources.sort(key=lambda k: -rem_queue[k])
            next_round: List[int] = []
            for k in active_sources:
                if rem_queue[k] <= 1e-7:
                    continue
                m_node = int(self.mobile_idx[k])
                sp = shortest_path(m_node)
                if sp is None:
                    continue
                path, path_ms, bn = sp
                sent = min(rem_queue[k], bn, chunk_limit)
                if sent <= 1e-7:
                    continue
                for a, b in zip(path[:-1], path[1:]):
                    res_cap[a, b] -= sent
                    res_cap[b, a] -= sent
                rem_queue[k] -= sent
                delivered[k] += sent
                total_flow_lat += sent * path_ms
                total_geodesic_lat += sent * float(min_geodesic_ms[k])
                if rem_queue[k] > 1e-7:
                    next_round.append(k)
            active_sources = next_round

        total_deliv = float(np.sum(delivered))
        mean_lat_ms = total_flow_lat / total_deliv if total_deliv > 1e-9 else 0.0
        stretch = total_flow_lat / total_geodesic_lat if total_geodesic_lat > 1e-9 else 1.0
        connected_frac = float(np.mean(has_path))
        return delivered, mean_lat_ms, stretch, connected_frac

    def step(
        self, adj: np.ndarray, strict: bool = False
    ) -> Tuple[Dict[str, np.ndarray], float, bool, dict]:
        """Execute one scheduling slot with adjacency matrix adj and advance the simulator."""
        p = self._compute_step_physics()
        mask = p["mask"]
        violations, violation_detail = count_constraint_violations(adj, mask, self.max_ports)
        if strict and violations > 0:
            raise ValueError(f"Invalid adjacency matrix: {violation_detail}")

        # Sanitize in non-strict mode (should be 0 violations for all valid decoders)
        binary_adj = ((adj > 0.5) & (adj.T > 0.5) & mask).astype(np.float32)
        np.fill_diagonal(binary_adj, 0.0)

        eff_cap_gb = p["eff_capacity_gbps"] * self.cfg.slot_duration_sec
        delivered_vec, mean_lat_ms, stretch, connected_frac = self._route_flows(
            binary_adj, eff_cap_gb, p["propagation_ms"], self.queues_gb
        )
        total_delivered_gb = float(np.sum(delivered_vec))

        # Subtract delivered traffic from mobile queues
        self.queues_gb[self.mobile_idx] -= delivered_vec
        self.queues_gb = np.maximum(0.0, self.queues_gb)

        # Sample stochastic traffic arrivals (base + occasional bursts)
        arrivals_gbps = self.rng.uniform(
            0.5 * self.cfg.mean_arrival_gbps,
            1.5 * self.cfg.mean_arrival_gbps,
            size=self.n_mobile,
        )
        bursts = self.rng.random(self.n_mobile) < self.cfg.burst_prob
        arrivals_gbps = np.where(bursts, arrivals_gbps * self.cfg.burst_multiplier, arrivals_gbps)
        arrivals_gb = arrivals_gbps * self.cfg.slot_duration_sec

        new_queues = self.queues_gb[self.mobile_idx] + arrivals_gb
        dropped_vec = np.maximum(0.0, new_queues - self.cfg.max_queue_gb)
        self.queues_gb[self.mobile_idx] = np.minimum(new_queues, self.cfg.max_queue_gb)
        total_dropped_gb = float(np.sum(dropped_vec))
        total_arrived_gb = float(np.sum(arrivals_gb))

        # Link churn and visibility stability
        active_edges = int(np.sum(np.triu(binary_adj > 0.5, k=1)))
        prev_binary = self.prev_adj > 0.5
        newly_activated = int(np.sum(np.triu((binary_adj > 0.5) & ~prev_binary, k=1)))
        churn_rate = float(newly_activated / max(active_edges, 1))
        mean_edge_vis = (
            float(np.sum(np.triu(binary_adj * p["remaining_visibility"], k=1)) / active_edges)
            if active_edges > 0
            else 0.0
        )

        # Reward scaled per-Gbps-equivalent for clean conditioning across slot durations
        delivered_gbps = total_delivered_gb / self.cfg.slot_duration_sec
        dropped_gbps = total_dropped_gb / self.cfg.slot_duration_sec
        mean_queue_gb = float(np.mean(self.queues_gb[self.mobile_idx]))

        reward = (
            self.cfg.w_throughput * delivered_gbps
            - self.cfg.w_latency * (mean_lat_ms * (delivered_gbps / 10.0))
            - self.cfg.w_drop * dropped_gbps
            - self.cfg.w_churn * float(newly_activated)
            + self.cfg.w_visibility * float(np.sum(np.triu(binary_adj * p["remaining_visibility"], k=1)))
        )

        self.prev_adj = binary_adj
        self.t += 1
        self._cached_physics = None
        done = self.t >= self.cfg.episode_steps

        info = {
            "delivered_gb": total_delivered_gb,
            "delivered_gbps": delivered_gbps,
            "arrived_gb": total_arrived_gb,
            "dropped_gb": total_dropped_gb,
            "mean_latency_ms": mean_lat_ms,
            "latency_stretch": stretch,
            "mean_queue_gb": mean_queue_gb,
            "connected_mobile_frac": connected_frac,
            "active_edges": active_edges,
            "newly_activated": newly_activated,
            "link_churn_rate": churn_rate,
            "mean_edge_vis": mean_edge_vis,
            "constraint_violations": violations,
            "mean_feasible_sat_deg": float(np.mean(np.sum(mask[: self.n_sats], axis=1))),
        }

        next_obs = self.get_observation()
        return next_obs, float(reward), done, info
