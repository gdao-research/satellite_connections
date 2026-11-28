"""Prepared val/test datasets and concurrent multiprocess MILP streaming buffer."""

from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import asdict
import hashlib
import json
import multiprocessing as mp
import os
import time
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch

from satconn.baselines import ExactMILPOracle, GreedyCapacityPolicy, LookaheadHeuristicPolicy
from satconn.config import SimConfig
from satconn.decoders import decode_greedy_b_matching
from satconn.env import SatelliteNetworkEnv


def compress_sample(sample: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Compress sample arrays in RAM/disk (float16 edge_features, uint8 binary matrices)."""
    return {
        "node_types": sample["node_types"].astype(np.uint8),
        "node_features": sample["node_features"].astype(np.float32),
        "edge_features": sample["edge_features"].astype(np.float16),
        "mask": (sample["mask"] > 0.5).astype(np.uint8),
        "max_ports": sample["max_ports"].astype(np.uint8),
        "target_adj": (sample["target_adj"] > 0.5).astype(np.uint8),
        "mc_return": np.float32(sample.get("mc_return", 0.0)),
    }


def decompress_sample(sample: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Restore standard dtypes for model forward/loss evaluation."""
    return {
        "node_types": sample["node_types"].astype(np.int64),
        "node_features": sample["node_features"].astype(np.float32),
        "edge_features": sample["edge_features"].astype(np.float32),
        "mask": sample["mask"].astype(np.float32),
        "max_ports": sample["max_ports"].astype(np.int64),
        "target_adj": sample["target_adj"].astype(np.float32),
        "mc_return": np.float32(sample.get("mc_return", 0.0)),
    }


def _make_cold_obs(obs: Dict[str, np.ndarray], sim_cfg: SimConfig) -> Dict[str, np.ndarray]:
    cold = {k: v.copy() for k, v in obs.items()}
    cold["prev_adj"].fill(0.0)
    cold["eff_capacity_gbps"] = cold["raw_capacity_gbps"] * (1.0 - sim_cfg.pat_penalty)
    max_cap = max(sim_cfg.base_isl_capacity_gbps, sim_cfg.base_access_capacity_gbps, 1.0)
    cold["edge_features"][:, :, 4] = (cold["eff_capacity_gbps"] / max_cap).astype(np.float32)
    cold["edge_features"][:, :, 6] = 0.0
    cold["node_features"][:, 8] = 0.0
    return cold


def _worker_oracle_episode(
    args: Tuple[SimConfig, int, float, float, float]
) -> Tuple[List[Dict[str, np.ndarray]], float]:
    """Run one ExactMILPOracle episode in a worker process and return compressed samples."""
    sim_cfg, seed, gamma, time_limit, cold_time_limit = args
    env = SatelliteNetworkEnv(sim_cfg)
    oracle = ExactMILPOracle(sim_cfg, time_limit=time_limit)
    cold_oracle = ExactMILPOracle(sim_cfg, time_limit=cold_time_limit)

    obs = env.reset(seed=seed)
    ep_records: List[Tuple[Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]], float]] = []

    for step_idx in range(sim_cfg.episode_steps):
        target_adj = oracle.select_action(obs)
        main_sample = {
            "node_types": obs["node_types"],
            "node_features": obs["node_features"],
            "edge_features": obs["edge_features"],
            "mask": obs["mask"],
            "max_ports": obs["max_ports"],
            "target_adj": target_adj,
        }
        cold_sample = None
        if step_idx > 0 and step_idx % 4 == 0:
            cold_obs = _make_cold_obs(obs, sim_cfg)
            cold_target = cold_oracle.select_action(cold_obs)
            cold_sample = {
                "node_types": cold_obs["node_types"],
                "node_features": cold_obs["node_features"],
                "edge_features": cold_obs["edge_features"],
                "mask": cold_obs["mask"],
                "max_ports": cold_obs["max_ports"],
                "target_adj": cold_target,
            }

        obs, reward, done, _ = env.step(target_adj, strict=True)
        ep_records.append((main_sample, cold_sample, float(reward)))
        if done:
            break

    running_g = 0.0
    for main_s, cold_s, rew in reversed(ep_records):
        running_g = rew + gamma * running_g
        main_s["mc_return"] = np.float32(running_g)
        if cold_s is not None:
            cold_s["mc_return"] = np.float32(running_g)

    compressed: List[Dict[str, np.ndarray]] = []
    mean_r = float(np.mean([r for _, _, r in ep_records])) if ep_records else 0.0
    for main_s, cold_s, _ in ep_records:
        compressed.append(compress_sample(main_s))
        if cold_s is not None:
            compressed.append(compress_sample(cold_s))

    return compressed, mean_r


def _worker_eval_baseline_episode(
    args: Tuple[SimConfig, str, int, float]
) -> Dict[str, float]:
    """Evaluate a deterministic CPU baseline policy on one test seed."""
    sim_cfg, pol_name, seed, milp_time_limit = args
    env = SatelliteNetworkEnv(sim_cfg)
    if pol_name == "GreedyCapacity":
        pol = GreedyCapacityPolicy()
    elif pol_name == "LookaheadHeuristic":
        pol = LookaheadHeuristicPolicy(sim_cfg)
    elif pol_name == "ExactMILPOracle":
        pol = ExactMILPOracle(sim_cfg, time_limit=milp_time_limit)
    else:
        raise ValueError(f"Unknown baseline policy: {pol_name}")

    obs = env.reset(seed=seed)
    deliv_gb = arr_gb = drop_gb = w_lat = w_stretch = 0.0
    r_sum = q_sum = conn_sum = churn_sum = ms_sum = deg_sum = 0.0
    viol = steps = 0

    for _ in range(sim_cfg.episode_steps):
        t0 = time.perf_counter()
        adj = pol.select_action(obs)
        ms_sum += (time.perf_counter() - t0) * 1000.0
        obs, rew, done, info = env.step(adj, strict=False)
        steps += 1
        viol += int(info["constraint_violations"])
        r_sum += float(rew)
        q_sum += float(info["mean_queue_gb"])
        conn_sum += float(info["connected_mobile_frac"])
        churn_sum += float(info["link_churn_rate"])
        deg_sum += float(info["mean_feasible_sat_deg"])
        d = float(info["delivered_gb"])
        deliv_gb += d
        arr_gb += float(info["arrived_gb"])
        drop_gb += float(info["dropped_gb"])
        w_lat += d * float(info["mean_latency_ms"])
        w_stretch += d * float(info["latency_stretch"])
        if done:
            break

    return {
        "delivered_gb": deliv_gb,
        "arrived_gb": arr_gb,
        "dropped_gb": drop_gb,
        "weighted_lat_ms": w_lat,
        "weighted_stretch": w_stretch,
        "reward_sum": r_sum,
        "queue_sum": q_sum,
        "conn_sum": conn_sum,
        "churn_sum": churn_sum,
        "ms_sum": ms_sum,
        "deg_sum": deg_sum,
        "violations": float(viol),
        "steps": float(steps),
    }


def _aggregate_worker_eval(
    pol_name: str, ep_stats: List[Dict[str, float]], slot_duration_sec: float
) -> Dict[str, float]:
    deliv_gb = sum(s["delivered_gb"] for s in ep_stats)
    arr_gb = sum(s["arrived_gb"] for s in ep_stats)
    drop_gb = sum(s["dropped_gb"] for s in ep_stats)
    w_lat = sum(s["weighted_lat_ms"] for s in ep_stats)
    w_stretch = sum(s["weighted_stretch"] for s in ep_stats)
    steps = max(sum(s["steps"] for s in ep_stats), 1.0)
    total_time_s = max(steps * slot_duration_sec, 1e-9)
    denom_deliv = max(deliv_gb, 1e-9)
    denom_arr = max(arr_gb, 1e-9)

    return {
        "policy": pol_name,
        "delivered_gbps": deliv_gb / total_time_s,
        "demand_satisfaction_pct": 100.0 * deliv_gb / denom_arr,
        "mean_latency_ms": w_lat / denom_deliv if deliv_gb > 0 else 0.0,
        "latency_stretch": w_stretch / denom_deliv if deliv_gb > 0 else 1.0,
        "mean_queue_gb": sum(s["queue_sum"] for s in ep_stats) / steps,
        "drop_rate_pct": 100.0 * drop_gb / denom_arr,
        "connectivity_pct": 100.0 * sum(s["conn_sum"] for s in ep_stats) / steps,
        "link_churn_pct": 100.0 * sum(s["churn_sum"] for s in ep_stats) / steps,
        "step_reward": sum(s["reward_sum"] for s in ep_stats) / steps,
        "inference_ms": sum(s["ms_sum"] for s in ep_stats) / steps,
        "constraint_violations": int(sum(s["violations"] for s in ep_stats)),
        "mean_feasible_sat_deg": sum(s["deg_sum"] for s in ep_stats) / steps,
    }


def _worker_q_episode_candidates(
    args: Tuple
) -> List[Dict[str, np.ndarray]]:
    """Reconstruct an episode using recorded BC score trajectories and evaluate 7 contrastive actions/step."""
    sim_cfg, ep_seed, step_scores_and_thresh, _gamma = args[:4]
    milp_time_limit = float(args[4]) if len(args) > 4 else 0.25
    env = SatelliteNetworkEnv(sim_cfg)
    greedy_pol = GreedyCapacityPolicy()
    lookahead_pol = LookaheadHeuristicPolicy(sim_cfg)
    oracle_pol = ExactMILPOracle(sim_cfg, time_limit=milp_time_limit)
    rng = np.random.default_rng(ep_seed + 13)

    obs = env.reset(seed=ep_seed)
    records: List[Dict[str, np.ndarray]] = []

    for step_idx, (bc_scores, thresh) in enumerate(step_scores_and_thresh):
        mask_np = obs["mask"]
        ports_np = obs["max_ports"]
        raw_candidates: List[np.ndarray] = [
            decode_greedy_b_matching(bc_scores, mask_np, ports_np, threshold=thresh),
            decode_greedy_b_matching(
                bc_scores + rng.gumbel(0.0, 0.4, size=bc_scores.shape),
                mask_np,
                ports_np,
                threshold=thresh,
            ),
            decode_greedy_b_matching(
                bc_scores + rng.gumbel(0.0, 1.2, size=bc_scores.shape),
                mask_np,
                ports_np,
                threshold=thresh,
            ),
            lookahead_pol.select_action(obs),
            greedy_pol.select_action(obs),
            decode_greedy_b_matching(
                rng.standard_normal(bc_scores.shape),
                mask_np,
                ports_np,
                threshold=-0.5,
            ),
        ]
        if step_idx % 4 == 0:
            raw_candidates.append(oracle_pol.select_action(obs))

        candidates: List[np.ndarray] = []
        seen = set()
        for cand in raw_candidates:
            key = cand.astype(np.uint8).tobytes()
            if key not in seen:
                seen.add(key)
                candidates.append(cand.astype(np.float32))

        rewards_k: List[float] = []
        next_obs_list: List[Dict[str, np.ndarray]] = []
        for cand in candidates:
            r_k, next_obs_k = env.evaluate_candidate_action(cand)
            rewards_k.append(r_k)
            next_obs_list.append(next_obs_k)

        records.append(
            {
                "node_types": obs["node_types"].astype(np.uint8),
                "node_features": obs["node_features"].astype(np.float32),
                "edge_features": obs["edge_features"].astype(np.float16),
                "mask": (mask_np > 0.5).astype(np.uint8),
                "max_ports": ports_np.astype(np.uint8),
                "actions": np.stack(candidates).astype(np.uint8),
                "rewards_k": np.array(rewards_k, dtype=np.float32),
                "is_last": np.bool_(step_idx == len(step_scores_and_thresh) - 1),
                # Store compact next_obs fields needed by V-critic on GPU
                "next_nt": np.stack([o["node_types"].astype(np.uint8) for o in next_obs_list]),
                "next_nf": np.stack([o["node_features"].astype(np.float32) for o in next_obs_list]),
                "next_ef": np.stack([o["edge_features"].astype(np.float16) for o in next_obs_list]),
                "next_mk": np.stack([(o["mask"] > 0.5).astype(np.uint8) for o in next_obs_list]),
            }
        )

        obs, _, done, _ = env.step(candidates[0], strict=True)
        if done:
            break

    return records


def _config_fingerprint(sim_cfg: SimConfig, val_episodes: int, test_episodes: int) -> str:
    payload = json.dumps(
        {"sim": asdict(sim_cfg), "val_episodes": val_episodes, "test_episodes": test_episodes},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def prepare_val_and_test_datasets(
    sim_cfg: SimConfig,
    val_episodes: int,
    test_episodes: int,
    data_dir: str,
    gamma: float = 0.95,
    num_workers: int = 16,
    rebuild: bool = False,
    val_time_limit: float = 0.35,
    milp_time_limit: float = 0.4,
) -> Dict[str, object]:
    """Prepare and cache fixed validation oracle dataset + test baseline results in parallel."""
    os.makedirs(data_dir, exist_ok=True)
    fp = _config_fingerprint(sim_cfg, val_episodes, test_episodes)
    meta_path = os.path.join(data_dir, "meta.json")
    val_path = os.path.join(data_dir, "val_oracle.pt")
    test_path = os.path.join(data_dir, "test_baselines.json")

    if (
        not rebuild
        and os.path.exists(meta_path)
        and os.path.exists(val_path)
        and os.path.exists(test_path)
    ):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("fingerprint") == fp:
            val_data = torch.load(val_path, weights_only=False)
            with open(test_path, "r", encoding="utf-8") as f:
                test_baselines = json.load(f)
            return {
                "val_data": val_data,
                "val_seeds": meta["val_seeds"],
                "test_seeds": meta["test_seeds"],
                "test_baselines": test_baselines,
                "from_cache": True,
            }

    val_seeds = [5000 + i for i in range(val_episodes)]
    test_seeds = [9000 + i for i in range(test_episodes)]

    val_data: List[Dict[str, np.ndarray]] = []
    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=num_workers, mp_context=mp_ctx) as pool:
        val_tasks = [(sim_cfg, s, gamma, val_time_limit, max(0.2, val_time_limit * 0.6)) for s in val_seeds]
        for ep_samples, _ in pool.map(_worker_oracle_episode, val_tasks):
            val_data.extend(ep_samples)

        test_baselines: List[Dict[str, float]] = []
        for pol_name in ("GreedyCapacity", "LookaheadHeuristic", "ExactMILPOracle"):
            tasks = [(sim_cfg, pol_name, s, milp_time_limit) for s in test_seeds]
            ep_stats = list(pool.map(_worker_eval_baseline_episode, tasks))
            test_baselines.append(
                _aggregate_worker_eval(pol_name, ep_stats, sim_cfg.slot_duration_sec)
            )

    torch.save(val_data, val_path)
    with open(test_path, "w", encoding="utf-8") as f:
        json.dump(test_baselines, f, indent=2)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "fingerprint": fp,
                "val_seeds": val_seeds,
                "test_seeds": test_seeds,
                "val_samples": len(val_data),
            },
            f,
            indent=2,
        )

    return {
        "val_data": val_data,
        "val_seeds": val_seeds,
        "test_seeds": test_seeds,
        "test_baselines": test_baselines,
        "from_cache": False,
    }


class StreamingOracleBuffer:
    """Rolling replay buffer fed asynchronously by a ProcessPoolExecutor of MILP oracle workers."""

    def __init__(
        self,
        sim_cfg: SimConfig,
        capacity: int = 16000,
        num_workers: int = 16,
        gamma: float = 0.95,
        seed: int = 42,
        time_limit: float = 0.3,
        cold_time_limit: float = 0.2,
    ):
        self.sim_cfg = sim_cfg
        self.capacity = capacity
        self.num_workers = max(1, num_workers)
        self.gamma = gamma
        self.seed_counter = seed + 20000
        self.time_limit = time_limit
        self.cold_time_limit = cold_time_limit

        self.buffer: Deque[Dict[str, np.ndarray]] = deque(maxlen=capacity)
        self._pool: Optional[ProcessPoolExecutor] = None
        self._inflight: set[Future] = set()
        self.episodes_collected = 0
        self.samples_collected = 0

    def __enter__(self) -> "StreamingOracleBuffer":
        self._pool = ProcessPoolExecutor(
            max_workers=self.num_workers, mp_context=mp.get_context("spawn")
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.shutdown()

    def shutdown(self) -> None:
        for f in list(self._inflight):
            f.cancel()
        self._inflight.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        self.buffer.clear()

    def _submit_one(self) -> None:
        assert self._pool is not None
        seed = self.seed_counter
        self.seed_counter += 1
        fut = self._pool.submit(
            _worker_oracle_episode,
            (self.sim_cfg, seed, self.gamma, self.time_limit, self.cold_time_limit),
        )
        self._inflight.add(fut)

    def prefill(self, num_episodes: int) -> None:
        """Synchronously populate initial episodes in parallel before training starts."""
        assert self._pool is not None
        futs = []
        for _ in range(num_episodes):
            seed = self.seed_counter
            self.seed_counter += 1
            futs.append(
                self._pool.submit(
                    _worker_oracle_episode,
                    (self.sim_cfg, seed, self.gamma, self.time_limit, self.cold_time_limit),
                )
            )
        for fut in futs:
            ep_samples, _ = fut.result()
            self.buffer.extend(ep_samples)
            self.episodes_collected += 1
            self.samples_collected += len(ep_samples)
        # Kick off background stream workers
        self.poll_and_refill(target_inflight=self.num_workers)

    def poll_and_refill(self, target_inflight: Optional[int] = None) -> int:
        """Harvest completed MILP episodes non-blockingly and submit replacements."""
        if self._pool is None:
            return 0
        if target_inflight is None:
            target_inflight = self.num_workers

        done_futs = [f for f in self._inflight if f.done()]
        added = 0
        for f in done_futs:
            self._inflight.remove(f)
            try:
                ep_samples, _ = f.result()
                self.buffer.extend(ep_samples)
                self.episodes_collected += 1
                self.samples_collected += len(ep_samples)
                added += len(ep_samples)
            except Exception:
                pass

        while len(self._inflight) < target_inflight:
            self._submit_one()
        return added

    def wait_for_at_least(self, min_samples: int) -> None:
        """Block only until buffer has at least min_samples."""
        while len(self.buffer) < min_samples and self._inflight:
            done, _ = wait(self._inflight, return_when=FIRST_COMPLETED)
            for f in done:
                self._inflight.remove(f)
                ep_samples, _ = f.result()
                self.buffer.extend(ep_samples)
                self.episodes_collected += 1
                self.samples_collected += len(ep_samples)
            while len(self._inflight) < self.num_workers:
                self._submit_one()

    def sample_batch(
        self, batch_size: int, rng: np.random.Generator
    ) -> List[Dict[str, np.ndarray]]:
        """Sample and decompress a random mini-batch from the rolling buffer."""
        n = len(self.buffer)
        idx = rng.integers(0, n, size=batch_size)
        return [decompress_sample(self.buffer[int(i)]) for i in idx]
