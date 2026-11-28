"""Evaluation harness, scalability timing, and matplotlib comparison plots."""

import json
import os
import time
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from satconn.baselines import ExactMILPOracle, GreedyCapacityPolicy, LookaheadHeuristicPolicy
from satconn.config import SimConfig
from satconn.decoders import decode_greedy_b_matching, decode_row_topk
from satconn.env import SatelliteNetworkEnv
from satconn.model import GraphQCritic, SatelliteGraphTransformer
from satconn.train import obs_to_tensors


class TransformerPolicyWrapper:
    """Wraps SatelliteGraphTransformer with either mutual row top-k or greedy b-matching decoding."""

    def __init__(
        self,
        model: SatelliteGraphTransformer,
        device: torch.device,
        decoder_mode: str,
        name: str,
    ):
        self.model = model
        self.device = device
        self.decoder_mode = decoder_mode
        self.name = name

    def select_action(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            nt, nf, ef, mask_t, _ = obs_to_tensors(obs, self.device)
            _, masked_scores, _ = self.model(nt, nf, ef, mask_t)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            scores_np = masked_scores[0].cpu().numpy()
            threshold = float(self.model.stop_logit.item())

        if self.decoder_mode == "row_topk_mutual":
            return decode_row_topk(
                scores_np, obs["mask"], obs["max_ports"], threshold=threshold, require_mutual=True
            )
        if self.decoder_mode == "greedy_b_matching":
            return decode_greedy_b_matching(
                scores_np, obs["mask"], obs["max_ports"], threshold=threshold
            )
        raise ValueError(f"Unknown decoder_mode: {self.decoder_mode}")


class QCriticRerankPolicy:
    """Samples K candidate b-matchings from the actor and picks argmax Q(s, A) via batched GPU scoring."""

    def __init__(
        self,
        bc_model: SatelliteGraphTransformer,
        q_model: GraphQCritic,
        device: torch.device,
        num_candidates: int = 12,
        name: str = "Transformer-BC + Q-Critic (Best-of-K)",
        seed: int = 123,
    ):
        self.bc_model = bc_model
        self.q_model = q_model
        self.device = device
        self.num_candidates = num_candidates
        self.name = name
        self.rng = np.random.default_rng(seed)

    def select_action(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        self.bc_model.eval()
        self.q_model.eval()
        with torch.no_grad():
            nt, nf, ef, mask_t, max_ports_t = obs_to_tensors(obs, self.device)
            _, masked_scores, _ = self.bc_model(nt, nf, ef, mask_t)
            scores_np = masked_scores[0].cpu().numpy()
            threshold = float(self.bc_model.stop_logit.item())

            mask_np = obs["mask"]
            ports_np = obs["max_ports"]
            sigmas = (0.25, 0.5, 0.85)
            candidates: List[np.ndarray] = [
                decode_greedy_b_matching(scores_np, mask_np, ports_np, threshold=threshold)
            ]
            for k in range(1, self.num_candidates):
                sigma = sigmas[(k - 1) % len(sigmas)]
                noisy = scores_np + self.rng.normal(0.0, sigma, size=scores_np.shape)
                candidates.append(
                    decode_greedy_b_matching(noisy, mask_np, ports_np, threshold=threshold)
                )

            k_cnt = len(candidates)
            act_t = torch.from_numpy(np.stack(candidates)).float().to(self.device)
            ports_f = max_ports_t.float().unsqueeze(0)
            q_chunks = []
            chunk_sz = 2
            for start in range(0, k_cnt, chunk_sz):
                end = min(start + chunk_sz, k_cnt)
                c_len = end - start
                q_chunks.append(
                    self.q_model(
                        nt.expand(c_len, -1),
                        nf.expand(c_len, -1, -1),
                        ef.expand(c_len, -1, -1, -1),
                        act_t[start:end],
                        ports_f.expand(c_len, -1),
                    )
                )
            q_vals = torch.cat(q_chunks, dim=0)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            best_idx = int(torch.argmax(q_vals).item())
            return candidates[best_idx]


def evaluate_policy(
    policy,
    sim_cfg: SimConfig,
    num_episodes: int,
    base_seed: int = 9000,
    seeds: Optional[List[int]] = None,
) -> Dict[str, float]:
    """Evaluate a policy over held-out episode seeds and aggregate metrics."""
    env = SatelliteNetworkEnv(sim_cfg)
    totals = {
        "delivered_gb": 0.0,
        "arrived_gb": 0.0,
        "dropped_gb": 0.0,
        "weighted_lat_ms": 0.0,
        "weighted_stretch": 0.0,
    }
    step_rewards: List[float] = []
    mean_queues: List[float] = []
    conn_fracs: List[float] = []
    churn_rates: List[float] = []
    inf_times_ms: List[float] = []
    sat_degs: List[float] = []
    total_violations = 0
    total_steps = 0

    eval_seeds = seeds if seeds is not None else [base_seed + ep for ep in range(num_episodes)]
    for ep_seed in eval_seeds:
        obs = env.reset(seed=ep_seed)
        for _ in range(sim_cfg.episode_steps):
            t0 = time.perf_counter()
            adj = policy.select_action(obs)
            inf_times_ms.append((time.perf_counter() - t0) * 1000.0)

            obs, reward, done, info = env.step(adj, strict=False)
            total_steps += 1
            total_violations += int(info["constraint_violations"])
            step_rewards.append(reward)
            mean_queues.append(info["mean_queue_gb"])
            conn_fracs.append(info["connected_mobile_frac"])
            churn_rates.append(info["link_churn_rate"])
            sat_degs.append(info["mean_feasible_sat_deg"])

            deliv = info["delivered_gb"]
            totals["delivered_gb"] += deliv
            totals["arrived_gb"] += info["arrived_gb"]
            totals["dropped_gb"] += info["dropped_gb"]
            totals["weighted_lat_ms"] += deliv * info["mean_latency_ms"]
            totals["weighted_stretch"] += deliv * info["latency_stretch"]

            if done:
                break

    total_time_s = max(total_steps * sim_cfg.slot_duration_sec, 1e-9)
    total_deliv = max(totals["delivered_gb"], 1e-9)
    total_arrived = max(totals["arrived_gb"], 1e-9)

    return {
        "policy": policy.name,
        "delivered_gbps": totals["delivered_gb"] / total_time_s,
        "demand_satisfaction_pct": 100.0 * totals["delivered_gb"] / total_arrived,
        "mean_latency_ms": totals["weighted_lat_ms"] / total_deliv if totals["delivered_gb"] > 0 else 0.0,
        "latency_stretch": totals["weighted_stretch"] / total_deliv if totals["delivered_gb"] > 0 else 1.0,
        "mean_queue_gb": float(np.mean(mean_queues)),
        "drop_rate_pct": 100.0 * totals["dropped_gb"] / total_arrived,
        "connectivity_pct": 100.0 * float(np.mean(conn_fracs)),
        "link_churn_pct": 100.0 * float(np.mean(churn_rates)),
        "step_reward": float(np.mean(step_rewards)),
        "inference_ms": float(np.mean(inf_times_ms)),
        "constraint_violations": int(total_violations),
        "mean_feasible_sat_deg": float(np.mean(sat_degs)),
    }


def benchmark_scalability(
    model: SatelliteGraphTransformer,
    device: torch.device,
    base_cfg: SimConfig,
    scale_planes_mult: int = 2,
) -> Dict[str, dict]:
    """Measure step inference time for Transformer vs MILP Oracle at baseline and larger scale."""
    if base_cfg.num_nodes >= 100 and scale_planes_mult == 2:
        # Use 1.5x scale (N=192) when base is already large (N=128) to fit 8GB VRAM comfortably
        larger_planes = max(base_cfg.num_planes + 1, int(round(base_cfg.num_planes * 1.5)))
        larger_gnd = max(base_cfg.num_ground + 1, int(round(base_cfg.num_ground * 1.5)))
        larger_mob = max(base_cfg.num_mobile + 1, int(round(base_cfg.num_mobile * 1.5)))
        scale_label = "1.5x_scale"
    else:
        larger_planes = base_cfg.num_planes * scale_planes_mult
        larger_gnd = base_cfg.num_ground * scale_planes_mult
        larger_mob = base_cfg.num_mobile * scale_planes_mult
        scale_label = f"{scale_planes_mult}x_scale"

    scales = [
        ("baseline", base_cfg),
        (
            scale_label,
            SimConfig(
                num_planes=larger_planes,
                sats_per_plane=base_cfg.sats_per_plane,
                altitude_km=base_cfg.altitude_km,
                max_isl_range_km=base_cfg.max_isl_range_km,
                max_access_range_km=base_cfg.max_access_range_km,
                min_elevation_deg=base_cfg.min_elevation_deg,
                num_ground=larger_gnd,
                num_mobile=larger_mob,
                sat_ports=base_cfg.sat_ports,
                ground_ports=base_cfg.ground_ports,
                mobile_ports=base_cfg.mobile_ports,
                base_isl_capacity_gbps=base_cfg.base_isl_capacity_gbps,
                base_access_capacity_gbps=base_cfg.base_access_capacity_gbps,
                mean_arrival_gbps=base_cfg.mean_arrival_gbps,
            ),
        ),
    ]
    out: Dict[str, dict] = {}
    for label, cfg in scales:
        env = SatelliteNetworkEnv(cfg)
        obs = env.reset(seed=777)
        oracle = ExactMILPOracle(cfg, time_limit=1.0)
        tf_pol = TransformerPolicyWrapper(model, device, "greedy_b_matching", "Transformer")

        # Warm up CUDA
        _ = tf_pol.select_action(obs)
        tf_times, milp_times = [], []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = tf_pol.select_action(obs)
            tf_times.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            adj = oracle.select_action(obs)
            milp_times.append((time.perf_counter() - t0) * 1000.0)

            obs, _, _, _ = env.step(adj)

        out[label] = {
            "num_nodes": cfg.num_nodes,
            "transformer_ms": float(np.mean(tf_times)),
            "milp_ms": float(np.mean(milp_times)),
        }
    return out


def print_benchmark_table(results: List[Dict[str, float]]) -> None:
    """Print a formatted comparison table to stdout."""
    header = (
        f"{'Policy':<48} | {'Gbps':>6} | {'Sat%':>5} | {'Lat(ms)':>7} | {'Stretch':>7} | "
        f"{'Drop%':>6} | {'Conn%':>6} | {'Churn%':>6} | {'Reward':>7} | {'ms/step':>7} | {'Viol':>4}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['policy']:<48} | {r['delivered_gbps']:6.2f} | {r['demand_satisfaction_pct']:5.1f} | "
            f"{r['mean_latency_ms']:7.2f} | {r['latency_stretch']:7.2f} | "
            f"{r['drop_rate_pct']:6.1f} | {r['connectivity_pct']:6.1f} | {r['link_churn_pct']:6.1f} | "
            f"{r['step_reward']:7.2f} | {r['inference_ms']:7.2f} | {r['constraint_violations']:4d}"
        )


def save_benchmark_artifacts(
    results: List[Dict[str, float]],
    scalability: Dict[str, dict],
    output_dir: str = "results",
) -> None:
    """Save benchmark metrics JSON and 4-panel comparison bar chart."""
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "benchmark_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"results": results, "scalability": scalability}, f, indent=2)

    names = [r["policy"] for r in results]
    short_names = [
        n.replace("Transformer-BC+PPO (Pretrained V-Critic)", "TF-PPO\n(Pre-V)")
        .replace("Transformer-BC+PPO (Cold V-Critic)", "TF-PPO\n(Cold-V)")
        .replace("Transformer-BC + Q-Critic (Best-of-K)", "TF-BC+Q\n(Best-K)")
        .replace("Transformer-BC + Q-AWR (Greedy b-Matching)", "TF-BC+\nQ-AWR")
        .replace("Transformer-BC+PPO (Greedy b-Matching)", "TF-PPO\n(b-Match)")
        .replace("Transformer-BC (Greedy b-Matching)", "TF-BC\n(b-Match)")
        .replace("Transformer-BC (Row Top-K Mutual)", "TF-BC\n(Row Top-K)")
        .replace("LookaheadHeuristic", "Lookahead\nHeur")
        .replace("GreedyCapacity", "Greedy\nCap")
        .replace("ExactMILPOracle", "MILP\nOracle")
        for n in names
    ]
    colors = [
        "#7f8c8d",
        "#3498db",
        "#2ecc71",
        "#e67e22",
        "#9b59b6",
        "#f39c12",
        "#e74c3c",
        "#16a085",
        "#d35400",
    ][: len(results)]

    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    panels = [
        ("delivered_gbps", "Delivered Throughput (Gbps)", "Higher is better"),
        ("mean_latency_ms", "Mean Propagation Latency (ms)", "Lower is better"),
        ("link_churn_pct", "Link Churn Rate (%)", "Lower is better"),
        ("inference_ms", "Decision Time (ms / step)", "Lower is better"),
    ]
    for ax, (key, title, subtitle) in zip(axes.flat, panels):
        vals = [r[key] for r in results]
        bars = ax.bar(short_names, vals, color=colors, edgecolor="#222222", linewidth=0.7)
        ax.set_title(f"{title}\n({subtitle})", fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.tick_params(axis="x", labelsize=8)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle("Temporospatial Satellite-Ground-Mobile Connection Benchmark", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(output_dir, "benchmark_comparison.png"), dpi=160)
    plt.close(fig)
