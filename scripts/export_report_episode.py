"""Export held-out test episode (seed=9000) kinematics and 3-policy rollouts for report.html."""

import json
import os

import numpy as np
import torch

from satconn.baselines import ExactMILPOracle, GreedyCapacityPolicy
from satconn.config import scaled_model_config, scaled_sim_config
from satconn.env import SatelliteNetworkEnv
from satconn.evaluate import TransformerPolicyWrapper
from satconn.model import SatelliteGraphTransformer


GW_LABELS = ["SFO", "LON", "TYO", "SYD", "DXB", "SAO", "NYC", "FRA", "SIN", "JNB", "BOM", "SCL"]


def _flat_round(arr: np.ndarray, decimals: int) -> list:
    return [round(float(x), decimals) for x in arr.reshape(-1)]


def main() -> None:
    sim_cfg = scaled_sim_config()
    model_cfg = scaled_model_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SatelliteGraphTransformer(model_cfg).to(device)
    ckpt_path = os.path.join("checkpoints_scaled", "ppo_pretrained_v.pt")
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    policies = [
        ("greedy", GreedyCapacityPolicy()),
        ("ppo", TransformerPolicyWrapper(model, device, "greedy_b_matching", "Transformer-BC+PPO (Pretrained V-Critic)")),
        ("milp", ExactMILPOracle(sim_cfg, time_limit=0.4)),
    ]

    seed = 9000
    re_km = float(sim_cfg.earth_radius_km)
    n_sats = sim_cfg.num_sats
    n_gnd = sim_cfg.num_ground
    gnd_end = n_sats + n_gnd

    gw_pos = None
    frames = []
    rollouts = {key: [] for key, _ in policies}

    for p_idx, (key, pol) in enumerate(policies):
        env = SatelliteNetworkEnv(sim_cfg)
        obs = env.reset(seed=seed)

        for t in range(sim_cfg.episode_steps):
            if p_idx == 0:
                pos, _, storm_pos = env._compute_kinematics(t)
                pos_norm = pos / re_km
                if gw_pos is None:
                    gw_pos = [[round(float(c), 4) for c in row] for row in pos_norm[n_sats:gnd_end]]
                storms_list = []
                for s_idx in range(sim_cfg.num_storms):
                    sx, sy, sz = storm_pos[s_idx] / re_km
                    sev = env._storm_severity[s_idx]
                    storms_list.append([round(float(sx), 3), round(float(sy), 3), round(float(sz), 3), round(float(sev), 3)])
                frames.append(
                    {
                        "sat": _flat_round(pos_norm[:n_sats], 3),
                        "mob": _flat_round(pos_norm[gnd_end:], 3),
                        "storms": storms_list,
                    }
                )

            adj = pol.select_action(obs)
            obs, _, done, info = env.step(adj, strict=True)

            iu, ju = np.triu_indices(sim_cfg.num_nodes, k=1)
            active = adj[iu, ju] > 0.5
            edges_u = iu[active]
            edges_v = ju[active]

            flat_edges = []
            isl_cnt = 0
            gnd_cnt = 0
            mob_cnt = 0
            for u, v in zip(edges_u.tolist(), edges_v.tolist()):
                flat_edges.append(int(u))
                flat_edges.append(int(v))
                if u < n_sats and v < n_sats:
                    isl_cnt += 1
                elif (n_sats <= u < gnd_end) or (n_sats <= v < gnd_end):
                    gnd_cnt += 1
                else:
                    mob_cnt += 1

            rollouts[key].append(
                {
                    "e": flat_edges,
                    "isl": isl_cnt,
                    "gnd": gnd_cnt,
                    "mob": mob_cnt,
                    "gbps": round(float(info["delivered_gbps"]), 1),
                    "conn": int(round(float(info["connected_mobile_frac"]) * sim_cfg.num_mobile)),
                    "lat": round(float(info["mean_latency_ms"]), 1),
                    "churn": round(100.0 * float(info["link_churn_rate"]), 1),
                    "viol": int(info["constraint_violations"]),
                    "q_avg": round(float(info["mean_queue_gb"]), 1),
                }
            )
            if done:
                break

    payload = {
        "seed": seed,
        "n_sats": n_sats,
        "n_gnd": n_gnd,
        "n_mob": sim_cfg.num_mobile,
        "num_planes": sim_cfg.num_planes,
        "sats_per_plane": sim_cfg.sats_per_plane,
        "storm_r_norm": round(sim_cfg.storm_radius_km / re_km, 4),
        "gw_labels": GW_LABELS[:n_gnd],
        "gw_pos": gw_pos,
        "frames": frames,
        "policies": rollouts,
    }

    os.makedirs("results_scaled", exist_ok=True)
    out_path = os.path.join("results_scaled", "report_episode_seed9000.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Saved {out_path} ({size_kb:.1f} KB, {len(frames)} frames)")
    for key, steps in rollouts.items():
        mean_gbps = sum(s["gbps"] for s in steps) / len(steps)
        mean_conn = sum(s["conn"] for s in steps) / len(steps)
        total_viol = sum(s["viol"] for s in steps)
        print(f"  {key:6s}: mean_gbps={mean_gbps:5.2f}, mean_conn={mean_conn:4.1f}/20, viol={total_viol}")


if __name__ == "__main__":
    main()
