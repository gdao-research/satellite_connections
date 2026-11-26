"""End-to-end training and benchmarking script for the satellite connection scheduler."""

import argparse
import copy
import random

import numpy as np
import torch

from satconn.baselines import ExactMILPOracle, GreedyCapacityPolicy, LookaheadHeuristicPolicy
from satconn.config import ModelConfig, SimConfig, TrainConfig
from satconn.evaluate import (
    QCriticRerankPolicy,
    TransformerPolicyWrapper,
    benchmark_scalability,
    evaluate_policy,
    print_benchmark_table,
    save_benchmark_artifacts,
)
from satconn.model import GraphQCritic, SatelliteGraphTransformer
from satconn.train import (
    collect_oracle_dataset,
    collect_q_critic_dataset,
    finetune_ppo,
    finetune_q_awr,
    train_imitation,
    train_q_critic,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & benchmark Graph Transformer satellite scheduler.")
    parser.add_argument("--quick", action="store_true", help="Run a fast smoke-sized benchmark.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    sim_cfg = SimConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainConfig()

    if args.quick:
        sim_cfg.episode_steps = 20
        train_cfg.bc_episodes = 6
        train_cfg.bc_epochs = 12
        train_cfg.critic_warmup_episodes = 2
        train_cfg.critic_warmup_epochs = 8
        train_cfg.rl_episodes = 4
        train_cfg.q_episodes = 4
        train_cfg.q_epochs = 10
        train_cfg.awr_epochs = 6
        train_cfg.eval_episodes = 3

    random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg.seed)

    print(
        f"Device: {device} | Constellation: {sim_cfg.num_planes}x{sim_cfg.sats_per_plane}={sim_cfg.num_sats} sats, "
        f"{sim_cfg.num_ground} ground, {sim_cfg.num_mobile} mobile (N={sim_cfg.num_nodes})",
        flush=True,
    )

    print(f"\n[Stage 0] Collecting {train_cfg.bc_episodes} MILP oracle episodes (with MC returns)...", flush=True)
    dataset = collect_oracle_dataset(
        sim_cfg, num_episodes=train_cfg.bc_episodes, seed=train_cfg.seed, gamma=train_cfg.gamma
    )
    print(f"Collected {len(dataset)} state-action steps.", flush=True)

    print(f"\n[Stage 1] Training Graph Transformer Actor + V-Critic via MILP BC ({train_cfg.bc_epochs} epochs)...", flush=True)
    bc_model = SatelliteGraphTransformer(model_cfg).to(device)
    bc_hist = train_imitation(
        bc_model, dataset, train_cfg, device, checkpoint_path="checkpoints/bc_model.pt", sim_cfg=sim_cfg
    )
    print(
        f"BC final loss: {bc_hist['train_loss'][-1]:.4f} | best val F1: {max(bc_hist['val_f1']):.4f} "
        f"| V-critic val RMSE: {bc_hist['val_v_rmse'][-1]:.2f}",
        flush=True,
    )

    print(f"\n[Stage 2] On-policy V-Critic Warm-Up + PPO ({train_cfg.rl_episodes} episodes)...", flush=True)
    ppo_model = copy.deepcopy(bc_model).to(device)
    ppo_hist = finetune_ppo(
        ppo_model, sim_cfg, train_cfg, device, checkpoint_path="checkpoints/ppo_model.pt"
    )
    print(
        f"Critic warm-up RMSE: {ppo_hist['critic_rmse_before'][0]:.2f} -> {ppo_hist['critic_rmse_after'][0]:.2f} | "
        f"PPO val reward: {ppo_hist['val_reward'][0]:.2f} -> {max(ppo_hist['val_reward']):.2f}",
        flush=True,
    )

    print(f"\n[Stage 3] Collecting Contrastive Q(s, A) Dataset ({train_cfg.q_episodes} episodes) & Training GraphQCritic...", flush=True)
    q_dataset = collect_q_critic_dataset(
        sim_cfg, ppo_model, device, train_cfg, seed=train_cfg.seed + 700
    )
    q_model = GraphQCritic(model_cfg).to(device)
    q_hist = train_q_critic(
        q_model, q_dataset, train_cfg, device, checkpoint_path="checkpoints/q_critic.pt"
    )
    print(
        f"Collected {len(q_dataset)} states | Q-Critic val RMSE: {q_hist['val_rmse'][-1]:.2f} "
        f"| best val pairwise rank acc: {max(q_hist['val_rank_acc'])*100:.1f}%",
        flush=True,
    )

    print(f"\n[Stage 4] Fine-tuning Actor via Q-AWR ({train_cfg.awr_epochs} epochs)...", flush=True)
    awr_model = copy.deepcopy(bc_model).to(device)
    awr_hist = finetune_q_awr(
        awr_model, q_model, q_dataset, train_cfg, device, checkpoint_path="checkpoints/awr_model.pt", sim_cfg=sim_cfg
    )
    print(
        f"Q-AWR val reward: {awr_hist['val_reward'][0]:.2f} -> {max(awr_hist['val_reward']):.2f}",
        flush=True,
    )

    print(f"\n[Evaluation] Running 8 policies across {train_cfg.eval_episodes} held-out episodes...", flush=True)
    policies = [
        GreedyCapacityPolicy(),
        LookaheadHeuristicPolicy(sim_cfg),
        ExactMILPOracle(sim_cfg),
        TransformerPolicyWrapper(bc_model, device, "row_topk_mutual", "Transformer-BC (Row Top-K Mutual)"),
        TransformerPolicyWrapper(bc_model, device, "greedy_b_matching", "Transformer-BC (Greedy b-Matching)"),
        TransformerPolicyWrapper(ppo_model, device, "greedy_b_matching", "Transformer-BC+PPO (Pretrained V-Critic)"),
        QCriticRerankPolicy(bc_model, q_model, device, num_candidates=train_cfg.q_best_of_k, name="Transformer-BC + Q-Critic (Best-of-K)"),
        TransformerPolicyWrapper(awr_model, device, "greedy_b_matching", "Transformer-BC + Q-AWR (Greedy b-Matching)"),
    ]

    results = []
    for pol in policies:
        res = evaluate_policy(pol, sim_cfg, num_episodes=train_cfg.eval_episodes, base_seed=9000)
        results.append(res)

    print()
    print_benchmark_table(results)
    print(f"\nMean feasible degree per satellite: {results[0]['mean_feasible_sat_deg']:.2f} (port cap={sim_cfg.sat_ports})")

    scalability = benchmark_scalability(ppo_model, device, sim_cfg)
    print("\nScalability timing (ms/step):")
    for label, s in scalability.items():
        print(
            f"  {label:10s} (N={s['num_nodes']:3d}): Transformer={s['transformer_ms']:.2f} ms | MILP={s['milp_ms']:.2f} ms"
        )

    save_benchmark_artifacts(results, scalability, output_dir="results")
    print("\nSaved results/benchmark_metrics.json and results/benchmark_comparison.png", flush=True)


if __name__ == "__main__":
    main()
