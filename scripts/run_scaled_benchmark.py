"""Scaled dual-GPU streaming benchmark with prepared val/test datasets."""

import argparse
import copy
import json
import os
import random
import shutil
import time

import numpy as np
import torch

from satconn.config import (
    ModelConfig,
    SimConfig,
    TrainConfig,
    scaled_model_config,
    scaled_sim_config,
    scaled_train_config,
)
from satconn.data import StreamingOracleBuffer, prepare_val_and_test_datasets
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
    collect_q_critic_dataset_parallel,
    finetune_ppo,
    finetune_q_awr_steps,
    train_imitation_streaming,
    train_q_critic_steps,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scaled Graph Transformer satellite scheduler benchmark.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test of full scaled pipeline.")
    parser.add_argument("--resume", action="store_true", help="Skip stages whose checkpoints already exist.")
    parser.add_argument("--rebuild-data", action="store_true", help="Force regeneration of val/test cache.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--data-dir", default="data/scaled")
    parser.add_argument("--ckpt-dir", default="checkpoints_scaled")
    parser.add_argument("--out-dir", default="results_scaled")
    return parser.parse_args()


def _write_progress(out_dir: str, stage: str, info: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "progress.json")
    data = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    data[stage] = {**info, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    sim_cfg: SimConfig = scaled_sim_config()
    model_cfg: ModelConfig = scaled_model_config()
    train_cfg: TrainConfig = scaled_train_config()

    if args.quick:
        sim_cfg.episode_steps = 15
        train_cfg.num_workers = 4
        train_cfg.val_episodes = 2
        train_cfg.eval_episodes = 2
        train_cfg.bc_initial_episodes = 4
        train_cfg.bc_stream_steps = 20
        train_cfg.bc_batch_size = 8
        train_cfg.v_pretrain_steps = 10
        train_cfg.critic_warmup_episodes = 2
        train_cfg.critic_warmup_epochs = 4
        train_cfg.rl_episodes = 4
        train_cfg.q_episodes = 2
        train_cfg.q_train_steps = 20
        train_cfg.awr_train_steps = 20

    random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg.seed)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    actor_tmp = SatelliteGraphTransformer(model_cfg)
    q_tmp = GraphQCritic(model_cfg)
    actor_params = sum(p.numel() for p in actor_tmp.parameters())
    q_params = sum(p.numel() for p in q_tmp.parameters())
    del actor_tmp, q_tmp

    print(
        f"Device: {device} (GPUs={n_gpus}, workers={train_cfg.num_workers}) | "
        f"Constellation: {sim_cfg.num_planes}x{sim_cfg.sats_per_plane}={sim_cfg.num_sats} sats, "
        f"{sim_cfg.num_ground} ground, {sim_cfg.num_mobile} mobile (N={sim_cfg.num_nodes})",
        flush=True,
    )
    print(
        f"Models: Actor={actor_params/1e6:.2f}M params (d={model_cfg.d_model}, L={model_cfg.n_layers}) | "
        f"QCritic={q_params/1e6:.2f}M params",
        flush=True,
    )

    # Stage 0: Prepare & cache val + test datasets
    t0 = time.perf_counter()
    print(
        f"\n[Stage 0] Preparing val ({train_cfg.val_episodes} eps) & test ({train_cfg.eval_episodes} eps) datasets...",
        flush=True,
    )
    prep = prepare_val_and_test_datasets(
        sim_cfg,
        val_episodes=train_cfg.val_episodes,
        test_episodes=train_cfg.eval_episodes,
        data_dir=args.data_dir,
        gamma=train_cfg.gamma,
        num_workers=train_cfg.num_workers,
        rebuild=args.rebuild_data,
    )
    val_data = prep["val_data"]
    val_seeds = prep["val_seeds"]
    test_seeds = prep["test_seeds"]
    test_baselines = prep["test_baselines"]
    print(
        f"Stage 0 done in {time.perf_counter() - t0:.1f}s (from_cache={prep['from_cache']}, val_samples={len(val_data)}).",
        flush=True,
    )
    _write_progress(args.out_dir, "stage0", {"val_samples": len(val_data), "from_cache": prep["from_cache"]})

    # Stage 1: Streaming MILP BC + Frozen-Backbone V-Critic Pretraining
    ckpt_no_crit = os.path.join(args.ckpt_dir, "bc_no_critic.pt")
    ckpt_with_v = os.path.join(args.ckpt_dir, "bc_with_v.pt")
    bc_no_crit_model = SatelliteGraphTransformer(model_cfg).to(device)
    bc_with_v_model = SatelliteGraphTransformer(model_cfg).to(device)

    if args.resume and os.path.exists(ckpt_no_crit) and os.path.exists(ckpt_with_v):
        print("\n[Stage 1] Resuming from cached BC checkpoints...", flush=True)
        bc_no_crit_model.load_state_dict(torch.load(ckpt_no_crit, map_location=device, weights_only=True))
        bc_with_v_model.load_state_dict(torch.load(ckpt_with_v, map_location=device, weights_only=True))
    else:
        t1 = time.perf_counter()
        print(
            f"\n[Stage 1] Streaming MILP BC ({train_cfg.bc_stream_steps} steps, "
            f"prefill={train_cfg.bc_initial_episodes} eps, workers={train_cfg.num_workers})...",
            flush=True,
        )
        with StreamingOracleBuffer(
            sim_cfg,
            capacity=train_cfg.bc_buffer_capacity,
            num_workers=train_cfg.num_workers,
            gamma=train_cfg.gamma,
            seed=train_cfg.seed,
        ) as stream_buf:
            stream_buf.prefill(train_cfg.bc_initial_episodes)
            print(f"  Prefilled {len(stream_buf.buffer)} samples; starting dual-GPU training...", flush=True)
            bc_hist = train_imitation_streaming(
                bc_with_v_model,
                stream_buf,
                val_data=val_data,
                val_seeds=val_seeds,
                sim_cfg=sim_cfg,
                train_cfg=train_cfg,
                device=device,
                checkpoint_no_critic_path=ckpt_no_crit,
                checkpoint_with_v_path=ckpt_with_v,
            )
        bc_no_crit_model.load_state_dict(torch.load(ckpt_no_crit, map_location=device, weights_only=True))
        _write_progress(
            args.out_dir,
            "stage1",
            {
                "elapsed_s": round(time.perf_counter() - t1, 1),
                "best_val_f1": max(bc_hist["val_f1"]),
                "val_v_rmse": bc_hist["val_v_rmse"][-1],
            },
        )

    # Stage 2a: Cold-V PPO (from pure BC without V pre-training or warm-up)
    ckpt_ppo_cold = os.path.join(args.ckpt_dir, "ppo_cold_v.pt")
    ppo_cold_model = copy.deepcopy(bc_no_crit_model).to(device)
    if args.resume and os.path.exists(ckpt_ppo_cold):
        print("\n[Stage 2a] Resuming Cold-V PPO checkpoint...", flush=True)
        ppo_cold_model.load_state_dict(torch.load(ckpt_ppo_cold, map_location=device, weights_only=True))
    else:
        t2a = time.perf_counter()
        print(f"\n[Stage 2a] Cold-V PPO ({train_cfg.rl_episodes} eps, skip_warmup=True)...", flush=True)
        h_cold = finetune_ppo(
            ppo_cold_model,
            sim_cfg,
            train_cfg,
            device,
            checkpoint_path=ckpt_ppo_cold,
            skip_warmup=True,
            val_seeds=val_seeds[:6],
        )
        _write_progress(
            args.out_dir,
            "stage2a_cold_ppo",
            {"elapsed_s": round(time.perf_counter() - t2a, 1), "val_reward": h_cold["val_reward"]},
        )

    # Stage 2b: Pretrained-V PPO (frozen-backbone MILP V + on-policy warm-up)
    ckpt_ppo_pre = os.path.join(args.ckpt_dir, "ppo_pretrained_v.pt")
    ppo_pre_model = copy.deepcopy(bc_with_v_model).to(device)
    if args.resume and os.path.exists(ckpt_ppo_pre):
        print("\n[Stage 2b] Resuming Pretrained-V PPO checkpoint...", flush=True)
        ppo_pre_model.load_state_dict(torch.load(ckpt_ppo_pre, map_location=device, weights_only=True))
    else:
        t2b = time.perf_counter()
        print(f"\n[Stage 2b] Pretrained-V PPO ({train_cfg.rl_episodes} eps, warmup={train_cfg.critic_warmup_episodes} eps)...", flush=True)
        h_pre = finetune_ppo(
            ppo_pre_model,
            sim_cfg,
            train_cfg,
            device,
            checkpoint_path=ckpt_ppo_pre,
            skip_warmup=False,
            val_seeds=val_seeds[:6],
        )
        _write_progress(
            args.out_dir,
            "stage2b_pretrained_ppo",
            {
                "elapsed_s": round(time.perf_counter() - t2b, 1),
                "critic_rmse_before": h_pre["critic_rmse_before"][0],
                "critic_rmse_after": h_pre["critic_rmse_after"][0],
                "val_reward": h_pre["val_reward"],
            },
        )

    # Stage 3: Parallel Contrastive GraphQCritic
    ckpt_q = os.path.join(args.ckpt_dir, "q_critic.pt")
    q_ds_cache = os.path.join(args.data_dir, "q_dataset.pt")
    q_model = GraphQCritic(model_cfg).to(device)

    if args.resume and os.path.exists(q_ds_cache):
        print("\n[Stage 3] Loading cached contrastive Q-dataset...", flush=True)
        q_dataset = torch.load(q_ds_cache, weights_only=False)
    else:
        t3c = time.perf_counter()
        print(
            f"\n[Stage 3a] Collecting contrastive Q(s, A) dataset ({train_cfg.q_episodes} eps, {train_cfg.num_workers} workers)...",
            flush=True,
        )
        q_dataset = collect_q_critic_dataset_parallel(
            sim_cfg,
            ppo_pre_model,
            device,
            train_cfg,
            seed=train_cfg.seed + 700,
            num_workers=train_cfg.num_workers,
        )
        torch.save(q_dataset, q_ds_cache)
        print(f"  Collected {len(q_dataset)} states in {time.perf_counter() - t3c:.1f}s.", flush=True)

    if args.resume and os.path.exists(ckpt_q):
        print("[Stage 3b] Resuming Q-Critic checkpoint...", flush=True)
        q_model.load_state_dict(torch.load(ckpt_q, map_location=device, weights_only=True))
    else:
        t3t = time.perf_counter()
        print(f"\n[Stage 3b] Training GraphQCritic ({train_cfg.q_train_steps} steps)...", flush=True)
        q_hist = train_q_critic_steps(q_model, q_dataset, train_cfg, device, checkpoint_path=ckpt_q)
        _write_progress(
            args.out_dir,
            "stage3_q_critic",
            {
                "elapsed_s": round(time.perf_counter() - t3t, 1),
                "states": len(q_dataset),
                "val_rmse": q_hist["val_rmse"][-1],
                "best_rank_acc": max(q_hist["val_rank_acc"]),
            },
        )

    # Stage 4: Q-AWR fine-tuning
    ckpt_awr = os.path.join(args.ckpt_dir, "q_awr.pt")
    awr_model = copy.deepcopy(bc_with_v_model).to(device)
    if args.resume and os.path.exists(ckpt_awr):
        print("\n[Stage 4] Resuming Q-AWR checkpoint...", flush=True)
        awr_model.load_state_dict(torch.load(ckpt_awr, map_location=device, weights_only=True))
    else:
        t4 = time.perf_counter()
        print(f"\n[Stage 4] Fine-tuning Actor via Q-AWR ({train_cfg.awr_train_steps} steps)...", flush=True)
        awr_hist = finetune_q_awr_steps(
            awr_model,
            q_model,
            q_dataset,
            sim_cfg,
            train_cfg,
            device,
            checkpoint_path=ckpt_awr,
            val_seeds=val_seeds[:6],
        )
        _write_progress(
            args.out_dir,
            "stage4_q_awr",
            {"elapsed_s": round(time.perf_counter() - t4, 1), "val_reward": awr_hist["val_reward"]},
        )

    # Stage 5: Held-out Evaluation across all 9 policies on prepared test_seeds
    print(f"\n[Stage 5] Evaluating all 9 policies on {len(test_seeds)} prepared held-out test episodes...", flush=True)
    neural_policies = [
        TransformerPolicyWrapper(bc_no_crit_model, device, "row_topk_mutual", "Transformer-BC (Row Top-K Mutual)"),
        TransformerPolicyWrapper(bc_no_crit_model, device, "greedy_b_matching", "Transformer-BC (Greedy b-Matching)"),
        TransformerPolicyWrapper(ppo_cold_model, device, "greedy_b_matching", "Transformer-BC+PPO (Cold V-Critic)"),
        TransformerPolicyWrapper(ppo_pre_model, device, "greedy_b_matching", "Transformer-BC+PPO (Pretrained V-Critic)"),
        QCriticRerankPolicy(bc_with_v_model, q_model, device, num_candidates=train_cfg.q_best_of_k, name="Transformer-BC + Q-Critic (Best-of-K)"),
        TransformerPolicyWrapper(awr_model, device, "greedy_b_matching", "Transformer-BC + Q-AWR (Greedy b-Matching)"),
    ]

    results = list(test_baselines)
    for pol in neural_policies:
        res = evaluate_policy(pol, sim_cfg, num_episodes=len(test_seeds), seeds=test_seeds)
        results.append(res)

    print()
    print_benchmark_table(results)
    print(f"\nMean feasible degree per satellite: {results[0]['mean_feasible_sat_deg']:.2f} (port cap={sim_cfg.sat_ports})")

    scalability = benchmark_scalability(ppo_pre_model, device, sim_cfg)
    print("\nScalability timing (ms/step):")
    for label, s in scalability.items():
        print(
            f"  {label:10s} (N={s['num_nodes']:3d}): Transformer={s['transformer_ms']:.2f} ms | MILP={s['milp_ms']:.2f} ms"
        )

    save_benchmark_artifacts(results, scalability, output_dir=args.out_dir)
    if not args.quick:
        os.makedirs("results", exist_ok=True)
        shutil.copy2(os.path.join(args.out_dir, "benchmark_metrics.json"), "results/benchmark_metrics.json")
        shutil.copy2(os.path.join(args.out_dir, "benchmark_comparison.png"), "results/benchmark_comparison.png")

    _write_progress(args.out_dir, "stage5_eval", {"status": "complete"})
    print(f"\nSaved {args.out_dir}/benchmark_metrics.json and benchmark_comparison.png", flush=True)


if __name__ == "__main__":
    main()
