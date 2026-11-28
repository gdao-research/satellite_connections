"""N=256 congested dual-GPU ablation runner: raw vs. hybrid Fourier/PLR feature encodings."""

import argparse
import copy
import json
import os
import random
import time
from typing import Dict, List

import numpy as np
import torch

from satconn.config import (
    ModelConfig,
    SimConfig,
    TrainConfig,
    n256_balanced_sim_config,
    n256_large_model_config,
    n256_large_train_config,
    n256_model_config,
    n256_sim_config,
    n256_train_config,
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
    finetune_grpo,
    finetune_ppo,
    train_imitation_streaming,
    train_q_critic_steps,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run N=256 raw vs. PLR+LFF ablation with gradient checkpointing."
    )
    parser.add_argument("--scenario", choices=["congested", "balanced"], default="congested")
    parser.add_argument("--model-size", choices=["base", "large"], default="base")
    parser.add_argument("--encoding", choices=["raw", "plr_lff"], default="raw")
    parser.add_argument("--use-rope", action="store_true", help="Enable continuous nD mixed-frequency RoPE.")
    parser.add_argument("--prepare-only", action="store_true", help="Only build val/test cache and exit.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test of full N=256 pipeline.")
    parser.add_argument("--resume", action="store_true", help="Skip stages with saved checkpoints.")
    parser.add_argument("--retrain-ppo", action="store_true", help="Retrain Stage 2 PPO from Stage 1 BC checkpoint.")
    parser.add_argument("--run-grpo", action="store_true", help="Run experimental critic-free GRPO (Stage 2b).")
    parser.add_argument("--retrain-grpo", action="store_true", help="Retrain experimental Stage 2b GRPO from Stage 1 BC checkpoint.")
    parser.add_argument("--rebuild-data", action="store_true", help="Force rebuild of val/test cache.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel CPU workers for streaming/prep.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--ckpt-dir", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument(
        "--compare-dirs",
        nargs="+",
        metavar="DIR",
        help="Compare completed benchmark_metrics.json files across two or more N=256 output dirs.",
    )
    return parser.parse_args()


def _write_progress(out_dir: str, stage: str, info: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "progress.json")
    data: dict = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    data[stage] = {**info, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def compare_outputs(dirs: List[str]) -> None:
    loaded = []
    is_balanced = any("n256_bal_" in os.path.basename(os.path.normpath(d)) for d in dirs)
    is_large = any("_large_" in os.path.basename(os.path.normpath(d)) for d in dirs)
    for d in dirs:
        with open(os.path.join(d, "benchmark_metrics.json"), "r", encoding="utf-8") as f:
            data = json.load(f)
        lbl = os.path.basename(os.path.normpath(d))
        lbl = (
            lbl.replace("results_n256_bal_large_", "")
            .replace("results_n256_large_", "")
            .replace("results_n256_bal_", "")
            .replace("results_n256_", "")
        )
        loaded.append((lbl, {r["policy"]: r for r in data["results"]}))

    ref_policies: List[str] = []
    seen_policies = set()
    for _, rmap in loaded:
        for pname in rmap.keys():
            if pname not in seen_policies:
                seen_policies.add(pname)
                ref_policies.append(pname)
    topo_label = "128 Sat / 24 GW / 104 Mobile" if is_balanced else "96 Sat / 16 GW / 144 Mobile"
    size_label = " [Large ~16.6M]" if is_large else ""
    print(f"\n=== N=256 ({topo_label}){size_label} Side-by-Side Comparison ===")
    header = (
        f"{'Policy':<44} | {'Variant':<10} | {'Gbps':>6} | {'Sat%':>5} | {'Lat':>6} | "
        f"{'Drop%':>6} | {'Conn%':>6} | {'Churn%':>6} | {'Reward':>7} | {'ms':>6} | {'Viol':>4}"
    )
    print(header)
    print("-" * len(header))

    baselines = {"GreedyCapacity", "LookaheadHeuristic", "ExactMILPOracle"}
    for pol_name in ref_policies:
        for idx, (lbl, rmap) in enumerate(loaded):
            m = rmap.get(pol_name)
            if m is None:
                continue
            if pol_name in baselines and idx > 0:
                continue
            v_lbl = "ref" if pol_name in baselines else lbl
            print(
                f"{pol_name:<44} | {v_lbl:<10} | {m['delivered_gbps']:6.2f} | "
                f"{m['demand_satisfaction_pct']:5.1f} | {m['mean_latency_ms']:6.2f} | "
                f"{m['drop_rate_pct']:6.1f} | {m['connectivity_pct']:6.1f} | {m['link_churn_pct']:6.1f} | "
                f"{m['step_reward']:7.2f} | {m['inference_ms']:6.2f} | {m['constraint_violations']:4d}"
            )

    summary = {"dirs": dirs, "variants": [lbl for lbl, _ in loaded]}
    cmp_stem = f"results_n256{'_bal' if is_balanced else ''}{'_large' if is_large else ''}_comparison.json"
    out_cmp = os.path.join(os.path.dirname(dirs[-1]) or ".", cmp_stem)
    with open(out_cmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved comparison index to {out_cmp}")


def main() -> None:
    args = parse_args()
    if args.compare_dirs:
        compare_outputs(args.compare_dirs)
        return

    tag = f"{'raw' if args.encoding == 'raw' else 'plr'}{'_rope' if args.use_rope else ''}"
    data_prefix = "n256_bal" if args.scenario == "balanced" else "n256"
    run_prefix = f"{data_prefix}{'_large' if args.model_size == 'large' else ''}"
    data_dir = args.data_dir or f"data/{data_prefix}"
    ckpt_dir = args.ckpt_dir or f"checkpoints_{run_prefix}_{tag}"
    out_dir = args.out_dir or f"results_{run_prefix}_{tag}"

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    sim_cfg: SimConfig = n256_balanced_sim_config() if args.scenario == "balanced" else n256_sim_config()
    if args.model_size == "large":
        model_cfg: ModelConfig = n256_large_model_config(feature_encoding=args.encoding, use_rope=args.use_rope)
        train_cfg: TrainConfig = n256_large_train_config()
    else:
        model_cfg = n256_model_config(feature_encoding=args.encoding, use_rope=args.use_rope)
        train_cfg = n256_train_config()
    train_cfg.num_workers = max(1, int(args.workers))

    if args.quick:
        sim_cfg.episode_steps = 12
        train_cfg.val_episodes = 2
        train_cfg.eval_episodes = 2
        train_cfg.bc_initial_episodes = 2
        train_cfg.bc_stream_steps = 16
        train_cfg.v_pretrain_steps = 8
        train_cfg.critic_warmup_episodes = 2
        train_cfg.critic_warmup_epochs = 4
        train_cfg.rl_episodes = 4
        train_cfg.ppo_batch_episodes = 2
        train_cfg.grpo_iters = 2
        train_cfg.grpo_episodes_per_iter = 1
        train_cfg.grpo_states_per_episode = 3
        train_cfg.grpo_group_size = 3
        train_cfg.grpo_rollout_horizon = 2
        train_cfg.q_episodes = 2
        train_cfg.q_train_steps = 16
        train_cfg.q_best_of_k = 6
        train_cfg.milp_time_limit = 0.5

    random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg.seed)

    # Stage 0: Prepare or load shared N=256 val/test cache
    t0 = time.perf_counter()
    print(
        f"[Stage 0] Val/Test cache ({args.scenario}: {sim_cfg.num_sats} sat, {sim_cfg.num_ground} gw, {sim_cfg.num_mobile} mob; "
        f"{train_cfg.val_episodes} val, {train_cfg.eval_episodes} test, workers={train_cfg.num_workers}) -> {data_dir}",
        flush=True,
    )
    prep = prepare_val_and_test_datasets(
        sim_cfg,
        val_episodes=train_cfg.val_episodes,
        test_episodes=train_cfg.eval_episodes,
        data_dir=data_dir,
        gamma=train_cfg.gamma,
        num_workers=train_cfg.num_workers,
        rebuild=args.rebuild_data,
        val_time_limit=train_cfg.milp_time_limit,
        milp_time_limit=train_cfg.milp_time_limit,
    )
    val_data: List[dict] = prep["val_data"]
    val_seeds: List[int] = prep["val_seeds"]
    test_seeds: List[int] = prep["test_seeds"]
    test_baselines: List[dict] = prep["test_baselines"]
    print(
        f"Stage 0 done in {time.perf_counter() - t0:.1f}s (from_cache={prep['from_cache']}, val_samples={len(val_data)}).",
        flush=True,
    )

    if args.prepare_only:
        print_benchmark_table(test_baselines)
        return

    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    actor_tmp = SatelliteGraphTransformer(model_cfg)
    q_tmp = GraphQCritic(model_cfg)
    actor_params = sum(p.numel() for p in actor_tmp.parameters())
    q_params = sum(p.numel() for p in q_tmp.parameters())
    del actor_tmp, q_tmp

    print(
        f"Device: {device} | Encoding: {args.encoding} | RoPE: {model_cfg.use_rope} | GradCkpt: {model_cfg.gradient_checkpointing} | "
        f"N={sim_cfg.num_nodes} ({sim_cfg.num_sats} sat, {sim_cfg.num_ground} gw, {sim_cfg.num_mobile} mob)",
        flush=True,
    )
    print(
        f"Params: Actor={actor_params/1e6:.2f}M | QCritic={q_params/1e6:.2f}M | "
        f"workers={train_cfg.num_workers} | milp_limit={train_cfg.milp_time_limit}s",
        flush=True,
    )
    _write_progress(
        out_dir,
        "config",
        {
            "scenario": args.scenario,
            "model_size": args.model_size,
            "encoding": args.encoding,
            "use_rope": model_cfg.use_rope,
            "actor_params": actor_params,
            "q_params": q_params,
            "num_nodes": sim_cfg.num_nodes,
            "num_sats": sim_cfg.num_sats,
            "num_ground": sim_cfg.num_ground,
            "num_mobile": sim_cfg.num_mobile,
            "val_samples": len(val_data),
        },
    )

    # Stage 1: Streaming MILP BC + Frozen-Backbone V-Critic
    ckpt_no_crit = os.path.join(ckpt_dir, "bc_no_critic.pt")
    ckpt_with_v = os.path.join(ckpt_dir, "bc_with_v.pt")
    bc_no_crit_model = SatelliteGraphTransformer(model_cfg)
    bc_with_v_model = SatelliteGraphTransformer(model_cfg).to(device)

    if args.resume and os.path.exists(ckpt_no_crit) and os.path.exists(ckpt_with_v):
        print("\n[Stage 1] Resuming cached BC checkpoints...", flush=True)
        bc_no_crit_model.load_state_dict(torch.load(ckpt_no_crit, map_location="cpu", weights_only=True))
        bc_with_v_model.load_state_dict(torch.load(ckpt_with_v, map_location="cpu", weights_only=True))
    else:
        t1 = time.perf_counter()
        print(
            f"\n[Stage 1] Streaming MILP BC ({train_cfg.bc_stream_steps} steps, "
            f"bs={train_cfg.bc_batch_size}x{train_cfg.bc_grad_accum}, "
            f"prefill={train_cfg.bc_initial_episodes} eps, workers={train_cfg.num_workers})...",
            flush=True,
        )
        with StreamingOracleBuffer(
            sim_cfg,
            capacity=train_cfg.bc_buffer_capacity,
            num_workers=train_cfg.num_workers,
            gamma=train_cfg.gamma,
            seed=train_cfg.seed,
            time_limit=train_cfg.milp_time_limit,
            cold_time_limit=max(0.4, train_cfg.milp_time_limit * 0.7),
        ) as stream_buf:
            stream_buf.prefill(train_cfg.bc_initial_episodes)
            print(f"  Prefilled {len(stream_buf.buffer)} samples.", flush=True)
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
        bc_no_crit_model.load_state_dict(torch.load(ckpt_no_crit, map_location="cpu", weights_only=True))
        _write_progress(
            out_dir,
            "stage1",
            {
                "elapsed_s": round(time.perf_counter() - t1, 1),
                "best_val_f1": max(bc_hist["val_f1"]),
                "val_v_rmse": bc_hist["val_v_rmse"][-1],
            },
        )

    bc_with_v_model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Stage 2: Pretrained-V PPO
    ckpt_ppo_pre = os.path.join(ckpt_dir, "ppo_pretrained_v.pt")
    ppo_pre_model = copy.deepcopy(bc_with_v_model).to(device)
    if args.resume and not args.retrain_ppo and os.path.exists(ckpt_ppo_pre):
        print("\n[Stage 2] Resuming Pretrained-V PPO checkpoint...", flush=True)
        ppo_pre_model.load_state_dict(torch.load(ckpt_ppo_pre, map_location=device, weights_only=True))
    else:
        t2 = time.perf_counter()
        print(
            f"\n[Stage 2] Pretrained-V PPO ({train_cfg.rl_episodes} eps, warmup={train_cfg.critic_warmup_episodes} eps, "
            f"mb={train_cfg.ppo_minibatch_steps}x{train_cfg.ppo_grad_accum}, "
            f"kl_coef={train_cfg.ppo_kl_coef}, temp={train_cfg.ppo_temperature}, lr={train_cfg.rl_lr})...",
            flush=True,
        )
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
            out_dir,
            "stage2_pretrained_ppo",
            {
                "elapsed_s": round(time.perf_counter() - t2, 1),
                "critic_rmse_before": h_pre["critic_rmse_before"][0],
                "critic_rmse_after": h_pre["critic_rmse_after"][0],
                "kl_coef": train_cfg.ppo_kl_coef,
                "ppo_temperature": train_cfg.ppo_temperature,
                "kl_loss": h_pre["kl_loss"],
                "val_reward": h_pre["val_reward"],
            },
        )

    ppo_pre_model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Stage 2b: Experimental Critic-Free GRPO (from Stage 1 BC checkpoint)
    ckpt_grpo = os.path.join(ckpt_dir, "grpo_actor.pt")
    grpo_model = None
    if args.run_grpo:
        grpo_model = copy.deepcopy(bc_with_v_model).to(device)
        if args.resume and not args.retrain_grpo and os.path.exists(ckpt_grpo):
            print("\n[Stage 2b] Resuming experimental GRPO checkpoint...", flush=True)
            grpo_model.load_state_dict(torch.load(ckpt_grpo, map_location=device, weights_only=True))
        else:
            t2b = time.perf_counter()
            print(
                f"\n[Stage 2b] Experimental GRPO ({train_cfg.grpo_iters} iters, G={train_cfg.grpo_group_size}, "
                f"H={train_cfg.grpo_rollout_horizon}, mb={train_cfg.grpo_minibatch_states}x{train_cfg.grpo_grad_accum}, "
                f"kl_coef={train_cfg.grpo_kl_coef}, temp={train_cfg.grpo_temperature}, lr={train_cfg.grpo_lr})...",
                flush=True,
            )
            h_grpo = finetune_grpo(
                grpo_model,
                sim_cfg,
                train_cfg,
                device,
                checkpoint_path=ckpt_grpo,
                val_seeds=val_seeds[:6],
            )
            _write_progress(
                out_dir,
                "stage2b_grpo",
                {
                    "elapsed_s": round(time.perf_counter() - t2b, 1),
                    "group_size": train_cfg.grpo_group_size,
                    "rollout_horizon": train_cfg.grpo_rollout_horizon,
                    "kl_coef": train_cfg.grpo_kl_coef,
                    "temperature": train_cfg.grpo_temperature,
                    "kl_loss": h_grpo["kl_loss"],
                    "best_minus_greedy": h_grpo["best_minus_greedy"],
                    "val_reward": h_grpo["val_reward"],
                },
            )
        grpo_model.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Stage 3: Per-run Contrastive GraphQCritic (q_dataset cached inside ckpt_dir)
    ckpt_q = os.path.join(ckpt_dir, "q_critic.pt")
    q_ds_cache = os.path.join(ckpt_dir, "q_dataset.pt")
    q_model = GraphQCritic(model_cfg)

    if args.resume and os.path.exists(q_ds_cache) and os.path.getsize(q_ds_cache) > 0:
        print("\n[Stage 3a] Loading cached per-run Q-dataset...", flush=True)
        q_dataset = torch.load(q_ds_cache, weights_only=False)
    else:
        t3c = time.perf_counter()
        print(
            f"\n[Stage 3a] Collecting contrastive Q(s, A) dataset ({train_cfg.q_episodes} eps, {train_cfg.num_workers} workers)...",
            flush=True,
        )
        ppo_pre_model.to(device)
        q_dataset = collect_q_critic_dataset_parallel(
            sim_cfg,
            ppo_pre_model,
            device,
            train_cfg,
            seed=train_cfg.seed + 700,
            num_workers=train_cfg.num_workers,
        )
        ppo_pre_model.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        tmp_cache = q_ds_cache + ".tmp"
        torch.save(q_dataset, tmp_cache)
        os.replace(tmp_cache, q_ds_cache)
        print(f"  Collected {len(q_dataset)} states in {time.perf_counter() - t3c:.1f}s.", flush=True)

    q_model.to(device)
    if args.resume and os.path.exists(ckpt_q):
        print("[Stage 3b] Resuming Q-Critic checkpoint...", flush=True)
        q_model.load_state_dict(torch.load(ckpt_q, map_location=device, weights_only=True))
    else:
        t3t = time.perf_counter()
        print(
            f"\n[Stage 3b] Training GraphQCritic ({train_cfg.q_train_steps} steps, "
            f"states={train_cfg.q_states_per_batch}x{train_cfg.q_grad_accum})...",
            flush=True,
        )
        q_hist = train_q_critic_steps(q_model, q_dataset, train_cfg, device, checkpoint_path=ckpt_q)
        _write_progress(
            out_dir,
            "stage3_q_critic",
            {
                "elapsed_s": round(time.perf_counter() - t3t, 1),
                "states": len(q_dataset),
                "val_rmse": q_hist["val_rmse"][-1],
                "best_rank_acc": max(q_hist["val_rank_acc"]),
            },
        )
    q_model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Stage 4: Held-out N=256 evaluation across baselines + neural policies
    print(f"\n[Stage 4] Evaluating all policies ({args.encoding}, {args.model_size}) on {len(test_seeds)} held-out N=256 episodes...", flush=True)
    bc_no_crit_model.to(device)
    bc_with_v_model.to(device)
    ppo_pre_model.to(device)
    q_model.to(device)
    if grpo_model is not None:
        grpo_model.to(device)
    neural_policies = [
        TransformerPolicyWrapper(bc_no_crit_model, device, "row_topk_mutual", "Transformer-BC (Row Top-K Mutual)"),
        TransformerPolicyWrapper(bc_no_crit_model, device, "greedy_b_matching", "Transformer-BC (Greedy b-Matching)"),
        TransformerPolicyWrapper(ppo_pre_model, device, "greedy_b_matching", "Transformer-BC+PPO (Pretrained V-Critic)"),
        QCriticRerankPolicy(bc_with_v_model, q_model, device, num_candidates=train_cfg.q_best_of_k, name="Transformer-BC + Q-Critic (Best-of-K)"),
        QCriticRerankPolicy(ppo_pre_model, q_model, device, num_candidates=train_cfg.q_best_of_k, name="Transformer-BC+PPO + Q-Critic (Best-of-K)"),
    ]
    if grpo_model is not None:
        neural_policies.extend(
            [
                TransformerPolicyWrapper(grpo_model, device, "greedy_b_matching", "Transformer-BC+GRPO (Experimental)"),
                QCriticRerankPolicy(grpo_model, q_model, device, num_candidates=train_cfg.q_best_of_k, name="Transformer-BC+GRPO + Q-Critic (Best-of-K)"),
            ]
        )

    results = list(test_baselines)
    for pol in neural_policies:
        res = evaluate_policy(pol, sim_cfg, num_episodes=len(test_seeds), seeds=test_seeds)
        results.append(res)

    print()
    print_benchmark_table(results)
    print(f"\nMean feasible degree per satellite: {results[0]['mean_feasible_sat_deg']:.2f} (port cap={sim_cfg.sat_ports})")

    scalability = benchmark_scalability(ppo_pre_model, device, sim_cfg)
    save_benchmark_artifacts(results, scalability, output_dir=out_dir)
    _write_progress(out_dir, "stage4_eval", {"results": results, "scalability": scalability})
    print(f"\nCompleted N=256 run ({args.encoding}). Artifacts saved in {out_dir}/.", flush=True)


if __name__ == "__main__":
    main()
