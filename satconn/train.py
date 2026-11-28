"""Two-stage + Q-critic training pipelines: MILP BC+V pretraining, PPO, Q(s,A), and Q-AWR."""

import copy
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from satconn.baselines import ExactMILPOracle, GreedyCapacityPolicy, LookaheadHeuristicPolicy
from satconn.config import SimConfig, TrainConfig
from satconn.data import StreamingOracleBuffer, _worker_q_episode_candidates, decompress_sample
from satconn.decoders import decode_greedy_b_matching
from satconn.env import SatelliteNetworkEnv
from satconn.model import GraphQCritic, SatelliteGraphTransformer


def _unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def _maybe_dp(model: nn.Module, device: torch.device, use_dp: bool = True) -> nn.Module:
    """Keep single-GPU execution (DataParallel deadlocks on Pascal GTX 1080)."""
    return model


def obs_to_tensors(
    obs: Dict[str, np.ndarray], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert a single observation dict into batched (B=1) PyTorch tensors."""
    node_types = torch.from_numpy(obs["node_types"]).long().unsqueeze(0).to(device)
    node_features = torch.from_numpy(obs["node_features"]).float().unsqueeze(0).to(device)
    edge_features = torch.from_numpy(obs["edge_features"]).float().unsqueeze(0).to(device)
    mask = torch.from_numpy(obs["mask"]).float().unsqueeze(0).to(device)
    max_ports = torch.from_numpy(obs["max_ports"]).long().to(device)
    return node_types, node_features, edge_features, mask, max_ports


def _make_sample(
    obs: Dict[str, np.ndarray], target_adj: np.ndarray, mc_return: float = 0.0
) -> Dict[str, np.ndarray]:
    return {
        "node_types": obs["node_types"].astype(np.int64),
        "node_features": obs["node_features"].astype(np.float32),
        "edge_features": obs["edge_features"].astype(np.float32),
        "mask": obs["mask"].astype(np.float32),
        "max_ports": obs["max_ports"].astype(np.int64),
        "target_adj": target_adj.astype(np.float32),
        "mc_return": np.float32(mc_return),
    }


def _make_cold_obs(obs: Dict[str, np.ndarray], sim_cfg: SimConfig) -> Dict[str, np.ndarray]:
    """Create a cold-start copy of obs (prev_adj=0) so BC learns physics, not just prev_adj copying."""
    cold = {k: v.copy() for k, v in obs.items()}
    cold["prev_adj"].fill(0.0)
    cold["eff_capacity_gbps"] = cold["raw_capacity_gbps"] * (1.0 - sim_cfg.pat_penalty)
    max_cap = max(sim_cfg.base_isl_capacity_gbps, sim_cfg.base_access_capacity_gbps, 1.0)
    cold["edge_features"][:, :, 4] = (cold["eff_capacity_gbps"] / max_cap).astype(np.float32)
    cold["edge_features"][:, :, 6] = 0.0
    cold["node_features"][:, 8] = 0.0
    return cold


def collect_oracle_dataset(
    sim_cfg: SimConfig,
    num_episodes: int,
    seed: int = 42,
    gamma: float = 0.95,
) -> List[Dict[str, np.ndarray]]:
    """Roll out ExactMILPOracle to collect (obs, target_adj, mc_return) demonstration pairs."""
    env = SatelliteNetworkEnv(sim_cfg)
    oracle = ExactMILPOracle(sim_cfg, time_limit=0.2)
    cold_oracle = ExactMILPOracle(sim_cfg, time_limit=0.15)
    dataset: List[Dict[str, np.ndarray]] = []

    for ep in range(num_episodes):
        obs = env.reset(seed=seed + ep)
        ep_records: List[Tuple[Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]], float]] = []

        for step_idx in range(sim_cfg.episode_steps):
            target_adj = oracle.select_action(obs)
            main_sample = _make_sample(obs, target_adj)
            cold_sample: Optional[Dict[str, np.ndarray]] = None

            # Add cold-start supervision every 4th step so policy cannot rely solely on prev_adj
            if step_idx > 0 and step_idx % 4 == 0:
                cold_obs = _make_cold_obs(obs, sim_cfg)
                cold_target = cold_oracle.select_action(cold_obs)
                cold_sample = _make_sample(cold_obs, cold_target)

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

        for main_s, cold_s, _ in ep_records:
            dataset.append(main_s)
            if cold_s is not None:
                dataset.append(cold_s)

    return dataset


def _collate_batch(
    samples: List[Dict[str, np.ndarray]], device: torch.device
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    node_types = torch.from_numpy(np.stack([s["node_types"] for s in samples])).long().to(device)
    node_features = (
        torch.from_numpy(np.stack([s["node_features"] for s in samples])).float().to(device)
    )
    edge_features = (
        torch.from_numpy(np.stack([s["edge_features"] for s in samples])).float().to(device)
    )
    mask = torch.from_numpy(np.stack([s["mask"] for s in samples])).float().to(device)
    max_ports = torch.from_numpy(np.stack([s["max_ports"] for s in samples])).float().to(device)
    target_adj = torch.from_numpy(np.stack([s["target_adj"] for s in samples])).float().to(device)
    mc_returns = torch.from_numpy(
        np.array([float(s.get("mc_return", 0.0)) for s in samples], dtype=np.float32)
    ).to(device)
    return node_types, node_features, edge_features, mask, max_ports, target_adj, mc_returns


def train_imitation(
    model: SatelliteGraphTransformer,
    dataset: List[Dict[str, np.ndarray]],
    train_cfg: TrainConfig,
    device: torch.device,
    checkpoint_path: str = "",
    sim_cfg: Optional[SimConfig] = None,
) -> Dict[str, List[float]]:
    """Stage 1: Train Graph Transformer actor + V-critic jointly on MILP oracle rollouts."""
    model.to(device)
    rng = np.random.default_rng(train_cfg.seed)
    n_samples = len(dataset)
    val_split = max(1, int(0.1 * n_samples))
    perm = rng.permutation(n_samples)
    val_data = [dataset[i] for i in perm[:val_split]]
    train_data = [dataset[i] for i in perm[val_split:]] or val_data

    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.bc_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, train_cfg.bc_epochs)
    )

    n_nodes = train_data[0]["mask"].shape[0]
    triu_mask = torch.triu(
        torch.ones((n_nodes, n_nodes), device=device, dtype=torch.bool), diagonal=1
    ).unsqueeze(0)

    history: Dict[str, List[float]] = {"train_loss": [], "val_f1": [], "val_v_rmse": []}
    best_val_f1 = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for _ in range(train_cfg.bc_epochs):
        model.train()
        order = rng.permutation(len(train_data))
        epoch_losses: List[float] = []

        for start in range(0, len(order), train_cfg.bc_batch_size):
            batch_idx = order[start : start + train_cfg.bc_batch_size]
            batch = [train_data[i] for i in batch_idx]
            nt, nf, ef, mask, max_ports, target, mc_ret = _collate_batch(batch, device)

            raw_sym, _, values = model(nt, nf, ef, mask)
            valid = (mask > 0.5) & triu_mask
            if not bool(valid.any()):
                continue

            is_cold = (ef[:, :, :, 6].sum(dim=(1, 2)) < 0.5).float()
            sample_w = (1.0 + 1.5 * is_cold).view(-1, 1, 1).expand_as(raw_sym)

            logits = (raw_sym - model.stop_logit)[valid]
            labels = target[valid]
            weights = sample_w[valid]
            pos_w = torch.tensor([train_cfg.pos_weight], device=device, dtype=logits.dtype)
            bce = F.binary_cross_entropy_with_logits(
                logits, labels, weight=weights, pos_weight=pos_w
            )

            probs = torch.sigmoid(raw_sym - model.stop_logit) * mask
            probs = probs * (1.0 - torch.eye(n_nodes, device=device).unsqueeze(0))
            soft_deg = probs.sum(dim=-1)
            deg_loss = (F.relu(soft_deg - max_ports) ** 2).mean()

            loss = bce + train_cfg.degree_reg_weight * deg_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        scheduler.step()

        model.eval()
        tp = fp = fn = 0.0
        with torch.no_grad():
            for start in range(0, len(val_data), train_cfg.bc_batch_size):
                batch = val_data[start : start + train_cfg.bc_batch_size]
                nt, nf, ef, mask, _, target, _ = _collate_batch(batch, device)
                raw_sym, _, _ = model(nt, nf, ef, mask)
                valid = (mask > 0.5) & triu_mask
                preds = ((raw_sym - model.stop_logit)[valid] > 0.0).float()
                labs = target[valid]
                tp += float((preds * labs).sum().item())
                fp += float((preds * (1.0 - labs)).sum().item())
                fn += float(((1.0 - preds) * labs).sum().item())
        val_f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-8)

        history["train_loss"].append(float(np.mean(epoch_losses)) if epoch_losses else 0.0)
        history["val_f1"].append(val_f1)

        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Calibrate stop_logit threshold on closed-loop validation rollouts so multi-hop paths don't break
    if sim_cfg is not None:
        cal_seeds = [train_cfg.seed + 4000 + i for i in range(2)]
        best_thresh = float(model.stop_logit.item())
        best_cal_r = -1e9
        for cand in (-2.0, -1.5, -1.0, -0.5, 0.0):
            model.stop_logit.data.fill_(cand)
            r_cal = _evaluate_greedy_policy_reward(model, sim_cfg, device, cal_seeds)
            if r_cal > best_cal_r:
                best_cal_r = r_cal
                best_thresh = cand
        model.stop_logit.data.fill_(best_thresh)

    # Pre-train ONLY value_head on MILP MC returns with frozen actor backbone (prevents gradient interference)
    opt_v = torch.optim.Adam(model.value_head.parameters(), lr=3e-3)
    model.train()
    for _ in range(15):
        order = rng.permutation(len(train_data))
        for start in range(0, len(order), train_cfg.bc_batch_size):
            batch = [train_data[i] for i in order[start : start + train_cfg.bc_batch_size]]
            nt, nf, ef, mask, _, _, mc_ret = _collate_batch(batch, device)
            with torch.no_grad():
                h, _, _ = model.encode_backbone(nt, nf, ef)
                pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
            vals = model.value_head(pooled).squeeze(-1)
            v_loss = F.smooth_l1_loss(vals / 100.0, mc_ret / 100.0)
            opt_v.zero_grad()
            v_loss.backward()
            nn.utils.clip_grad_norm_(model.value_head.parameters(), max_norm=1.0)
            opt_v.step()

    model.eval()
    v_sq_err = 0.0
    v_count = 0
    with torch.no_grad():
        for start in range(0, len(val_data), train_cfg.bc_batch_size):
            batch = val_data[start : start + train_cfg.bc_batch_size]
            nt, nf, ef, mask, _, _, mc_ret = _collate_batch(batch, device)
            _, _, values = model(nt, nf, ef, mask)
            v_sq_err += float(((values - mc_ret) ** 2).sum().item())
            v_count += int(mc_ret.numel())
    history["val_v_rmse"].append(float(np.sqrt(v_sq_err / max(v_count, 1))))

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if checkpoint_path:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save(best_state, checkpoint_path)

    return history


def _evaluate_greedy_policy_reward(
    model: SatelliteGraphTransformer,
    sim_cfg: SimConfig,
    device: torch.device,
    seeds: List[int],
) -> float:
    model.eval()
    env = SatelliteNetworkEnv(sim_cfg)
    ep_rewards: List[float] = []
    with torch.no_grad():
        for s in seeds:
            obs = env.reset(seed=s)
            total_r = 0.0
            for _ in range(sim_cfg.episode_steps):
                nt, nf, ef, mask_t, _ = obs_to_tensors(obs, device)
                _, masked_scores, _ = model(nt, nf, ef, mask_t)
                scores_np = masked_scores[0].cpu().numpy()
                adj = decode_greedy_b_matching(
                    scores_np,
                    obs["mask"],
                    obs["max_ports"],
                    threshold=float(model.stop_logit.item()),
                )
                obs, r, done, _ = env.step(adj, strict=True)
                total_r += r
                if done:
                    break
            ep_rewards.append(total_r / sim_cfg.episode_steps)
    return float(np.mean(ep_rewards))


def _warmup_value_head(
    model: SatelliteGraphTransformer,
    sim_cfg: SimConfig,
    train_cfg: TrainConfig,
    device: torch.device,
) -> Tuple[float, float]:
    """Phase 2a: Freeze actor/backbone and fit value_head to infinite-horizon bootstrapped MC returns."""
    env = SatelliteNetworkEnv(sim_cfg)
    warmup_samples: List[Tuple[int, Dict[str, np.ndarray]]] = []
    model.eval()

    for ep in range(train_cfg.critic_warmup_episodes):
        obs = env.reset(seed=train_cfg.seed + 3000 + ep)
        ep_obs: List[Dict[str, np.ndarray]] = []
        ep_rew: List[float] = []
        for _ in range(sim_cfg.episode_steps):
            with torch.no_grad():
                nt, nf, ef, mask_t, max_ports_t = obs_to_tensors(obs, device)
                _, masked_scores, _ = model(nt, nf, ef, mask_t)
                adj, _, _, _ = model.sample_b_matching_action(
                    masked_scores[0],
                    mask_t[0],
                    max_ports_t,
                    deterministic=False,
                    temperature=train_cfg.ppo_temperature,
                )
            next_obs, rew, done, _ = env.step(adj, strict=True)
            ep_obs.append(obs)
            ep_rew.append(float(rew))
            obs = next_obs
            if done:
                break

        tail_start = max(0, len(ep_rew) // 2)
        tail_mean_r = float(np.mean(ep_rew[tail_start:])) if ep_rew else 0.0
        running_g = tail_mean_r / max(1.0 - train_cfg.gamma, 1e-3)
        ep_samples: List[Tuple[int, Dict[str, np.ndarray]]] = []
        for o, r in reversed(list(zip(ep_obs, ep_rew))):
            running_g = r + train_cfg.gamma * running_g
            ep_samples.append((ep, _make_sample(o, o["mask"], mc_return=running_g)))
        ep_samples.reverse()
        warmup_samples.extend(ep_samples)

    if not warmup_samples:
        return 0.0, 0.0

    # Precompute frozen pooled backbone representations once under eval()
    ep_ids = np.array([ep_i for ep_i, _ in warmup_samples], dtype=np.int64)
    samples_only = [s for _, s in warmup_samples]
    pooled_chunks: List[torch.Tensor] = []
    ret_chunks: List[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(samples_only), train_cfg.bc_batch_size):
            b = samples_only[start : start + train_cfg.bc_batch_size]
            nt, nf, ef, _, _, _, ret_b = _collate_batch(b, device)
            h, _, _ = model.encode_backbone(nt, nf, ef)
            pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
            pooled_chunks.append(pooled)
            ret_chunks.append(ret_b)
    pooled_all = torch.cat(pooled_chunks, dim=0)
    ret_all = torch.cat(ret_chunks, dim=0)

    n_eps = int(ep_ids.max()) + 1
    if n_eps >= 2:
        n_val_eps = max(1, int(round(0.2 * n_eps)))
        val_mask_np = ep_ids >= (n_eps - n_val_eps)
        train_idx = np.where(~val_mask_np)[0]
        val_idx = np.where(val_mask_np)[0]
    else:
        train_idx = np.arange(len(samples_only))
        val_idx = np.arange(len(samples_only))

    def _eval_pooled_rmse(indices: np.ndarray) -> float:
        model.eval()
        with torch.no_grad():
            preds = model.value_head(pooled_all[indices]).squeeze(-1)
            targs = ret_all[indices]
            return float(torch.sqrt(((preds - targs) ** 2).mean()).item())

    rmse_before = _eval_pooled_rmse(val_idx)
    loss_scale = max(float(ret_all[train_idx].std().item()), 100.0)
    best_val_rmse = rmse_before
    best_v_state = {k: v.detach().cpu().clone() for k, v in model.value_head.state_dict().items()}
    mb_size = min(64, max(1, len(train_idx)))

    opt_v = torch.optim.Adam(model.value_head.parameters(), lr=train_cfg.critic_warmup_lr)
    rng = np.random.default_rng(train_cfg.seed + 31)

    for _ in range(train_cfg.critic_warmup_epochs):
        model.value_head.train()
        perm = rng.permutation(train_idx)
        for start in range(0, len(perm), mb_size):
            idx_t = torch.from_numpy(perm[start : start + mb_size]).to(device=device, dtype=torch.long)
            vals = model.value_head(pooled_all[idx_t]).squeeze(-1)
            targs = ret_all[idx_t]
            loss = F.mse_loss(vals / loss_scale, targs / loss_scale)
            opt_v.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.value_head.parameters(), max_norm=1.0)
            opt_v.step()

        cur_val_rmse = _eval_pooled_rmse(val_idx)
        if cur_val_rmse <= best_val_rmse:
            best_val_rmse = cur_val_rmse
            best_v_state = {k: v.detach().cpu().clone() for k, v in model.value_head.state_dict().items()}

    model.value_head.load_state_dict({k: v.to(device) for k, v in best_v_state.items()})
    ret_mean = float(ret_all[train_idx].mean().item())
    ret_std = float(ret_all[train_idx].std().item())
    print(
        f"  Critic warmup: RMSE {rmse_before:.2f} -> {best_val_rmse:.2f} "
        f"(target mean={ret_mean:.1f}, std={ret_std:.1f})",
        flush=True,
    )
    return rmse_before, best_val_rmse


def _edge_kl_loss(
    raw_sym_b: torch.Tensor,
    model: SatelliteGraphTransformer,
    ref_model: Optional[SatelliteGraphTransformer],
    nt: torch.Tensor,
    nf: torch.Tensor,
    ef: torch.Tensor,
    mask_b: torch.Tensor,
    triu_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute exact edge-Bernoulli KL(pi_new || pi_ref) over upper-triangular feasible edges."""
    if ref_model is None:
        return raw_sym_b.sum() * 0.0
    valid_e = (mask_b > 0.5) & triu_mask
    if not bool(valid_e.any()):
        return raw_sym_b.sum() * 0.0
    with torch.no_grad():
        ref_raw_b, _, _ = ref_model(nt, nf, ef, mask_b)
    p_new = torch.sigmoid((raw_sym_b - model.stop_logit)[valid_e]).clamp(1e-6, 1.0 - 1e-6)
    p_ref = torch.sigmoid((ref_raw_b - ref_model.stop_logit)[valid_e]).clamp(1e-6, 1.0 - 1e-6)
    return (
        p_new * (torch.log(p_new) - torch.log(p_ref))
        + (1.0 - p_new) * (torch.log(1.0 - p_new) - torch.log(1.0 - p_ref))
    ).mean()


def finetune_ppo(
    model: SatelliteGraphTransformer,
    sim_cfg: SimConfig,
    train_cfg: TrainConfig,
    device: torch.device,
    checkpoint_path: str = "",
    skip_warmup: bool = False,
    val_seeds: Optional[List[int]] = None,
    use_dp: bool = True,
) -> Dict[str, List[float]]:
    """Stage 2: Optional on-policy V-critic warm-up + clipped PPO with exact b-matching log-probs."""
    model.to(device)
    if skip_warmup:
        rmse_before, rmse_after = 0.0, 0.0
    else:
        rmse_before, rmse_after = _warmup_value_head(model, sim_cfg, train_cfg, device)

    dp_model = _maybe_dp(model, device, use_dp=use_dp)
    ref_model: Optional[SatelliteGraphTransformer] = None
    if train_cfg.ppo_kl_coef > 0.0:
        ref_model = copy.deepcopy(model).to(device).eval()
        for param in ref_model.parameters():
            param.requires_grad_(False)

    actor_params = [p for n, p in model.named_parameters() if not n.startswith("value_head.")]
    critic_params = list(model.value_head.parameters())
    optimizer = torch.optim.Adam(
        [
            {"params": actor_params, "lr": train_cfg.rl_lr},
            {"params": critic_params, "lr": train_cfg.rl_critic_lr},
        ]
    )
    batch_episodes = max(1, min(train_cfg.ppo_batch_episodes, train_cfg.rl_episodes))
    n_iters = max(1, train_cfg.rl_episodes // batch_episodes)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, n_iters), eta_min=1e-6
    )
    env = SatelliteNetworkEnv(sim_cfg)

    if val_seeds is None:
        val_seeds = [train_cfg.seed + 5000 + i for i in range(4)]
    best_val_reward = _evaluate_greedy_policy_reward(model, sim_cfg, device, val_seeds)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    history: Dict[str, List[float]] = {
        "episode_reward": [],
        "val_reward": [best_val_reward],
        "policy_loss": [],
        "value_loss": [],
        "kl_loss": [],
        "critic_rmse_before": [rmse_before],
        "critic_rmse_after": [rmse_after],
    }

    log_every = max(1, n_iters // 10)
    triu_mask = torch.triu(
        torch.ones((sim_cfg.num_nodes, sim_cfg.num_nodes), device=device, dtype=torch.bool),
        diagonal=1,
    ).unsqueeze(0)

    for it in range(n_iters):
        trajectories = []
        ep_mean_rewards = []

        model.eval()
        for b in range(batch_episodes):
            ep_seed = train_cfg.seed + 1000 + it * batch_episodes + b
            obs = env.reset(seed=ep_seed)
            steps = []
            ep_r = 0.0
            for _ in range(sim_cfg.episode_steps):
                with torch.no_grad():
                    nt, nf, ef, mask_t, max_ports_t = obs_to_tensors(obs, device)
                    _, masked_scores, value = model(nt, nf, ef, mask_t)
                    adj, act_seq, log_prob, _ = model.sample_b_matching_action(
                        masked_scores[0],
                        mask_t[0],
                        max_ports_t,
                        deterministic=False,
                        temperature=train_cfg.ppo_temperature,
                    )
                next_obs, reward, done, _ = env.step(adj, strict=True)
                steps.append(
                    {
                        "obs": obs,
                        "action_seq": act_seq,
                        "old_log_prob": float(log_prob.item()) / max(len(act_seq), 1),
                        "reward": float(reward),
                        "value": float(value.item()),
                        "done": float(done),
                    }
                )
                ep_r += float(reward)
                obs = next_obs
                if done:
                    break

            T = len(steps)
            adv = np.zeros(T, dtype=np.float32)
            gae = 0.0
            with torch.no_grad():
                nt_f, nf_f, ef_f, mask_f, _ = obs_to_tensors(obs, device)
                _, _, v_f = model(nt_f, nf_f, ef_f, mask_f)
                next_val = float(v_f.item())
            for t in reversed(range(T)):
                delta = steps[t]["reward"] + train_cfg.gamma * next_val - steps[t]["value"]
                gae = delta + train_cfg.gamma * train_cfg.gae_lambda * gae
                adv[t] = gae
                next_val = steps[t]["value"]
            ret = adv + np.array([s["value"] for s in steps], dtype=np.float32)

            for t in range(T):
                steps[t]["advantage"] = float(adv[t])
                steps[t]["return"] = float(ret[t])
            trajectories.extend(steps)
            ep_mean_rewards.append(ep_r / max(T, 1))

        advs = np.array([s["advantage"] for s in trajectories], dtype=np.float32)
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)
        for i, s in enumerate(trajectories):
            s["norm_adv"] = float(advs[i])

        iter_ret_scale = max(float(np.std([s["return"] for s in trajectories])), 100.0)
        dp_model.train()
        rng = np.random.default_rng(train_cfg.seed + it)
        p_losses, v_losses, kl_losses = [], [], []
        minibatch_steps = max(1, train_cfg.ppo_minibatch_steps)
        grad_accum = max(1, train_cfg.ppo_grad_accum)
        mb_count = (len(trajectories) + minibatch_steps - 1) // minibatch_steps

        for _ in range(train_cfg.ppo_epochs):
            perm = rng.permutation(len(trajectories))
            optimizer.zero_grad()
            for mb_idx_num, start in enumerate(range(0, len(perm), minibatch_steps)):
                mb_idx = perm[start : start + minibatch_steps]
                mb = [trajectories[i] for i in mb_idx]

                nt, nf, ef, mask_b, max_ports_b, _, _ = _collate_batch(
                    [
                        {
                            "node_types": s["obs"]["node_types"],
                            "node_features": s["obs"]["node_features"],
                            "edge_features": s["obs"]["edge_features"],
                            "mask": s["obs"]["mask"],
                            "max_ports": s["obs"]["max_ports"],
                            "target_adj": s["obs"]["mask"],
                        }
                        for s in mb
                    ],
                    device,
                )
                raw_sym_b, masked_scores_b, values_b = dp_model(
                    nt, nf, ef, mask_b, detach_value_backbone=True
                )

                log_probs = []
                entropies = []
                for idx_in_mb, s in enumerate(mb):
                    lp, ent = model.evaluate_b_matching_action(
                        masked_scores_b[idx_in_mb],
                        mask_b[idx_in_mb],
                        max_ports_b[idx_in_mb].long(),
                        s["action_seq"],
                        temperature=train_cfg.ppo_temperature,
                    )
                    n_act = max(len(s["action_seq"]), 1)
                    log_probs.append(lp / n_act)
                    entropies.append(ent / n_act)

                new_lp = torch.stack(log_probs)
                entropy = torch.stack(entropies).mean()
                old_lp = torch.tensor([s["old_log_prob"] for s in mb], device=device, dtype=torch.float32)
                adv_t = torch.tensor([s["norm_adv"] for s in mb], device=device, dtype=torch.float32)
                ret_t = torch.tensor([s["return"] for s in mb], device=device, dtype=torch.float32)

                ratio = torch.exp(torch.clamp(new_lp - old_lp, -10.0, 10.0))
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - train_cfg.ppo_clip, 1.0 + train_cfg.ppo_clip) * adv_t
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.smooth_l1_loss(values_b / iter_ret_scale, ret_t / iter_ret_scale)

                kl_loss = _edge_kl_loss(
                    raw_sym_b, model, ref_model, nt, nf, ef, mask_b, triu_mask
                )

                loss = (
                    policy_loss
                    + 0.5 * value_loss
                    - train_cfg.entropy_coef * entropy
                    + train_cfg.ppo_kl_coef * kl_loss
                )
                (loss / grad_accum).backward()
                if (mb_idx_num + 1) % grad_accum == 0 or (mb_idx_num + 1) == mb_count:
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()

                p_losses.append(float(policy_loss.item()))
                v_losses.append(float(value_loss.item()))
                kl_losses.append(float(kl_loss.item()))

        scheduler.step()
        history["episode_reward"].append(float(np.mean(ep_mean_rewards)))
        history["policy_loss"].append(float(np.mean(p_losses)))
        history["value_loss"].append(float(np.mean(v_losses)))
        history["kl_loss"].append(float(np.mean(kl_losses)))

        val_reward = _evaluate_greedy_policy_reward(model, sim_cfg, device, val_seeds)
        history["val_reward"].append(val_reward)
        if val_reward >= best_val_reward:
            best_val_reward = val_reward
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if (it + 1) % log_every == 0 or it == n_iters - 1:
            print(
                f"  PPO iter {it+1}/{n_iters} | ep_reward={history['episode_reward'][-1]:.2f} "
                f"| kl={history['kl_loss'][-1]:.4f} | val_reward={val_reward:.2f} (best={best_val_reward:.2f})",
                flush=True,
            )

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    if checkpoint_path:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save(best_state, checkpoint_path)

    return history


def _score_grpo_group_rollout(
    env: SatelliteNetworkEnv,
    model: SatelliteGraphTransformer,
    device: torch.device,
    snap: dict,
    cand_adjs: List[np.ndarray],
    horizon: int,
    gamma: float,
) -> np.ndarray:
    """Evaluate G candidate matchings via H-step deterministic-arrival common-random-number rollouts."""
    g_count = len(cand_adjs)
    returns = np.zeros(g_count, dtype=np.float64)
    cand_obs: List[Dict[str, np.ndarray]] = []
    cand_snaps: List[dict] = []
    model.eval()

    for adj_k in cand_adjs:
        env.restore_state(snap)
        obs_k, r0, _ = env.step_expected(adj_k)
        cand_obs.append(obs_k)
        cand_snaps.append(env.clone_state())
        returns[len(cand_obs) - 1] = r0

    thresh = float(model.stop_logit.item())
    for h in range(1, max(1, horizon)):
        scores_list: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, g_count, 2):
                chunk = cand_obs[start : start + 2]
                nt_c = torch.from_numpy(np.stack([o["node_types"] for o in chunk])).long().to(device)
                nf_c = torch.from_numpy(np.stack([o["node_features"] for o in chunk])).float().to(device)
                ef_c = torch.from_numpy(np.stack([o["edge_features"] for o in chunk])).float().to(device)
                mk_c = torch.from_numpy(np.stack([o["mask"] for o in chunk])).float().to(device)
                _, masked_c, _ = model(nt_c, nf_c, ef_c, mk_c)
                scores_list.append(masked_c.cpu().numpy())
        scores_all = np.concatenate(scores_list, axis=0)
        disc = gamma ** h
        for k in range(g_count):
            cand_adj = decode_greedy_b_matching(
                scores_all[k], cand_obs[k]["mask"], cand_obs[k]["max_ports"], threshold=thresh
            )
            env.restore_state(cand_snaps[k])
            obs_next, rh, _ = env.step_expected(cand_adj)
            returns[k] += disc * rh
            cand_obs[k] = obs_next
            cand_snaps[k] = env.clone_state()

    env.restore_state(snap)
    return returns


def finetune_grpo(
    model: SatelliteGraphTransformer,
    sim_cfg: SimConfig,
    train_cfg: TrainConfig,
    device: torch.device,
    checkpoint_path: str = "",
    val_seeds: Optional[List[int]] = None,
) -> Dict[str, List[float]]:
    """Stage 2b (Experimental): Critic-free Group Relative Policy Optimization (GRPO)."""
    model.to(device)
    ref_model: Optional[SatelliteGraphTransformer] = None
    if train_cfg.grpo_kl_coef > 0.0:
        ref_model = copy.deepcopy(model).to(device).eval()
        for param in ref_model.parameters():
            param.requires_grad_(False)

    actor_params = [p for n, p in model.named_parameters() if not n.startswith("value_head.")]
    n_iters = max(1, train_cfg.grpo_iters)
    optimizer = torch.optim.Adam(actor_params, lr=train_cfg.grpo_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_iters, eta_min=1e-6
    )
    env = SatelliteNetworkEnv(sim_cfg)

    if val_seeds is None:
        val_seeds = [train_cfg.seed + 5000 + i for i in range(4)]
    best_val_reward = _evaluate_greedy_policy_reward(model, sim_cfg, device, val_seeds)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    history: Dict[str, List[float]] = {
        "val_reward": [best_val_reward],
        "policy_loss": [],
        "kl_loss": [],
        "best_minus_greedy": [],
        "mean_group_std": [],
    }

    triu_mask = torch.triu(
        torch.ones((sim_cfg.num_nodes, sim_cfg.num_nodes), device=device, dtype=torch.bool),
        diagonal=1,
    ).unsqueeze(0)
    g_size = max(2, train_cfg.grpo_group_size)
    horizon = max(1, train_cfg.grpo_rollout_horizon)
    minibatch_states = max(1, train_cfg.grpo_minibatch_states)
    grad_accum = max(1, train_cfg.grpo_grad_accum)
    log_every = max(1, n_iters // 10)

    for it in range(n_iters):
        grpo_states: List[dict] = []
        bmg_list: List[float] = []
        std_list: List[float] = []
        n_pick = min(sim_cfg.episode_steps, max(1, train_cfg.grpo_states_per_episode))
        pick_steps = set(np.linspace(0, sim_cfg.episode_steps - 1, n_pick, dtype=int).tolist())

        model.eval()
        for b in range(max(1, train_cfg.grpo_episodes_per_iter)):
            ep_seed = train_cfg.seed + 2000 + it * max(1, train_cfg.grpo_episodes_per_iter) + b
            obs = env.reset(seed=ep_seed)
            for t_step in range(sim_cfg.episode_steps):
                with torch.no_grad():
                    nt, nf, ef, mask_t, max_ports_t = obs_to_tensors(obs, device)
                    _, masked_scores, _ = model(nt, nf, ef, mask_t)
                    greedy_adj = decode_greedy_b_matching(
                        masked_scores[0].cpu().numpy(),
                        obs["mask"],
                        obs["max_ports"],
                        threshold=float(model.stop_logit.item()),
                    )

                if t_step in pick_steps:
                    snap = env.clone_state()
                    cand_adjs: List[np.ndarray] = []
                    action_seqs: List[List[int]] = []
                    old_lps: List[float] = []
                    with torch.no_grad():
                        for k in range(g_size):
                            adj_k, seq_k, lp_k, _ = model.sample_b_matching_action(
                                masked_scores[0],
                                mask_t[0],
                                max_ports_t,
                                deterministic=(k == 0),
                                temperature=train_cfg.grpo_temperature,
                            )
                            cand_adjs.append(adj_k)
                            action_seqs.append(seq_k)
                            old_lps.append(float(lp_k.item()) / max(len(seq_k), 1))

                    returns = _score_grpo_group_rollout(
                        env, model, device, snap, cand_adjs, horizon, train_cfg.gamma
                    )
                    mu = float(np.mean(returns))
                    sd = float(np.std(returns))
                    bmg = float(np.max(returns) - returns[0])
                    bmg_list.append(bmg)
                    std_list.append(sd)
                    if sd > 1e-2:
                        grpo_states.append(
                            {
                                "obs": obs,
                                "action_seqs": action_seqs,
                                "old_lps": old_lps,
                                "group_advs": ((returns - mu) / (sd + 1e-6)).astype(np.float32),
                            }
                        )

                obs, _, done, _ = env.step(greedy_adj, strict=True)
                if done:
                    break

        p_losses: List[float] = []
        kl_losses: List[float] = []
        if grpo_states:
            model.train()
            rng = np.random.default_rng(train_cfg.seed + 900 + it)
            mb_count = (len(grpo_states) + minibatch_states - 1) // minibatch_states
            for _ in range(train_cfg.grpo_epochs):
                perm = rng.permutation(len(grpo_states))
                optimizer.zero_grad()
                for mb_idx_num, start in enumerate(range(0, len(perm), minibatch_states)):
                    mb_idx = perm[start : start + minibatch_states]
                    mb = [grpo_states[int(i)] for i in mb_idx]
                    nt, nf, ef, mask_b, max_ports_b, _, _ = _collate_batch(
                        [
                            {
                                "node_types": s["obs"]["node_types"],
                                "node_features": s["obs"]["node_features"],
                                "edge_features": s["obs"]["edge_features"],
                                "mask": s["obs"]["mask"],
                                "max_ports": s["obs"]["max_ports"],
                                "target_adj": s["obs"]["mask"],
                            }
                            for s in mb
                        ],
                        device,
                    )
                    raw_sym_b, masked_scores_b, _ = model(nt, nf, ef, mask_b)

                    surr_terms: List[torch.Tensor] = []
                    ent_terms: List[torch.Tensor] = []
                    for i_mb, s in enumerate(mb):
                        for k in range(g_size):
                            seq_k = s["action_seqs"][k]
                            lp_new, ent_k = model.evaluate_b_matching_action(
                                masked_scores_b[i_mb],
                                mask_b[i_mb],
                                max_ports_b[i_mb].long(),
                                seq_k,
                                temperature=train_cfg.grpo_temperature,
                            )
                            n_act = max(len(seq_k), 1)
                            lp_norm = lp_new / n_act
                            ratio = torch.exp(torch.clamp(lp_norm - s["old_lps"][k], -10.0, 10.0))
                            adv_k = float(s["group_advs"][k])
                            surr1 = ratio * adv_k
                            surr2 = (
                                torch.clamp(ratio, 1.0 - train_cfg.grpo_clip, 1.0 + train_cfg.grpo_clip)
                                * adv_k
                            )
                            surr_terms.append(-torch.min(surr1, surr2))
                            ent_terms.append(ent_k / n_act)

                    policy_loss = torch.stack(surr_terms).mean()
                    entropy = torch.stack(ent_terms).mean()
                    kl_loss = _edge_kl_loss(
                        raw_sym_b, model, ref_model, nt, nf, ef, mask_b, triu_mask
                    )
                    loss = (
                        policy_loss
                        - train_cfg.entropy_coef * entropy
                        + train_cfg.grpo_kl_coef * kl_loss
                    )
                    (loss / grad_accum).backward()
                    if (mb_idx_num + 1) % grad_accum == 0 or (mb_idx_num + 1) == mb_count:
                        nn.utils.clip_grad_norm_(actor_params, max_norm=1.0)
                        optimizer.step()
                        optimizer.zero_grad()

                    p_losses.append(float(policy_loss.item()))
                    kl_losses.append(float(kl_loss.item()))

        scheduler.step()
        val_reward = _evaluate_greedy_policy_reward(model, sim_cfg, device, val_seeds)
        history["policy_loss"].append(float(np.mean(p_losses)) if p_losses else 0.0)
        history["kl_loss"].append(float(np.mean(kl_losses)) if kl_losses else 0.0)
        history["best_minus_greedy"].append(float(np.mean(bmg_list)) if bmg_list else 0.0)
        history["mean_group_std"].append(float(np.mean(std_list)) if std_list else 0.0)
        history["val_reward"].append(val_reward)
        if val_reward >= best_val_reward:
            best_val_reward = val_reward
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if (it + 1) % log_every == 0 or it == n_iters - 1:
            print(
                f"  GRPO iter {it+1}/{n_iters} | states={len(grpo_states)} "
                f"| best-greedy={history['best_minus_greedy'][-1]:+.2f} "
                f"| kl={history['kl_loss'][-1]:.4f} | val_reward={val_reward:.2f} (best={best_val_reward:.2f})",
                flush=True,
            )

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    if checkpoint_path:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save(best_state, checkpoint_path)

    return history


def collect_q_critic_dataset(
    sim_cfg: SimConfig,
    v_model: SatelliteGraphTransformer,
    device: torch.device,
    train_cfg: TrainConfig,
    seed: int = 700,
) -> List[Dict[str, np.ndarray]]:
    """Collect contrastive per-state candidate topologies scored with 1-step Bellman Q-targets."""
    env = SatelliteNetworkEnv(sim_cfg)
    greedy_pol = GreedyCapacityPolicy()
    lookahead_pol = LookaheadHeuristicPolicy(sim_cfg)
    oracle_pol = ExactMILPOracle(sim_cfg, time_limit=0.15)
    rng = np.random.default_rng(seed)

    v_model.eval()
    q_dataset: List[Dict[str, np.ndarray]] = []

    for ep in range(train_cfg.q_episodes):
        obs = env.reset(seed=seed + ep)
        for step_idx in range(sim_cfg.episode_steps):
            with torch.no_grad():
                nt, nf, ef, mask_t, _ = obs_to_tensors(obs, device)
                _, masked_scores, _ = v_model(nt, nf, ef, mask_t)
                bc_scores = masked_scores[0].cpu().numpy()
            thresh = float(v_model.stop_logit.item())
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

            # Deduplicate identical candidate topologies within the same state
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

            # Evaluate V(next_obs_k) in one GPU batch
            is_last = step_idx == sim_cfg.episode_steps - 1
            if is_last:
                v_next = np.zeros(len(candidates), dtype=np.float32)
            else:
                with torch.no_grad():
                    nt_n = torch.from_numpy(np.stack([o["node_types"] for o in next_obs_list])).long().to(device)
                    nf_n = torch.from_numpy(np.stack([o["node_features"] for o in next_obs_list])).float().to(device)
                    ef_n = torch.from_numpy(np.stack([o["edge_features"] for o in next_obs_list])).float().to(device)
                    mk_n = torch.from_numpy(np.stack([o["mask"] for o in next_obs_list])).float().to(device)
                    _, _, v_next_t = v_model(nt_n, nf_n, ef_n, mk_n)
                    v_next = v_next_t.cpu().numpy()

            q_targets = np.array(
                [r_k + train_cfg.gamma * float(vn) for r_k, vn in zip(rewards_k, v_next)],
                dtype=np.float32,
            )

            q_dataset.append(
                {
                    "node_types": obs["node_types"].astype(np.int64),
                    "node_features": obs["node_features"].astype(np.float32),
                    "edge_features": obs["edge_features"].astype(np.float32),
                    "mask": mask_np.astype(np.float32),
                    "max_ports": ports_np.astype(np.int64),
                    "actions": np.stack(candidates).astype(np.float32),
                    "q_targets": q_targets,
                }
            )

            # Roll forward with the primary BC action (first candidate)
            obs, _, done, _ = env.step(candidates[0], strict=True)
            if done:
                break

    return q_dataset


def _eval_q_batch(
    q_model: GraphQCritic, states: List[Dict[str, np.ndarray]], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """Flatten a batch of state records (each with K_i candidate actions) into one Q-critic pass."""
    nt_list, nf_list, ef_list, mp_list, act_list, qt_list, counts = [], [], [], [], [], [], []
    for s in states:
        k = int(s["actions"].shape[0])
        counts.append(k)
        nt_list.append(np.repeat(s["node_types"][None, ...], k, axis=0))
        nf_list.append(np.repeat(s["node_features"][None, ...], k, axis=0))
        ef_list.append(np.repeat(s["edge_features"][None, ...], k, axis=0))
        mp_list.append(np.repeat(s["max_ports"][None, ...], k, axis=0))
        act_list.append(s["actions"])
        qt_list.append(s["q_targets"])

    nt_t = torch.from_numpy(np.concatenate(nt_list, axis=0)).long().to(device)
    nf_t = torch.from_numpy(np.concatenate(nf_list, axis=0)).float().to(device)
    ef_t = torch.from_numpy(np.concatenate(ef_list, axis=0)).float().to(device)
    mp_t = torch.from_numpy(np.concatenate(mp_list, axis=0)).float().to(device)
    act_t = torch.from_numpy(np.concatenate(act_list, axis=0)).float().to(device)
    qt_t = torch.from_numpy(np.concatenate(qt_list, axis=0)).float().to(device)

    q_pred = q_model(nt_t, nf_t, ef_t, act_t, mp_t)
    return q_pred, qt_t, counts


def train_q_critic(
    q_model: GraphQCritic,
    q_dataset: List[Dict[str, np.ndarray]],
    train_cfg: TrainConfig,
    device: torch.device,
    checkpoint_path: str = "",
) -> Dict[str, List[float]]:
    """Train contrastive GraphQCritic with value regression + per-state pairwise ranking loss."""
    q_model.to(device)
    rng = np.random.default_rng(train_cfg.seed + 77)
    n_states = len(q_dataset)
    val_split = max(1, int(0.1 * n_states))
    perm = rng.permutation(n_states)
    val_states = [q_dataset[i] for i in perm[:val_split]]
    train_states = [q_dataset[i] for i in perm[val_split:]] or val_states

    optimizer = torch.optim.AdamW(q_model.parameters(), lr=train_cfg.q_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, train_cfg.q_epochs)
    )
    states_per_batch = max(1, train_cfg.q_batch_size // 5)

    history: Dict[str, List[float]] = {"train_loss": [], "val_rmse": [], "val_rank_acc": []}
    best_rank_acc = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in q_model.state_dict().items()}

    for _ in range(train_cfg.q_epochs):
        q_model.train()
        order = rng.permutation(len(train_states))
        ep_losses: List[float] = []

        for start in range(0, len(order), states_per_batch):
            batch_s = [train_states[i] for i in order[start : start + states_per_batch]]
            q_pred, q_targ, counts = _eval_q_batch(q_model, batch_s, device)

            val_loss = F.smooth_l1_loss(q_pred / 100.0, q_targ / 100.0)
            rank_losses = []
            offset = 0
            for k in counts:
                qp = q_pred[offset : offset + k]
                qt = q_targ[offset : offset + k]
                offset += k
                if k < 2:
                    continue
                diff_t = qt.unsqueeze(1) - qt.unsqueeze(0)
                pair_mask = diff_t > 0.5
                if bool(pair_mask.any()):
                    diff_p = qp.unsqueeze(1) - qp.unsqueeze(0)
                    rank_losses.append(F.softplus(-diff_p[pair_mask] / 5.0).mean())

            rank_loss = (
                torch.stack(rank_losses).mean() if rank_losses else q_pred.sum() * 0.0
            )
            loss = val_loss + train_cfg.q_rank_weight * rank_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_model.parameters(), max_norm=1.0)
            optimizer.step()
            ep_losses.append(float(loss.item()))

        scheduler.step()

        q_model.eval()
        sq_err = 0.0
        n_items = 0
        correct_pairs = 0
        total_pairs = 0
        with torch.no_grad():
            for start in range(0, len(val_states), states_per_batch):
                batch_s = val_states[start : start + states_per_batch]
                q_pred, q_targ, counts = _eval_q_batch(q_model, batch_s, device)
                sq_err += float(((q_pred - q_targ) ** 2).sum().item())
                n_items += int(q_targ.numel())
                offset = 0
                for k in counts:
                    qp = q_pred[offset : offset + k]
                    qt = q_targ[offset : offset + k]
                    offset += k
                    if k < 2:
                        continue
                    diff_t = qt.unsqueeze(1) - qt.unsqueeze(0)
                    pair_mask = diff_t > 0.5
                    if bool(pair_mask.any()):
                        diff_p = qp.unsqueeze(1) - qp.unsqueeze(0)
                        correct_pairs += int((diff_p[pair_mask] > 0.0).sum().item())
                        total_pairs += int(pair_mask.sum().item())

        val_rmse = float(np.sqrt(sq_err / max(n_items, 1)))
        val_rank_acc = float(correct_pairs / max(total_pairs, 1))
        history["train_loss"].append(float(np.mean(ep_losses)) if ep_losses else 0.0)
        history["val_rmse"].append(val_rmse)
        history["val_rank_acc"].append(val_rank_acc)

        if val_rank_acc >= best_rank_acc:
            best_rank_acc = val_rank_acc
            best_state = {k: v.detach().cpu().clone() for k, v in q_model.state_dict().items()}

    q_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    if checkpoint_path:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save(best_state, checkpoint_path)

    return history


def finetune_q_awr(
    actor_model: SatelliteGraphTransformer,
    q_model: GraphQCritic,
    q_dataset: List[Dict[str, np.ndarray]],
    train_cfg: TrainConfig,
    device: torch.device,
    checkpoint_path: str = "",
    sim_cfg: Optional[SimConfig] = None,
) -> Dict[str, List[float]]:
    """Fine-tune actor via Q-guided Advantage-Weighted Regression (Q-AWR) anchored to BC."""
    actor_model.to(device)
    q_model.to(device)
    q_model.eval()

    # Precompute frozen Q-critic weights and initial BC anchor logits for each state
    enriched: List[dict] = []
    actor_model.eval()
    with torch.no_grad():
        for start in range(0, len(q_dataset), 8):
            chunk = q_dataset[start : start + 8]
            q_pred, _, counts = _eval_q_batch(q_model, chunk, device)
            nt_b = torch.from_numpy(np.stack([s["node_types"] for s in chunk])).long().to(device)
            nf_b = torch.from_numpy(np.stack([s["node_features"] for s in chunk])).float().to(device)
            ef_b = torch.from_numpy(np.stack([s["edge_features"] for s in chunk])).float().to(device)
            mk_b = torch.from_numpy(np.stack([s["mask"] for s in chunk])).float().to(device)
            bc_raw_b, _, _ = actor_model(nt_b, nf_b, ef_b, mk_b)

            offset = 0
            for idx, s in enumerate(chunk):
                k = counts[idx]
                qp = q_pred[offset : offset + k]
                offset += k
                adv = qp - qp.mean()
                weights = torch.softmax(adv / max(train_cfg.awr_beta, 1e-3), dim=0)
                enriched.append(
                    {
                        **s,
                        "awr_weights": weights.cpu().numpy(),
                        "bc_raw": bc_raw_b[idx].cpu().numpy(),
                    }
                )

    n_nodes = enriched[0]["mask"].shape[0]
    triu_mask = torch.triu(
        torch.ones((n_nodes, n_nodes), device=device, dtype=torch.bool), diagonal=1
    ).unsqueeze(0)

    optimizer = torch.optim.AdamW(actor_model.parameters(), lr=train_cfg.awr_lr, weight_decay=1e-4)
    val_seeds = [train_cfg.seed + 5000 + i for i in range(4)]
    best_val_reward = (
        _evaluate_greedy_policy_reward(actor_model, sim_cfg, device, val_seeds)
        if sim_cfg is not None
        else 0.0
    )
    best_state = {k: v.detach().cpu().clone() for k, v in actor_model.state_dict().items()}
    history: Dict[str, List[float]] = {"awr_loss": [], "val_reward": [best_val_reward]}

    rng = np.random.default_rng(train_cfg.seed + 99)
    batch_states = 4
    pos_w = torch.tensor([4.0], device=device, dtype=torch.float32)

    for _ in range(train_cfg.awr_epochs):
        actor_model.train()
        order = rng.permutation(len(enriched))
        ep_losses: List[float] = []

        for start in range(0, len(order), batch_states):
            batch = [enriched[i] for i in order[start : start + batch_states]]
            nt_b = torch.from_numpy(np.stack([s["node_types"] for s in batch])).long().to(device)
            nf_b = torch.from_numpy(np.stack([s["node_features"] for s in batch])).float().to(device)
            ef_b = torch.from_numpy(np.stack([s["edge_features"] for s in batch])).float().to(device)
            mk_b = torch.from_numpy(np.stack([s["mask"] for s in batch])).float().to(device)
            bc_b = torch.from_numpy(np.stack([s["bc_raw"] for s in batch])).float().to(device)

            raw_sym, _, _ = actor_model(nt_b, nf_b, ef_b, mk_b)
            valid = (mk_b > 0.5) & triu_mask
            if not bool(valid.any()):
                continue

            awr_terms = []
            for idx, s in enumerate(batch):
                v_i = valid[idx]
                if not bool(v_i.any()):
                    continue
                logits_i = (raw_sym[idx] - actor_model.stop_logit)[v_i]  # (E_i,)
                acts_i = torch.from_numpy(s["actions"]).float().to(device)[:, v_i]  # (K_i, E_i)
                w_i = torch.from_numpy(s["awr_weights"]).float().to(device)  # (K_i,)
                # Weighted soft target across candidate actions for this state
                soft_target = torch.matmul(w_i, acts_i).clamp(0.0, 1.0)
                awr_terms.append(
                    F.binary_cross_entropy_with_logits(logits_i, soft_target, pos_weight=pos_w)
                )

            awr_loss = torch.stack(awr_terms).mean()
            anchor_loss = F.mse_loss(raw_sym[valid], bc_b[valid])
            loss = awr_loss + 0.05 * anchor_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor_model.parameters(), max_norm=1.0)
            optimizer.step()
            ep_losses.append(float(loss.item()))

        history["awr_loss"].append(float(np.mean(ep_losses)) if ep_losses else 0.0)
        if sim_cfg is not None:
            val_r = _evaluate_greedy_policy_reward(actor_model, sim_cfg, device, val_seeds)
            history["val_reward"].append(val_r)
            if val_r >= best_val_reward:
                best_val_reward = val_r
                best_state = {
                    k: v.detach().cpu().clone() for k, v in actor_model.state_dict().items()
                }

    actor_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    if checkpoint_path:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save(best_state, checkpoint_path)

    return history


def train_imitation_streaming(
    model: SatelliteGraphTransformer,
    stream_buffer: StreamingOracleBuffer,
    val_data: List[Dict[str, np.ndarray]],
    val_seeds: List[int],
    sim_cfg: SimConfig,
    train_cfg: TrainConfig,
    device: torch.device,
    checkpoint_no_critic_path: str = "",
    checkpoint_with_v_path: str = "",
) -> Dict[str, List[float]]:
    """Train actor with streaming on-the-fly MILP episodes + DataParallel, then freeze & train V-critic."""
    import time

    model.to(device)
    dp_model = _maybe_dp(model, device, use_dp=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.bc_lr, weight_decay=1e-4)
    total_steps = max(1, train_cfg.bc_stream_steps)
    grad_accum = max(1, train_cfg.bc_grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, (total_steps + grad_accum - 1) // grad_accum)
    )

    n_nodes = sim_cfg.num_nodes
    triu_mask = torch.triu(
        torch.ones((n_nodes, n_nodes), device=device, dtype=torch.bool), diagonal=1
    ).unsqueeze(0)
    eye_mask = torch.eye(n_nodes, device=device).unsqueeze(0)

    eval_every = max(50, total_steps // 20)
    history: Dict[str, List[float]] = {"train_loss": [], "val_f1": [], "val_v_rmse": []}
    best_val_f1 = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    rng = np.random.default_rng(train_cfg.seed)
    t_start = time.perf_counter()
    running_losses: List[float] = []

    def _eval_val_f1() -> float:
        model.eval()
        tp = fp = fn = 0.0
        with torch.no_grad():
            for start in range(0, len(val_data), train_cfg.bc_batch_size):
                batch = [decompress_sample(s) for s in val_data[start : start + train_cfg.bc_batch_size]]
                nt, nf, ef, mask, _, target, _ = _collate_batch(batch, device)
                raw_sym, _, _ = dp_model(nt, nf, ef, mask)
                valid = (mask > 0.5) & triu_mask
                preds = ((raw_sym - model.stop_logit)[valid] > 0.0).float()
                labs = target[valid]
                tp += float((preds * labs).sum().item())
                fp += float((preds * (1.0 - labs)).sum().item())
                fn += float(((1.0 - preds) * labs).sum().item())
        return (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-8)

    optimizer.zero_grad()
    for step in range(1, total_steps + 1):
        if step % 2 == 0:
            stream_buffer.poll_and_refill()

        dp_model.train()
        batch = stream_buffer.sample_batch(train_cfg.bc_batch_size, rng)
        nt, nf, ef, mask, max_ports, target, _ = _collate_batch(batch, device)

        raw_sym, _, _ = dp_model(nt, nf, ef, mask)
        valid = (mask > 0.5) & triu_mask
        if bool(valid.any()):
            is_cold = (ef[:, :, :, 6].sum(dim=(1, 2)) < 0.5).float()
            sample_w = (1.0 + 1.5 * is_cold).view(-1, 1, 1).expand_as(raw_sym)
            logits = (raw_sym - model.stop_logit)[valid]
            labels = target[valid]
            weights = sample_w[valid]
            pos_w = torch.tensor([train_cfg.pos_weight], device=device, dtype=logits.dtype)
            bce = F.binary_cross_entropy_with_logits(
                logits, labels, weight=weights, pos_weight=pos_w
            )
            probs = torch.sigmoid(raw_sym - model.stop_logit) * mask * (1.0 - eye_mask)
            deg_loss = (F.relu(probs.sum(dim=-1) - max_ports) ** 2).mean()
            loss = bce + train_cfg.degree_reg_weight * deg_loss
            (loss / grad_accum).backward()
            running_losses.append(float(loss.item()))

        if step % grad_accum == 0 or step == total_steps:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

        if step % eval_every == 0 or step == total_steps:
            val_f1 = _eval_val_f1()
            mean_loss = float(np.mean(running_losses)) if running_losses else 0.0
            running_losses.clear()
            history["train_loss"].append(mean_loss)
            history["val_f1"].append(val_f1)
            if val_f1 >= best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            print(
                f"  BC step {step}/{total_steps} ({step/elapsed:.1f} steps/s) | "
                f"loss={mean_loss:.4f} | val_F1={val_f1:.4f} (best={best_val_f1:.4f}) | "
                f"stream_eps={stream_buffer.episodes_collected} buf={len(stream_buffer.buffer)}",
                flush=True,
            )

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Closed-loop stop_logit calibration on prepared val_seeds
    cal_seeds = val_seeds[: min(6, len(val_seeds))]
    best_thresh = float(model.stop_logit.item())
    best_cal_r = -1e9
    for cand in (-2.0, -1.5, -1.0, -0.5, 0.0):
        model.stop_logit.data.fill_(cand)
        r_cal = _evaluate_greedy_policy_reward(model, sim_cfg, device, cal_seeds)
        if r_cal > best_cal_r:
            best_cal_r = r_cal
            best_thresh = cand
    model.stop_logit.data.fill_(best_thresh)
    print(f"  Calibrated stop_logit={best_thresh:.1f} (val_reward={best_cal_r:.2f})", flush=True)

    no_critic_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if checkpoint_no_critic_path:
        os.makedirs(os.path.dirname(checkpoint_no_critic_path), exist_ok=True)
        torch.save(no_critic_state, checkpoint_no_critic_path)

    # Pre-train ONLY value_head on rolling MILP MC returns with frozen backbone
    opt_v = torch.optim.Adam(model.value_head.parameters(), lr=3e-3)
    v_steps = max(1, train_cfg.v_pretrain_steps)
    model.train()
    for step in range(1, v_steps + 1):
        if step % 10 == 0:
            stream_buffer.poll_and_refill()
        batch = stream_buffer.sample_batch(train_cfg.bc_batch_size, rng)
        nt, nf, ef, mask, _, _, mc_ret = _collate_batch(batch, device)
        _, _, vals = dp_model(nt, nf, ef, mask, detach_value_backbone=True)
        v_loss = F.smooth_l1_loss(vals / 100.0, mc_ret / 100.0)
        opt_v.zero_grad()
        v_loss.backward()
        nn.utils.clip_grad_norm_(model.value_head.parameters(), max_norm=1.0)
        opt_v.step()

    model.eval()
    v_sq_err = 0.0
    v_cnt = 0
    with torch.no_grad():
        for start in range(0, len(val_data), train_cfg.bc_batch_size):
            batch = [decompress_sample(s) for s in val_data[start : start + train_cfg.bc_batch_size]]
            nt, nf, ef, mask, _, _, mc_ret = _collate_batch(batch, device)
            _, _, vals = dp_model(nt, nf, ef, mask)
            v_sq_err += float(((vals - mc_ret) ** 2).sum().item())
            v_cnt += int(mc_ret.numel())
    val_v_rmse = float(np.sqrt(v_sq_err / max(v_cnt, 1)))
    history["val_v_rmse"].append(val_v_rmse)
    print(f"  Frozen-backbone MILP V-critic val RMSE={val_v_rmse:.2f}", flush=True)

    with_v_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if checkpoint_with_v_path:
        os.makedirs(os.path.dirname(checkpoint_with_v_path), exist_ok=True)
        torch.save(with_v_state, checkpoint_with_v_path)

    return history


def collect_q_critic_dataset_parallel(
    sim_cfg: SimConfig,
    v_model: SatelliteGraphTransformer,
    device: torch.device,
    train_cfg: TrainConfig,
    seed: int = 700,
    num_workers: int = 16,
) -> List[Dict[str, np.ndarray]]:
    """Roll out actor on GPU, then evaluate 7 contrastive candidates/step across parallel CPU workers."""
    from concurrent.futures import ProcessPoolExecutor

    env = SatelliteNetworkEnv(sim_cfg)
    v_model.eval()

    # Step 1: Roll out GPU actor to record per-episode score trajectories
    episode_specs: List[Tuple[SimConfig, int, List[Tuple[np.ndarray, float]], float]] = []
    for ep in range(train_cfg.q_episodes):
        ep_seed = seed + ep
        obs = env.reset(seed=ep_seed)
        step_scores: List[Tuple[np.ndarray, float]] = []
        for _ in range(sim_cfg.episode_steps):
            with torch.no_grad():
                nt, nf, ef, mask_t, _ = obs_to_tensors(obs, device)
                _, masked_scores, _ = v_model(nt, nf, ef, mask_t)
                bc_scores = masked_scores[0].cpu().numpy()
            thresh = float(v_model.stop_logit.item())
            step_scores.append((bc_scores, thresh))
            adj = decode_greedy_b_matching(bc_scores, obs["mask"], obs["max_ports"], threshold=thresh)
            obs, _, done, _ = env.step(adj, strict=True)
            if done:
                break
        episode_specs.append((sim_cfg, ep_seed, step_scores, train_cfg.gamma, train_cfg.milp_time_limit))

    # Step 2+3: Stream candidate-episode evaluation with bounded inflight futures so Stage 3a stays low-RAM
    from concurrent.futures import FIRST_COMPLETED, wait
    import multiprocessing as mp

    dp_v = _maybe_dp(v_model, device, use_dp=True)
    dp_v.eval()
    q_dataset: List[Dict[str, np.ndarray]] = []
    max_inflight = max(1, min(num_workers, 4))

    def _score_and_append(ep_recs: List[Dict[str, np.ndarray]]) -> None:
        with torch.no_grad():
            for rec in ep_recs:
                if bool(rec["is_last"]):
                    v_next = np.zeros(len(rec["rewards_k"]), dtype=np.float32)
                else:
                    nt_n = torch.from_numpy(rec["next_nt"]).long().to(device)
                    nf_n = torch.from_numpy(rec["next_nf"]).float().to(device)
                    ef_n = torch.from_numpy(rec["next_ef"].astype(np.float32)).float().to(device)
                    mk_n = torch.from_numpy(rec["next_mk"].astype(np.float32)).float().to(device)
                    v_chunks = []
                    for cs in range(0, nt_n.shape[0], 2):
                        ce = min(cs + 2, nt_n.shape[0])
                        _, _, v_c = dp_v(nt_n[cs:ce], nf_n[cs:ce], ef_n[cs:ce], mk_n[cs:ce])
                        v_chunks.append(v_c)
                    v_next = torch.cat(v_chunks, dim=0).cpu().numpy()

                q_targets = (rec["rewards_k"] + train_cfg.gamma * v_next).astype(np.float32)
                q_dataset.append(
                    {
                        "node_types": rec["node_types"],
                        "node_features": rec["node_features"],
                        "edge_features": rec["edge_features"],
                        "mask": rec["mask"],
                        "max_ports": rec["max_ports"],
                        "actions": rec["actions"],
                        "q_targets": q_targets,
                    }
                )

    spec_iter = iter(episode_specs)
    with ProcessPoolExecutor(max_workers=max_inflight, mp_context=mp.get_context("spawn")) as pool:
        inflight = set()
        for _ in range(max_inflight):
            spec = next(spec_iter, None)
            if spec is None:
                break
            inflight.add(pool.submit(_worker_q_episode_candidates, spec))

        while inflight:
            done_futs, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            for fut in done_futs:
                ep_recs = fut.result()
                _score_and_append(ep_recs)
                del ep_recs
                spec = next(spec_iter, None)
                if spec is not None:
                    inflight.add(pool.submit(_worker_q_episode_candidates, spec))

    return q_dataset


def _eval_q_batch_dp(
    q_module: nn.Module, states: List[Dict[str, np.ndarray]], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """Flatten compressed/uncompressed state records into one batched GraphQCritic forward pass."""
    nt_list, nf_list, ef_list, mp_list, act_list, qt_list, counts = [], [], [], [], [], [], []
    for s in states:
        k = int(s["actions"].shape[0])
        counts.append(k)
        nt_list.append(np.repeat(s["node_types"].astype(np.int64)[None, ...], k, axis=0))
        nf_list.append(np.repeat(s["node_features"].astype(np.float32)[None, ...], k, axis=0))
        ef_list.append(np.repeat(s["edge_features"].astype(np.float32)[None, ...], k, axis=0))
        mp_list.append(np.repeat(s["max_ports"].astype(np.float32)[None, ...], k, axis=0))
        act_list.append(s["actions"].astype(np.float32))
        qt_list.append(s["q_targets"].astype(np.float32))

    nt_t = torch.from_numpy(np.concatenate(nt_list, axis=0)).long().to(device)
    nf_t = torch.from_numpy(np.concatenate(nf_list, axis=0)).float().to(device)
    ef_t = torch.from_numpy(np.concatenate(ef_list, axis=0)).float().to(device)
    mp_t = torch.from_numpy(np.concatenate(mp_list, axis=0)).float().to(device)
    act_t = torch.from_numpy(np.concatenate(act_list, axis=0)).float().to(device)
    qt_t = torch.from_numpy(np.concatenate(qt_list, axis=0)).float().to(device)

    q_pred = q_module(nt_t, nf_t, ef_t, act_t, mp_t)
    return q_pred, qt_t, counts


def train_q_critic_steps(
    q_model: GraphQCritic,
    q_dataset: List[Dict[str, np.ndarray]],
    train_cfg: TrainConfig,
    device: torch.device,
    checkpoint_path: str = "",
) -> Dict[str, List[float]]:
    """Step-based DataParallel training for GraphQCritic on large contrastive datasets."""
    q_model.to(device)
    dp_q = _maybe_dp(q_model, device, use_dp=True)

    rng = np.random.default_rng(train_cfg.seed + 77)
    n_states = len(q_dataset)
    val_split = max(1, int(0.1 * n_states))
    perm = rng.permutation(n_states)
    val_states = [q_dataset[i] for i in perm[:val_split]]
    train_states = [q_dataset[i] for i in perm[val_split:]] or val_states

    total_steps = max(1, train_cfg.q_train_steps)
    optimizer = torch.optim.AdamW(q_model.parameters(), lr=train_cfg.q_lr, weight_decay=1e-4)
    grad_accum = max(1, train_cfg.q_grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, (total_steps + grad_accum - 1) // grad_accum)
    )
    states_per_batch = max(1, train_cfg.q_states_per_batch)
    eval_every = max(50, total_steps // 15)

    history: Dict[str, List[float]] = {"train_loss": [], "val_rmse": [], "val_rank_acc": []}
    best_rank_acc = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in q_model.state_dict().items()}
    run_losses: List[float] = []

    optimizer.zero_grad()
    for step in range(1, total_steps + 1):
        dp_q.train()
        idx = rng.integers(0, len(train_states), size=states_per_batch)
        batch_s = [train_states[int(i)] for i in idx]
        q_pred, q_targ, counts = _eval_q_batch_dp(dp_q, batch_s, device)

        val_loss = F.smooth_l1_loss(q_pred / 100.0, q_targ / 100.0)
        rank_losses = []
        offset = 0
        for k in counts:
            qp = q_pred[offset : offset + k]
            qt = q_targ[offset : offset + k]
            offset += k
            if k < 2:
                continue
            diff_t = qt.unsqueeze(1) - qt.unsqueeze(0)
            pair_mask = diff_t > 0.5
            if bool(pair_mask.any()):
                diff_p = qp.unsqueeze(1) - qp.unsqueeze(0)
                rank_losses.append(F.softplus(-diff_p[pair_mask] / 5.0).mean())
        rank_loss = torch.stack(rank_losses).mean() if rank_losses else q_pred.sum() * 0.0
        loss = val_loss + train_cfg.q_rank_weight * rank_loss

        (loss / grad_accum).backward()
        run_losses.append(float(loss.item()))
        if step % grad_accum == 0 or step == total_steps:
            nn.utils.clip_grad_norm_(q_model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

        if step % eval_every == 0 or step == total_steps:
            dp_q.eval()
            sq_err = 0.0
            n_items = correct_pairs = total_pairs = 0
            with torch.no_grad():
                for start in range(0, len(val_states), states_per_batch):
                    batch_v = val_states[start : start + states_per_batch]
                    q_pred_v, q_targ_v, cnt_v = _eval_q_batch_dp(dp_q, batch_v, device)
                    sq_err += float(((q_pred_v - q_targ_v) ** 2).sum().item())
                    n_items += int(q_targ_v.numel())
                    off = 0
                    for k in cnt_v:
                        qp = q_pred_v[off : off + k]
                        qt = q_targ_v[off : off + k]
                        off += k
                        if k < 2:
                            continue
                        dm = (qt.unsqueeze(1) - qt.unsqueeze(0)) > 0.5
                        if bool(dm.any()):
                            dp_diff = qp.unsqueeze(1) - qp.unsqueeze(0)
                            correct_pairs += int((dp_diff[dm] > 0.0).sum().item())
                            total_pairs += int(dm.sum().item())
            val_rmse = float(np.sqrt(sq_err / max(n_items, 1)))
            val_rank_acc = float(correct_pairs / max(total_pairs, 1))
            m_loss = float(np.mean(run_losses)) if run_losses else 0.0
            run_losses.clear()
            history["train_loss"].append(m_loss)
            history["val_rmse"].append(val_rmse)
            history["val_rank_acc"].append(val_rank_acc)
            if val_rank_acc >= best_rank_acc:
                best_rank_acc = val_rank_acc
                best_state = {k: v.detach().cpu().clone() for k, v in q_model.state_dict().items()}
            print(
                f"  Q-Critic step {step}/{total_steps} | loss={m_loss:.4f} | "
                f"val_RMSE={val_rmse:.2f} | rank_acc={val_rank_acc*100:.1f}% (best={best_rank_acc*100:.1f}%)",
                flush=True,
            )

    q_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    if checkpoint_path:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save(best_state, checkpoint_path)
    return history


def finetune_q_awr_steps(
    actor_model: SatelliteGraphTransformer,
    q_model: GraphQCritic,
    q_dataset: List[Dict[str, np.ndarray]],
    sim_cfg: SimConfig,
    train_cfg: TrainConfig,
    device: torch.device,
    checkpoint_path: str = "",
    val_seeds: Optional[List[int]] = None,
) -> Dict[str, List[float]]:
    """Step-based DataParallel Q-AWR fine-tuning."""
    actor_model.to(device)
    q_model.to(device)
    dp_actor = _maybe_dp(actor_model, device, use_dp=True)
    dp_q = _maybe_dp(q_model, device, use_dp=True)
    dp_q.eval()
    dp_actor.eval()

    enriched: List[dict] = []
    with torch.no_grad():
        for start in range(0, len(q_dataset), 2):
            chunk = q_dataset[start : start + 2]
            q_pred, _, counts = _eval_q_batch_dp(dp_q, chunk, device)
            nt_b = torch.from_numpy(np.stack([s["node_types"].astype(np.int64) for s in chunk])).long().to(device)
            nf_b = torch.from_numpy(np.stack([s["node_features"].astype(np.float32) for s in chunk])).float().to(device)
            ef_b = torch.from_numpy(np.stack([s["edge_features"].astype(np.float32) for s in chunk])).float().to(device)
            mk_b = torch.from_numpy(np.stack([s["mask"].astype(np.float32) for s in chunk])).float().to(device)
            bc_raw_b, _, _ = dp_actor(nt_b, nf_b, ef_b, mk_b)

            offset = 0
            for idx, s in enumerate(chunk):
                k = counts[idx]
                qp = q_pred[offset : offset + k]
                offset += k
                adv = qp - qp.mean()
                weights = torch.softmax(adv / max(train_cfg.awr_beta, 1e-3), dim=0)
                enriched.append(
                    {
                        **s,
                        "awr_weights": weights.cpu().numpy(),
                        "bc_raw": bc_raw_b[idx].cpu().numpy().astype(np.float16),
                    }
                )

    n_nodes = sim_cfg.num_nodes
    triu_mask = torch.triu(
        torch.ones((n_nodes, n_nodes), device=device, dtype=torch.bool), diagonal=1
    ).unsqueeze(0)

    if val_seeds is None:
        val_seeds = [train_cfg.seed + 5000 + i for i in range(6)]

    total_steps = max(1, train_cfg.awr_train_steps)
    optimizer = torch.optim.AdamW(actor_model.parameters(), lr=train_cfg.awr_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    best_val_reward = _evaluate_greedy_policy_reward(actor_model, sim_cfg, device, val_seeds)
    best_state = {k: v.detach().cpu().clone() for k, v in actor_model.state_dict().items()}
    history: Dict[str, List[float]] = {"awr_loss": [], "val_reward": [best_val_reward]}

    rng = np.random.default_rng(train_cfg.seed + 99)
    batch_states = 4
    pos_w = torch.tensor([4.0], device=device, dtype=torch.float32)
    eval_every = max(50, total_steps // 10)
    run_losses: List[float] = []

    for step in range(1, total_steps + 1):
        dp_actor.train()
        idx = rng.integers(0, len(enriched), size=batch_states)
        batch = [enriched[int(i)] for i in idx]
        nt_b = torch.from_numpy(np.stack([s["node_types"].astype(np.int64) for s in batch])).long().to(device)
        nf_b = torch.from_numpy(np.stack([s["node_features"].astype(np.float32) for s in batch])).float().to(device)
        ef_b = torch.from_numpy(np.stack([s["edge_features"].astype(np.float32) for s in batch])).float().to(device)
        mk_b = torch.from_numpy(np.stack([s["mask"].astype(np.float32) for s in batch])).float().to(device)
        bc_b = torch.from_numpy(np.stack([s["bc_raw"].astype(np.float32) for s in batch])).float().to(device)

        raw_sym, _, _ = dp_actor(nt_b, nf_b, ef_b, mk_b)
        valid = (mk_b > 0.5) & triu_mask
        if bool(valid.any()):
            awr_terms = []
            for b_i, s in enumerate(batch):
                v_i = valid[b_i]
                if not bool(v_i.any()):
                    continue
                logits_i = (raw_sym[b_i] - actor_model.stop_logit)[v_i]
                acts_i = torch.from_numpy(s["actions"].astype(np.float32)).to(device)[:, v_i]
                w_i = torch.from_numpy(s["awr_weights"]).float().to(device)
                soft_target = torch.matmul(w_i, acts_i).clamp(0.0, 1.0)
                awr_terms.append(
                    F.binary_cross_entropy_with_logits(logits_i, soft_target, pos_weight=pos_w)
                )
            loss = torch.stack(awr_terms).mean() + 0.05 * F.mse_loss(raw_sym[valid], bc_b[valid])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor_model.parameters(), max_norm=1.0)
            optimizer.step()
            run_losses.append(float(loss.item()))
        scheduler.step()

        if step % eval_every == 0 or step == total_steps:
            val_r = _evaluate_greedy_policy_reward(actor_model, sim_cfg, device, val_seeds)
            m_loss = float(np.mean(run_losses)) if run_losses else 0.0
            run_losses.clear()
            history["awr_loss"].append(m_loss)
            history["val_reward"].append(val_r)
            if val_r >= best_val_reward:
                best_val_reward = val_r
                best_state = {k: v.detach().cpu().clone() for k, v in actor_model.state_dict().items()}
            print(
                f"  Q-AWR step {step}/{total_steps} | loss={m_loss:.4f} | "
                f"val_reward={val_r:.2f} (best={best_val_reward:.2f})",
                flush=True,
            )

    actor_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    if checkpoint_path:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save(best_state, checkpoint_path)
    return history
