"""Unit and integration tests for the temporospatial satellite connection scheduler."""

import numpy as np
import torch

from satconn.baselines import ExactMILPOracle, GreedyCapacityPolicy
from satconn.config import ModelConfig, SimConfig, TrainConfig
from satconn.decoders import (
    count_constraint_violations,
    decode_exact_b_matching,
    decode_greedy_b_matching,
    decode_row_topk,
)
from satconn.env import SatelliteNetworkEnv
from satconn.evaluate import QCriticRerankPolicy, TransformerPolicyWrapper, evaluate_policy
from satconn.model import GraphQCritic, SatelliteGraphTransformer
from satconn.train import (
    collect_oracle_dataset,
    collect_q_critic_dataset,
    finetune_ppo,
    finetune_q_awr,
    obs_to_tensors,
    train_imitation,
    train_q_critic,
)


def test_earth_occlusion_and_elevation() -> None:
    """Antipodal satellites must be occluded; intra-plane neighbors visible; low-elevation ground blocked."""
    cfg = SimConfig()
    env = SatelliteNetworkEnv(cfg)
    env.reset(seed=0)
    _, _, dist_km, mask, _ = env.compute_positions_and_mask(0)

    # Satellites 0 and 5 are opposite (180 deg apart) in plane 0 (sats_per_plane=10)
    assert not mask[0, 5], "Antipodal satellites in same plane should be Earth-occluded"
    # Adjacent satellites 0 and 1 in plane 0 (36 deg apart) should have a valid ISL
    assert mask[0, 1], f"Adjacent intra-plane satellites should be visible (dist={dist_km[0,1]:.1f} km)"

    # Surface nodes must never link directly to each other (Ground<->Mobile, Ground<->Ground, Mobile<->Mobile)
    ns = cfg.num_sats
    assert not np.any(mask[ns:, ns:]), "Surface nodes cannot connect directly without a satellite"

    # Ground/mobile links that ARE active must respect max_access_range_km
    surf_sat_dist = dist_km[ns:, :ns]
    assert np.all(surf_sat_dist[mask[ns:, :ns]] <= cfg.max_access_range_km + 1e-6)


def test_lookahead_matches_future_mask() -> None:
    """remaining_visibility must match exact fraction of consecutive future visible steps."""
    cfg = SimConfig(lookahead_steps=6)
    env = SatelliteNetworkEnv(cfg)
    obs = env.reset(seed=7)
    rem_vis = obs["remaining_visibility"]

    expected = np.zeros_like(rem_vis)
    still = obs["mask"] > 0.5
    for h in range(1, cfg.lookahead_steps + 1):
        _, _, _, f_mask, _ = env.compute_positions_and_mask(h)
        still = still & f_mask
        expected += still.astype(np.float64)
    expected /= cfg.lookahead_steps

    assert np.allclose(rem_vis, expected, atol=1e-6)


def test_decoders_respect_constraints_and_mutual_topk_gap() -> None:
    """All decoders must respect constraints, and b-matching must beat mutual row top-k on asymmetric collisions."""
    # Construct a 5-node case where nodes 0,1,2,3 all rank node 4 highest,
    # while node 4 has max_ports=1 and prefers node 0.
    # Mutual top-k leaves nodes 1,2,3 unmatched if they waste their single port on node 4!
    n = 5
    mask = np.ones((n, n), dtype=np.float32) - np.eye(n, dtype=np.float32)
    max_ports = np.array([1, 1, 1, 1, 1], dtype=np.int64)
    scores = np.array(
        [
            [0.0, 2.0, 2.0, 2.0, 10.0],
            [2.0, 0.0, 8.0, 2.0, 9.0],
            [2.0, 8.0, 0.0, 2.0, 9.0],
            [2.0, 2.0, 2.0, 0.0, 9.0],
            [10.0, 1.0, 1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )

    adj_topk = decode_row_topk(scores, mask, max_ports, threshold=0.0, require_mutual=True)
    adj_greedy = decode_greedy_b_matching(scores, mask, max_ports, threshold=0.0)
    adj_exact = decode_exact_b_matching(scores, mask, max_ports, threshold=0.0)

    for adj in (adj_topk, adj_greedy, adj_exact):
        viol, detail = count_constraint_violations(adj, mask, max_ports)
        assert viol == 0, f"Constraint violation: {detail}"

    w_topk = float(np.sum(np.triu(adj_topk * scores, k=1)))
    w_greedy = float(np.sum(np.triu(adj_greedy * scores, k=1)))
    w_exact = float(np.sum(np.triu(adj_exact * scores, k=1)))

    # Mutual top-k only gets edge (0,4)=10 because 1,2,3 waste their port on 4;
    # b-matching also pairs (1,2)=8 for total weight 18!
    assert w_topk == 10.0
    assert w_greedy > w_topk
    assert w_exact >= w_greedy


def test_milp_oracle_feasibility_and_beats_greedy() -> None:
    """ExactMILPOracle produces zero constraint violations and outperforms GreedyCapacity."""
    cfg = SimConfig(episode_steps=10)
    oracle = ExactMILPOracle(cfg)
    greedy = GreedyCapacityPolicy()

    r_oracle, r_greedy = [], []
    for ep in range(2):
        env_o = SatelliteNetworkEnv(cfg)
        env_g = SatelliteNetworkEnv(cfg)
        obs_o = env_o.reset(seed=50 + ep)
        obs_g = env_g.reset(seed=50 + ep)
        for _ in range(cfg.episode_steps):
            ao = oracle.select_action(obs_o)
            ag = greedy.select_action(obs_g)
            obs_o, ro, _, info_o = env_o.step(ao, strict=True)
            obs_g, rg, _, info_g = env_g.step(ag, strict=True)
            assert info_o["constraint_violations"] == 0
            assert info_g["constraint_violations"] == 0
            r_oracle.append(ro)
            r_greedy.append(rg)

    assert np.mean(r_oracle) > np.mean(r_greedy)


def test_transformer_permutation_equivariance() -> None:
    """Permuting node indices must permute the output connection score matrix identically."""
    torch.manual_seed(0)
    cfg = SimConfig(num_planes=2, sats_per_plane=4, num_ground=3, num_mobile=4)
    env = SatelliteNetworkEnv(cfg)
    obs = env.reset(seed=11)

    model = SatelliteGraphTransformer(ModelConfig(d_model=64, d_edge=16, n_heads=4, n_layers=2))
    model.eval()

    nt, nf, ef, mask_t, _ = obs_to_tensors(obs, torch.device("cpu"))
    with torch.no_grad():
        raw_sym, _, val = model(nt, nf, ef, mask_t)

    n = cfg.num_nodes
    perm = torch.randperm(n)
    nt_p = nt[:, perm]
    nf_p = nf[:, perm, :]
    ef_p = ef[:, perm, :, :][:, :, perm, :]
    mask_p = mask_t[:, perm, :][:, :, perm]

    with torch.no_grad():
        raw_sym_p, _, val_p = model(nt_p, nf_p, ef_p, mask_p)

    expected = raw_sym[:, perm, :][:, :, perm]
    assert torch.allclose(raw_sym_p, expected, atol=1e-4)
    assert torch.allclose(val_p, val, atol=1e-4)
    # Also verify exact output symmetry
    assert torch.allclose(raw_sym, raw_sym.transpose(1, 2), atol=1e-5)


def test_sequential_b_matching_logprob_and_grad() -> None:
    """Sequential sampler and evaluator must match log-probs and propagate finite gradients."""
    torch.manual_seed(1)
    cfg = SimConfig(num_planes=2, sats_per_plane=4, num_ground=3, num_mobile=4)
    env = SatelliteNetworkEnv(cfg)
    obs = env.reset(seed=19)

    model = SatelliteGraphTransformer(ModelConfig(d_model=64, d_edge=16, n_heads=4, n_layers=2))
    nt, nf, ef, mask_t, max_ports_t = obs_to_tensors(obs, torch.device("cpu"))

    _, masked_scores, val = model(nt, nf, ef, mask_t)
    adj, act_seq, lp_sample, ent_sample = model.sample_b_matching_action(
        masked_scores[0], mask_t[0], max_ports_t, deterministic=False
    )

    viol, detail = count_constraint_violations(adj, obs["mask"], obs["max_ports"])
    assert viol == 0, f"Sampled invalid b-matching: {detail}"

    lp_eval, ent_eval = model.evaluate_b_matching_action(
        masked_scores[0], mask_t[0], max_ports_t, act_seq
    )
    assert torch.allclose(lp_sample, lp_eval, atol=1e-5)
    assert torch.allclose(ent_sample, ent_eval, atol=1e-5)

    loss = -lp_eval + 0.1 * (val ** 2).mean()
    loss.backward()
    grad_norms = [
        p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None
    ]
    assert len(grad_norms) > 0
    assert all(np.isfinite(g) for g in grad_norms)
    assert sum(grad_norms) > 0.0


def test_smoke_train_and_eval() -> None:
    """End-to-end smoke test: 2 BC episodes -> BC train -> PPO finetune -> evaluate."""
    sim_cfg = SimConfig(
        num_planes=2,
        sats_per_plane=5,
        num_ground=3,
        num_mobile=4,
        episode_steps=8,
        lookahead_steps=4,
    )
    model_cfg = ModelConfig(d_model=64, d_edge=16, n_heads=4, n_layers=2)
    train_cfg = TrainConfig(
        bc_episodes=2,
        bc_epochs=2,
        bc_batch_size=4,
        rl_episodes=4,
        ppo_epochs=2,
        eval_episodes=1,
    )

    device = torch.device("cpu")
    dataset = collect_oracle_dataset(sim_cfg, num_episodes=train_cfg.bc_episodes, seed=42)
    assert len(dataset) >= 2 * 8

    model = SatelliteGraphTransformer(model_cfg).to(device)
    bc_hist = train_imitation(model, dataset, train_cfg, device)
    assert len(bc_hist["train_loss"]) == 2
    assert np.isfinite(bc_hist["train_loss"][-1])

    ppo_hist = finetune_ppo(model, sim_cfg, train_cfg, device)
    assert len(ppo_hist["episode_reward"]) >= 1
    assert all(np.isfinite(v) for v in ppo_hist["val_reward"])

    pol = TransformerPolicyWrapper(model, device, "greedy_b_matching", "TF-Smoke")
    metrics = evaluate_policy(pol, sim_cfg, num_episodes=1, base_seed=1234)
    assert metrics["constraint_violations"] == 0
    assert np.isfinite(metrics["delivered_gbps"])


def test_evaluate_candidate_action_does_not_mutate_env() -> None:
    """evaluate_candidate_action must leave simulator state untouched and return valid next_obs."""
    cfg = SimConfig(num_planes=2, sats_per_plane=4, num_ground=3, num_mobile=4, episode_steps=10)
    env = SatelliteNetworkEnv(cfg)
    obs_before = env.reset(seed=21)
    t_before = env.t
    q_before = env.queues_gb.copy()
    prev_before = env.prev_adj.copy()

    adj = GreedyCapacityPolicy().select_action(obs_before)
    rew, next_obs = env.evaluate_candidate_action(adj)

    assert np.isfinite(rew)
    assert env.t == t_before
    assert np.allclose(env.queues_gb, q_before)
    assert np.allclose(env.prev_adj, prev_before)
    obs_after = env.get_observation()
    assert np.allclose(obs_after["node_features"], obs_before["node_features"])
    assert np.allclose(obs_after["edge_features"], obs_before["edge_features"])
    assert next_obs["edge_features"].shape == obs_before["edge_features"].shape
    assert np.allclose(next_obs["prev_adj"], adj)


def test_q_critic_permutation_invariance() -> None:
    """Permuting node indices must yield the exact same scalar Q(s, A) value."""
    torch.manual_seed(3)
    cfg = SimConfig(num_planes=2, sats_per_plane=4, num_ground=3, num_mobile=4)
    env = SatelliteNetworkEnv(cfg)
    obs = env.reset(seed=25)
    adj = GreedyCapacityPolicy().select_action(obs)

    q_model = GraphQCritic(ModelConfig(d_model=64, d_edge=16, n_heads=4, n_layers=2))
    q_model.eval()
    nt, nf, ef, _, max_ports_t = obs_to_tensors(obs, torch.device("cpu"))
    act_t = torch.from_numpy(adj).float().unsqueeze(0)
    mp_f = max_ports_t.float().unsqueeze(0)

    with torch.no_grad():
        q_orig = q_model(nt, nf, ef, act_t, mp_f)

    perm = torch.randperm(cfg.num_nodes)
    with torch.no_grad():
        q_perm = q_model(
            nt[:, perm],
            nf[:, perm, :],
            ef[:, perm, :, :][:, :, perm, :],
            act_t[:, perm, :][:, :, perm],
            mp_f[:, perm],
        )

    assert torch.allclose(q_orig, q_perm, atol=1e-4)


def test_smoke_pretrained_v_and_q_critic() -> None:
    """End-to-end CPU smoke test for MILP V-pretrain, warm-up PPO, GraphQCritic, Best-of-K, and Q-AWR."""
    sim_cfg = SimConfig(
        num_planes=2,
        sats_per_plane=5,
        num_ground=3,
        num_mobile=4,
        episode_steps=6,
        lookahead_steps=3,
    )
    model_cfg = ModelConfig(d_model=64, d_edge=16, n_heads=4, n_layers=2)
    train_cfg = TrainConfig(
        bc_episodes=2,
        bc_epochs=2,
        bc_batch_size=4,
        critic_warmup_episodes=1,
        critic_warmup_epochs=2,
        rl_episodes=4,
        ppo_epochs=2,
        q_episodes=2,
        q_epochs=2,
        q_batch_size=8,
        q_best_of_k=4,
        awr_epochs=2,
        eval_episodes=1,
    )

    device = torch.device("cpu")
    dataset = collect_oracle_dataset(sim_cfg, num_episodes=train_cfg.bc_episodes, seed=42)
    assert "mc_return" in dataset[0]

    bc_model = SatelliteGraphTransformer(model_cfg).to(device)
    bc_hist = train_imitation(model=bc_model, dataset=dataset, train_cfg=train_cfg, device=device, sim_cfg=sim_cfg)
    assert np.isfinite(bc_hist["val_v_rmse"][-1])

    ppo_hist = finetune_ppo(bc_model, sim_cfg, train_cfg, device)
    assert np.isfinite(ppo_hist["critic_rmse_after"][0])

    q_ds = collect_q_critic_dataset(sim_cfg, bc_model, device, train_cfg, seed=700)
    assert len(q_ds) >= 6

    q_model = GraphQCritic(model_cfg).to(device)
    q_hist = train_q_critic(q_model, q_ds, train_cfg, device)
    assert np.isfinite(q_hist["val_rank_acc"][-1])

    rerank_pol = QCriticRerankPolicy(bc_model, q_model, device, num_candidates=4)
    m_rerank = evaluate_policy(rerank_pol, sim_cfg, num_episodes=1, base_seed=1234)
    assert m_rerank["constraint_violations"] == 0
    assert np.isfinite(m_rerank["delivered_gbps"])

    awr_hist = finetune_q_awr(bc_model, q_model, q_ds, train_cfg, device, sim_cfg=sim_cfg)
    assert np.isfinite(awr_hist["awr_loss"][-1])


def test_vectorized_b_matching_matches_loop() -> None:
    """Vectorized evaluate_b_matching_action must match step-by-step Categorical loop within 1e-5."""
    torch.manual_seed(7)
    cfg = SimConfig(num_planes=2, sats_per_plane=4, num_ground=3, num_mobile=4)
    env = SatelliteNetworkEnv(cfg)
    obs = env.reset(seed=31)
    model = SatelliteGraphTransformer(ModelConfig(d_model=64, d_edge=16, n_heads=4, n_layers=2))

    nt, nf, ef, mask_t, max_ports_t = obs_to_tensors(obs, torch.device("cpu"))
    _, masked_scores, _ = model(nt, nf, ef, mask_t)
    sym = masked_scores[0]
    _, act_seq, lp_vec, ent_vec = model.sample_b_matching_action(
        sym, mask_t[0], max_ports_t, deterministic=False
    )

    # Reference step-by-step Categorical loop
    iu, ju = model._upper_feasible_edges(mask_t[0])
    m_edges = int(iu.numel())
    all_logits = torch.cat([sym[iu, ju], model.stop_logit.view(1)], dim=0)
    deg = torch.zeros(cfg.num_nodes, dtype=torch.long)
    chosen = torch.zeros(m_edges, dtype=torch.bool)
    lp_ref = sym.sum() * 0.0
    ent_ref = sym.sum() * 0.0
    for act in act_seq:
        valid = (~chosen) & (deg[iu] < max_ports_t[iu]) & (deg[ju] < max_ports_t[ju])
        if not bool(valid.any()):
            break
        sm = torch.cat([valid, torch.ones(1, dtype=torch.bool)], dim=0)
        dist = torch.distributions.Categorical(logits=all_logits.masked_fill(~sm, -1e9))
        lp_ref = lp_ref + dist.log_prob(torch.tensor(act))
        ent_ref = ent_ref + dist.entropy()
        if act == m_edges:
            break
        chosen[act] = True
        deg[iu[act]] += 1
        deg[ju[act]] += 1

    assert torch.allclose(lp_vec, lp_ref, atol=1e-5)
    assert torch.allclose(ent_vec, ent_ref, atol=1e-5)


def test_streaming_buffer_and_prepared_datasets(tmp_path) -> None:
    """Prepared val/test cache and StreamingOracleBuffer must produce valid decompressed batches."""
    from satconn.data import StreamingOracleBuffer, prepare_val_and_test_datasets

    cfg = SimConfig(
        num_planes=2,
        sats_per_plane=4,
        num_ground=3,
        num_mobile=4,
        episode_steps=5,
        lookahead_steps=3,
    )
    data_dir = str(tmp_path / "prep")
    prep1 = prepare_val_and_test_datasets(
        cfg, val_episodes=2, test_episodes=2, data_dir=data_dir, num_workers=2
    )
    assert not prep1["from_cache"]
    assert len(prep1["val_data"]) >= 10
    assert len(prep1["test_baselines"]) == 3

    prep2 = prepare_val_and_test_datasets(
        cfg, val_episodes=2, test_episodes=2, data_dir=data_dir, num_workers=2
    )
    assert prep2["from_cache"]

    rng = np.random.default_rng(0)
    with StreamingOracleBuffer(cfg, capacity=50, num_workers=2, seed=10) as buf:
        buf.prefill(2)
        assert len(buf.buffer) >= 10
        buf.poll_and_refill()
        batch = buf.sample_batch(4, rng)
        assert len(batch) == 4
        assert batch[0]["edge_features"].dtype == np.float32
        assert batch[0]["edge_features"].shape == (cfg.num_nodes, cfg.num_nodes, 10)
        assert np.isfinite(batch[0]["mc_return"])
