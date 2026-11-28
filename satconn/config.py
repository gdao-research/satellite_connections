"""Configuration dataclasses and scaled experiment presets."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class SimConfig:
    """Physics, constellation, traffic, and reward parameters."""

    # Constellation & nodes
    num_planes: int = 4
    sats_per_plane: int = 10
    altitude_km: float = 1100.0
    inclination_deg: float = 53.0
    num_ground: int = 6
    num_mobile: int = 8

    # Heterogeneous port limits
    sat_ports: int = 4
    ground_ports: int = 2
    mobile_ports: int = 1

    # Kinematics & visibility
    earth_radius_km: float = 6371.0
    slot_duration_sec: float = 15.0
    episode_steps: int = 40
    lookahead_steps: int = 8
    max_isl_range_km: float = 6000.0
    max_access_range_km: float = 3400.0
    min_elevation_deg: float = 10.0
    min_isl_grazing_alt_km: float = 80.0

    # Channel & PAT churn
    base_isl_capacity_gbps: float = 15.0
    base_access_capacity_gbps: float = 10.0
    pat_penalty: float = 0.25
    num_storms: int = 3
    storm_radius_km: float = 1200.0

    # Traffic & queues
    mean_arrival_gbps: float = 4.0
    burst_prob: float = 0.2
    burst_multiplier: float = 2.5
    max_queue_gb: float = 150.0

    # Reward weights
    w_throughput: float = 1.0
    w_latency: float = 0.01
    w_drop: float = 0.5
    w_churn: float = 0.15
    w_visibility: float = 0.05

    @property
    def num_sats(self) -> int:
        return self.num_planes * self.sats_per_plane

    @property
    def num_nodes(self) -> int:
        return self.num_sats + self.num_ground + self.num_mobile


@dataclass
class ModelConfig:
    """Architecture hyperparameters for the Edge-Biased Graph Transformer and GraphQCritic."""

    d_model: int = 128
    d_edge: int = 32
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1
    q_d_model: Optional[int] = None
    q_n_layers: Optional[int] = None
    feature_encoding: str = "raw"  # "raw" or "plr_lff"
    fourier_k_scalar: int = 8
    fourier_k_spatial: int = 16
    fourier_sigma: float = 0.5
    use_rope: bool = False
    rope_coord_dim: int = 6
    rope_base: float = 10.0
    gradient_checkpointing: bool = False


@dataclass
class TrainConfig:
    """Two-stage, streaming, and Q-critic training and evaluation settings."""

    bc_episodes: int = 20
    bc_epochs: int = 25
    bc_lr: float = 1e-3
    bc_batch_size: int = 16
    bc_grad_accum: int = 2
    pos_weight: float = 6.5
    degree_reg_weight: float = 0.02
    bc_value_weight: float = 0.25

    critic_warmup_episodes: int = 6
    critic_warmup_epochs: int = 15
    critic_warmup_lr: float = 3e-3

    rl_episodes: int = 16
    rl_lr: float = 5e-5
    rl_critic_lr: float = 5e-4
    ppo_epochs: int = 3
    ppo_clip: float = 0.15
    ppo_batch_episodes: int = 4
    ppo_minibatch_steps: int = 8
    ppo_grad_accum: int = 1
    ppo_kl_coef: float = 0.0
    ppo_temperature: float = 1.0
    gamma: float = 0.95
    gae_lambda: float = 0.95
    entropy_coef: float = 0.005

    grpo_iters: int = 20
    grpo_episodes_per_iter: int = 2
    grpo_states_per_episode: int = 12
    grpo_group_size: int = 6
    grpo_rollout_horizon: int = 3
    grpo_epochs: int = 3
    grpo_lr: float = 8e-6
    grpo_clip: float = 0.1
    grpo_kl_coef: float = 1.0
    grpo_temperature: float = 0.45
    grpo_minibatch_states: int = 2
    grpo_grad_accum: int = 2

    q_episodes: int = 10
    q_epochs: int = 25
    q_lr: float = 1e-3
    q_batch_size: int = 32
    q_states_per_batch: int = 2
    q_grad_accum: int = 1
    q_rank_weight: float = 0.5
    q_best_of_k: int = 12
    awr_epochs: int = 15
    awr_lr: float = 3e-4
    awr_beta: float = 3.0

    # Streaming & scaled-run parameters
    num_workers: int = 16
    bc_stream_steps: int = 20000
    bc_buffer_capacity: int = 16000
    bc_initial_episodes: int = 48
    val_episodes: int = 24
    v_pretrain_steps: int = 3000
    q_train_steps: int = 10000
    awr_train_steps: int = 3000
    milp_time_limit: float = 0.35

    eval_episodes: int = 8
    seed: int = 42


def scaled_sim_config() -> SimConfig:
    """Return the scaled 128-node (96 LEO + 12 ground + 20 mobile) configuration."""
    return SimConfig(
        num_planes=8,
        sats_per_plane=12,
        altitude_km=1050.0,
        inclination_deg=53.0,
        num_ground=12,
        num_mobile=20,
        sat_ports=4,
        ground_ports=3,
        mobile_ports=1,
        max_isl_range_km=4600.0,
        max_access_range_km=2900.0,
        min_elevation_deg=10.0,
        base_isl_capacity_gbps=15.0,
        base_access_capacity_gbps=10.0,
        num_storms=5,
        mean_arrival_gbps=4.0,
        episode_steps=40,
    )


def scaled_model_config() -> ModelConfig:
    """Return the scaled ~5.58M-param Actor + ~2.8M-param GraphQCritic configuration."""
    return ModelConfig(
        d_model=256,
        d_edge=64,
        n_heads=8,
        n_layers=6,
        dropout=0.1,
        q_d_model=192,
        q_n_layers=4,
    )


def scaled_train_config() -> TrainConfig:
    """Return the scaled single-GPU streaming & prepared-eval training configuration."""
    return TrainConfig(
        bc_batch_size=8,
        bc_lr=6e-4,
        pos_weight=6.5,
        degree_reg_weight=0.02,
        critic_warmup_episodes=24,
        critic_warmup_epochs=20,
        critic_warmup_lr=2e-3,
        rl_episodes=160,
        rl_lr=4e-5,
        rl_critic_lr=4e-4,
        ppo_epochs=4,
        ppo_clip=0.15,
        entropy_coef=0.005,
        q_episodes=100,
        q_epochs=30,
        q_lr=6e-4,
        q_batch_size=16,
        q_rank_weight=0.5,
        q_best_of_k=12,
        awr_epochs=20,
        awr_lr=2e-4,
        awr_beta=3.0,
        num_workers=16,
        bc_stream_steps=12000,
        bc_buffer_capacity=16000,
        bc_initial_episodes=48,
        val_episodes=24,
        v_pretrain_steps=2000,
        q_train_steps=6000,
        awr_train_steps=2500,
        eval_episodes=40,
        seed=42,
    )


def n256_sim_config() -> SimConfig:
    """Return congested 256-node (96 LEO + 16 ground + 144 mobile) configuration."""
    return SimConfig(
        num_planes=8,
        sats_per_plane=12,
        altitude_km=1050.0,
        inclination_deg=53.0,
        num_ground=16,
        num_mobile=144,
        sat_ports=4,
        ground_ports=3,
        mobile_ports=1,
        max_isl_range_km=4600.0,
        max_access_range_km=2900.0,
        min_elevation_deg=10.0,
        base_isl_capacity_gbps=15.0,
        base_access_capacity_gbps=10.0,
        num_storms=5,
        mean_arrival_gbps=2.0,
        episode_steps=40,
    )


def n256_balanced_sim_config() -> SimConfig:
    """Return Option A balanced high-coverage 256-node (128 LEO + 24 ground + 104 mobile) config."""
    return SimConfig(
        num_planes=8,
        sats_per_plane=16,
        altitude_km=1050.0,
        inclination_deg=53.0,
        num_ground=24,
        num_mobile=104,
        sat_ports=4,
        ground_ports=3,
        mobile_ports=1,
        max_isl_range_km=4600.0,
        max_access_range_km=2900.0,
        min_elevation_deg=10.0,
        base_isl_capacity_gbps=15.0,
        base_access_capacity_gbps=10.0,
        num_storms=5,
        mean_arrival_gbps=2.5,
        episode_steps=40,
    )


def n256_model_config(feature_encoding: str = "raw", use_rope: bool = False) -> ModelConfig:
    """Return gradient-checkpointed 256-node Actor + GraphQCritic configuration."""
    return ModelConfig(
        d_model=256,
        d_edge=64,
        n_heads=8,
        n_layers=6,
        dropout=0.1,
        q_d_model=192,
        q_n_layers=4,
        feature_encoding=feature_encoding,
        fourier_k_scalar=8,
        fourier_k_spatial=16,
        fourier_sigma=0.5,
        use_rope=use_rope,
        rope_coord_dim=6,
        rope_base=10.0,
        gradient_checkpointing=True,
    )


def n256_large_model_config(feature_encoding: str = "raw", use_rope: bool = False) -> ModelConfig:
    """Return ~16.6M-param Large Actor + ~4.9M-param GraphQCritic config for 8 GiB GPUs."""
    return ModelConfig(
        d_model=384,
        d_edge=96,
        n_heads=12,
        n_layers=8,
        dropout=0.1,
        q_d_model=240,
        q_n_layers=5,
        feature_encoding=feature_encoding,
        fourier_k_scalar=8,
        fourier_k_spatial=16,
        fourier_sigma=0.5,
        use_rope=use_rope,
        rope_coord_dim=6,
        rope_base=10.0,
        gradient_checkpointing=True,
    )


def n256_large_train_config() -> TrainConfig:
    """Return Large N=256 training config with reduced micro-batches and higher grad accumulation."""
    return TrainConfig(
        bc_batch_size=2,
        bc_grad_accum=4,
        bc_lr=4e-4,
        pos_weight=6.5,
        degree_reg_weight=0.02,
        critic_warmup_episodes=16,
        critic_warmup_epochs=60,
        critic_warmup_lr=2e-3,
        rl_episodes=120,
        rl_lr=8e-6,
        rl_critic_lr=3e-4,
        ppo_epochs=2,
        ppo_clip=0.1,
        ppo_batch_episodes=8,
        ppo_minibatch_steps=2,
        ppo_grad_accum=4,
        ppo_kl_coef=0.8,
        ppo_temperature=0.4,
        entropy_coef=0.001,
        grpo_iters=20,
        grpo_episodes_per_iter=2,
        grpo_states_per_episode=12,
        grpo_group_size=6,
        grpo_rollout_horizon=3,
        grpo_epochs=3,
        grpo_lr=6e-6,
        grpo_clip=0.1,
        grpo_kl_coef=1.0,
        grpo_temperature=0.45,
        grpo_minibatch_states=1,
        grpo_grad_accum=4,
        q_episodes=50,
        q_epochs=30,
        q_lr=4e-4,
        q_batch_size=8,
        q_states_per_batch=1,
        q_grad_accum=4,
        q_rank_weight=0.5,
        q_best_of_k=12,
        awr_epochs=15,
        awr_lr=2e-4,
        awr_beta=3.0,
        num_workers=6,
        bc_stream_steps=12000,
        bc_buffer_capacity=5000,
        bc_initial_episodes=48,
        val_episodes=12,
        v_pretrain_steps=2000,
        q_train_steps=5000,
        awr_train_steps=1500,
        milp_time_limit=0.8,
        eval_episodes=20,
        seed=42,
    )


def n256_train_config() -> TrainConfig:
    """Return 256-node training hyperparameters sized for single-8GB-GPU execution."""
    return TrainConfig(
        bc_batch_size=4,
        bc_grad_accum=2,
        bc_lr=6e-4,
        pos_weight=6.5,
        degree_reg_weight=0.02,
        critic_warmup_episodes=16,
        critic_warmup_epochs=60,
        critic_warmup_lr=2e-3,
        rl_episodes=120,
        rl_lr=1.0e-5,
        rl_critic_lr=3e-4,
        ppo_epochs=2,
        ppo_clip=0.1,
        ppo_batch_episodes=8,
        ppo_minibatch_steps=4,
        ppo_grad_accum=2,
        ppo_kl_coef=0.8,
        ppo_temperature=0.4,
        entropy_coef=0.001,
        q_episodes=30,
        q_epochs=30,
        q_lr=6e-4,
        q_batch_size=8,
        q_states_per_batch=1,
        q_grad_accum=2,
        q_rank_weight=0.5,
        q_best_of_k=12,
        awr_epochs=15,
        awr_lr=2e-4,
        awr_beta=3.0,
        num_workers=8,
        bc_stream_steps=4000,
        bc_buffer_capacity=6000,
        bc_initial_episodes=24,
        val_episodes=12,
        v_pretrain_steps=1000,
        q_train_steps=2500,
        awr_train_steps=1500,
        milp_time_limit=0.8,
        eval_episodes=20,
        seed=42,
    )
