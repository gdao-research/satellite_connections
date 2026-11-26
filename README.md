# Temporospatial Satellite-Ground-Mobile Connection Scheduler

A PyTorch prototype and benchmark suite for scheduling directional links across moving LEO satellites, fixed ground gateways, and mobile aircraft/ships—modeled after **Temporospatial SDN** (Aalyria Spacetime / Google Loon) using a **Bidirectional Edge-Biased Graph Transformer** and heterogeneous **$b$-matching**.

## Architecture

- **`satconn/env.py`**: 3D ECEF kinematics (Walker-Delta LEO satellites, ground stations, great-circle moving aircraft/ships, drifting weather storm cells), exact Earth-occlusion & elevation-angle feasibility masks, lookahead remaining-visibility computation, PAT switching penalties, and multi-hop latency-aware flow routing.
- **`satconn/model.py`**: Permutation-equivariant Bidirectional Edge-Biased Graph Transformer (`node_features` + symmetric `edge_features` bias across layers) producing a symmetric masked pairwise attention score matrix + scalar Critic value head, plus an exact-log-prob sequential $b$-matching sampler for PPO.
- **`satconn/decoders.py`**: Mutual Row `top-k`, Greedy $b$-matching, and Exact MILP $b$-matching decoders.
- **`satconn/baselines.py`**: `GreedyCapacityPolicy`, `LookaheadHeuristicPolicy`, and `ExactMILPOracle` (joint L1 link selection + L3 multi-hop flow optimization solved via `scipy.optimize.milp` / HiGHS).
- **`satconn/train.py`**: Two-stage training: Stage 1 MILP Imitation Learning (`BCEWithLogitsLoss` + soft degree regularizer) followed by Stage 2 clipped PPO fine-tuning.
- **`satconn/evaluate.py` & `scripts/run_benchmark.py`**: Held-out evaluation across all 6 policies, scalability timing, JSON metrics export, and comparison charts.

## Quick Start

Run tests:
```bash
/home/giangdao/anaconda3/envs/sam3/bin/python -m pytest -v tests/test_satconn.py
```

Run fast smoke benchmark:
```bash
/home/giangdao/anaconda3/envs/sam3/bin/python scripts/run_benchmark.py --quick
```

Run full benchmark (Stage 1 BC + Stage 2 PPO + 6-policy evaluation + plots):
```bash
/home/giangdao/anaconda3/envs/sam3/bin/python scripts/run_benchmark.py
```
