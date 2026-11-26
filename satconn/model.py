"""Permutation-equivariant Bidirectional Edge-Biased Graph Transformer and b-matching policy."""

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from satconn.config import ModelConfig


class EdgeBiasedTransformerBlock(nn.Module):
    """Pre-LN bidirectional multi-head attention with learned edge bias and symmetric edge updates."""

    def __init__(self, d_model: int, d_edge: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.d_edge = d_edge
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.edge_bias = nn.Linear(d_edge, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

        # Symmetric edge residual update conditioned on updated node embeddings
        self.edge_norm = nn.LayerNorm(d_edge)
        self.edge_mlp = nn.Sequential(
            nn.Linear(d_edge + 2 * d_model, d_edge * 2),
            nn.GELU(),
            nn.Linear(d_edge * 2, d_edge),
        )

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            h: Node tokens (B, N, d_model)
            z: Symmetric edge features (B, N, N, d_edge)
        """
        bsz, n, _ = h.shape
        x = self.norm1(h)
        qkv = self.qkv(x).view(bsz, n, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # (B, N, H, D_h)
        q = q.transpose(1, 2)  # (B, H, N, D_h)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)
        bias = self.edge_bias(z).permute(0, 3, 1, 2)  # (B, H, N, N)
        attn = F.softmax(logits + bias, dim=-1)
        attn = self.drop(attn)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n, self.d_model)
        h = h + self.drop(self.out_proj(out))
        h = h + self.ffn(self.norm2(h))

        # Strictly symmetric pairwise node summary: (h_i + h_j) and |h_i - h_j|
        h_sum = h.unsqueeze(2) + h.unsqueeze(1)  # (B, N, N, d_model)
        h_diff = torch.abs(h.unsqueeze(2) - h.unsqueeze(1))
        z_in = self.edge_norm(z)
        z_delta = self.edge_mlp(torch.cat([z_in, h_sum, h_diff], dim=-1))
        z = z + 0.5 * (z_delta + z_delta.transpose(1, 2))
        return h, z


class SatelliteGraphTransformer(nn.Module):
    """Node-as-token Graph Transformer producing masked symmetric connection scores and state values."""

    def __init__(
        self,
        cfg: ModelConfig,
        node_feat_dim: int = 10,
        edge_feat_dim: int = 10,
        num_node_types: int = 3,
    ):
        super().__init__()
        self.cfg = cfg

        self.node_type_emb = nn.Embedding(num_node_types, cfg.d_model)
        self.node_proj = nn.Sequential(
            nn.Linear(node_feat_dim, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_feat_dim, cfg.d_edge),
            nn.GELU(),
            nn.Linear(cfg.d_edge, cfg.d_edge),
        )

        self.blocks = nn.ModuleList(
            [
                EdgeBiasedTransformerBlock(
                    d_model=cfg.d_model,
                    d_edge=cfg.d_edge,
                    n_heads=cfg.n_heads,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)

        # Pairwise connection scoring head
        self.q_out = nn.Linear(cfg.d_model, cfg.d_model)
        self.k_out = nn.Linear(cfg.d_model, cfg.d_model)
        self.edge_score_head = nn.Sequential(
            nn.Linear(cfg.d_edge, cfg.d_edge),
            nn.GELU(),
            nn.Linear(cfg.d_edge, 1),
        )
        self.stop_logit = nn.Parameter(torch.zeros(1))

        # Critic value head (global mean + max pooling)
        self.value_head = nn.Sequential(
            nn.Linear(2 * cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, 1),
        )

    def forward(
        self,
        node_types: torch.Tensor,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        detach_value_backbone: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute symmetric pairwise connection logits and scalar state value.

        Args:
            node_types: (B, N) long
            node_features: (B, N, F_n) float
            edge_features: (B, N, N, F_e) float
            mask: Optional (B, N, N) float/bool feasibility mask

        Returns:
            raw_sym_scores: (B, N, N) unmasked symmetric logits (for BCE loss / diagnostics)
            masked_scores: (B, N, N) logits with infeasible entries set to -1e9
            values: (B,) state value predictions
        """
        # Symmetrize incoming edge features defensively to guarantee exact symmetry
        z = self.edge_proj(edge_features)
        z = 0.5 * (z + z.transpose(1, 2))
        h = self.node_type_emb(node_types) + self.node_proj(node_features)

        for block in self.blocks:
            h, z = block(h, z)

        h = self.final_norm(h)

        q = self.q_out(h)
        k = self.k_out(h)
        attn_score = torch.matmul(q, k.transpose(-2, -1)) / (self.cfg.d_model ** 0.5)
        edge_bias = self.edge_score_head(z).squeeze(-1)
        raw_scores = attn_score + edge_bias
        raw_sym = 0.5 * (raw_scores + raw_scores.transpose(1, 2))

        if mask is not None:
            m_bool = mask > 0.5
            # Zero diagonal always
            diag = torch.eye(m_bool.shape[-1], device=m_bool.device, dtype=torch.bool).unsqueeze(0)
            m_bool = m_bool & ~diag
            masked_scores = raw_sym.masked_fill(~m_bool, -1e9)
        else:
            masked_scores = raw_sym

        h_v = h.detach() if detach_value_backbone else h
        mean_pool = h_v.mean(dim=1)
        max_pool = h_v.max(dim=1).values
        values = self.value_head(torch.cat([mean_pool, max_pool], dim=-1)).squeeze(-1)
        return raw_sym, masked_scores, values

    def _upper_feasible_edges(
        self, mask_2d: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract upper-triangular feasible edge indices (iu, ju)."""
        n = mask_2d.shape[0]
        triu = torch.triu(torch.ones((n, n), device=mask_2d.device, dtype=torch.bool), diagonal=1)
        feasible = (mask_2d > 0.5) & triu
        iu, ju = torch.where(feasible)
        return iu, ju

    def sample_b_matching_action(
        self,
        sym_scores_2d: torch.Tensor,
        mask_2d: torch.Tensor,
        max_ports: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, List[int], torch.Tensor, torch.Tensor]:
        """Sequentially sample a valid b-matching on CPU and compute exact vectorized log_prob/entropy."""
        n = sym_scores_2d.shape[0]
        iu, ju = self._upper_feasible_edges(mask_2d)
        m_edges = int(iu.numel())

        adj = np.zeros((n, n), dtype=np.float32)
        if m_edges == 0:
            zero = sym_scores_2d.sum() * 0.0
            return adj, [0], zero, zero

        iu_np = iu.detach().cpu().numpy()
        ju_np = ju.detach().cpu().numpy()
        caps_np = max_ports.detach().cpu().numpy().astype(np.int64)
        edge_logits_cpu = sym_scores_2d[iu, ju].detach().cpu()
        stop_cpu = self.stop_logit.detach().cpu().view(1)
        all_logits_cpu = torch.cat([edge_logits_cpu, stop_cpu], dim=0)

        deg = np.zeros(n, dtype=np.int64)
        chosen = np.zeros(m_edges, dtype=bool)
        action_seq: List[int] = []
        max_steps = int(caps_np.sum() // 2) + 1

        for _ in range(max_steps):
            valid_edges = (~chosen) & (deg[iu_np] < caps_np[iu_np]) & (deg[ju_np] < caps_np[ju_np])
            if not bool(valid_edges.any()):
                break
            step_mask = np.append(valid_edges, True)
            step_mask_t = torch.from_numpy(step_mask)
            masked = all_logits_cpu.masked_fill(~step_mask_t, -1e9)
            if deterministic:
                act = int(torch.argmax(masked).item())
            else:
                act = int(Categorical(logits=masked).sample().item())

            action_seq.append(act)
            if act == m_edges:
                break
            chosen[act] = True
            u = int(iu_np[act])
            v = int(ju_np[act])
            deg[u] += 1
            deg[v] += 1
            adj[u, v] = 1.0
            adj[v, u] = 1.0

        total_log_prob, total_entropy = self.evaluate_b_matching_action(
            sym_scores_2d, mask_2d, max_ports, action_seq
        )
        return adj, action_seq, total_log_prob, total_entropy

    def evaluate_b_matching_action(
        self,
        sym_scores_2d: torch.Tensor,
        mask_2d: torch.Tensor,
        max_ports: torch.Tensor,
        action_seq: List[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorized exact log_prob and entropy evaluation of a recorded b-matching action_seq."""
        device = sym_scores_2d.device
        n = sym_scores_2d.shape[0]
        iu, ju = self._upper_feasible_edges(mask_2d)
        m_edges = int(iu.numel())

        if m_edges == 0 or len(action_seq) == 0:
            zero = sym_scores_2d.sum() * 0.0
            return zero, zero

        iu_np = iu.detach().cpu().numpy()
        ju_np = ju.detach().cpu().numpy()
        caps_np = max_ports.detach().cpu().numpy().astype(np.int64)

        deg = np.zeros(n, dtype=np.int64)
        chosen = np.zeros(m_edges, dtype=bool)
        step_masks_list = []
        valid_acts: List[int] = []

        for act in action_seq:
            valid_edges = (~chosen) & (deg[iu_np] < caps_np[iu_np]) & (deg[ju_np] < caps_np[ju_np])
            if not bool(valid_edges.any()):
                break
            step_masks_list.append(np.append(valid_edges, True))
            valid_acts.append(act)
            if act == m_edges:
                break
            chosen[act] = True
            u = int(iu_np[act])
            v = int(ju_np[act])
            deg[u] += 1
            deg[v] += 1

        if not valid_acts:
            zero = sym_scores_2d.sum() * 0.0
            return zero, zero

        step_masks_t = torch.from_numpy(np.stack(step_masks_list)).to(device=device, dtype=torch.bool)
        acts_t = torch.tensor(valid_acts, dtype=torch.long, device=device)

        edge_logits = sym_scores_2d[iu, ju]
        all_logits = torch.cat([edge_logits, self.stop_logit.view(1)], dim=0)  # (E+1,)
        masked_all = all_logits.unsqueeze(0).masked_fill(~step_masks_t, -1e9)  # (T_act, E+1)

        log_probs_all = F.log_softmax(masked_all, dim=-1)
        probs_all = log_probs_all.exp()

        total_log_prob = log_probs_all.gather(1, acts_t.unsqueeze(1)).sum()
        ent_terms = -(probs_all * log_probs_all).masked_fill(~step_masks_t, 0.0)
        total_entropy = ent_terms.sum()
        return total_log_prob, total_entropy


class GraphQCritic(nn.Module):
    """Permutation-invariant Graph Transformer Q(s, A) critic conditioned on candidate adjacency."""

    def __init__(
        self,
        cfg: ModelConfig,
        node_feat_dim: int = 10,
        edge_feat_dim: int = 10,
        num_node_types: int = 3,
    ):
        super().__init__()
        d_model = cfg.q_d_model if cfg.q_d_model is not None else min(cfg.d_model, 96)
        d_edge = cfg.d_edge
        n_layers = cfg.q_n_layers if cfg.q_n_layers is not None else min(cfg.n_layers, 3)

        self.node_type_emb = nn.Embedding(num_node_types, d_model)
        # +1 continuous feature: candidate degree utilization deg_i / max_ports_i
        self.node_proj = nn.Sequential(
            nn.Linear(node_feat_dim + 1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # +1 edge feature: binary candidate selection action_adj[i, j]
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_feat_dim + 1, d_edge),
            nn.GELU(),
            nn.Linear(d_edge, d_edge),
        )

        self.blocks = nn.ModuleList(
            [
                EdgeBiasedTransformerBlock(
                    d_model=d_model,
                    d_edge=d_edge,
                    n_heads=cfg.n_heads,
                    dropout=cfg.dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.q_head = nn.Sequential(
            nn.Linear(2 * d_model + d_edge, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        node_types: torch.Tensor,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        action_adj: torch.Tensor,
        max_ports: torch.Tensor,
    ) -> torch.Tensor:
        """Estimate scalar Q(s, A) for batched candidate topologies.

        Args:
            node_types: (B, N) long
            node_features: (B, N, F_n) float
            edge_features: (B, N, N, F_e) float
            action_adj: (B, N, N) float binary candidate adjacency
            max_ports: (B, N) float port capacities
        """
        sym_act = 0.5 * (action_adj + action_adj.transpose(1, 2))
        deg_util = sym_act.sum(dim=-1) / max_ports.clamp(min=1.0)
        nf_in = torch.cat([node_features, deg_util.unsqueeze(-1)], dim=-1)
        ef_in = torch.cat([edge_features, sym_act.unsqueeze(-1)], dim=-1)

        z = self.edge_proj(ef_in)
        z = 0.5 * (z + z.transpose(1, 2))
        h = self.node_type_emb(node_types) + self.node_proj(nf_in)

        for block in self.blocks:
            h, z = block(h, z)

        h = self.final_norm(h)
        mean_pool = h.mean(dim=1)
        max_pool = h.max(dim=1).values

        # Masked mean over active candidate edges
        act_mask = sym_act.unsqueeze(-1)
        act_count = act_mask.sum(dim=(1, 2)).clamp(min=1.0)
        edge_pool = (z * act_mask).sum(dim=(1, 2)) / act_count

        q_val = self.q_head(torch.cat([mean_pool, max_pool, edge_pool], dim=-1)).squeeze(-1)
        return q_val
