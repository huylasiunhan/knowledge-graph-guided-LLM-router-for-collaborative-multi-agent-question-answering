# -*- coding: utf-8 -*-
"""
InductiveRouterGNN (Paper Upgrade — Method 2):
Query-Conditioned Capability-Aware Heterogeneous Router for Zero-Gradient Agent Onboarding.

Key design principles:
  1. Backbone-agnostic agent features: removes backbone ID memorization by encoding each
     agent through (a) its empirical F1 performance profile on a small anchor/probe set
     D_probe via Query-to-Probe Cross-Attention, and (b) its role/strategy embedding.
  2. Anti-memorization regularization during training:
       - Automatic Leave-One-Out (LOO) probe masking if the training question is in D_probe
       - Probe subsampling (probe_dropout) for robustness to variable probe set sizes M
       - Score jitter (score_noise_std) to prevent memorizing exact probe score vectors
  3. Zero-gradient onboarding: any unseen agent only needs its M-dimensional probe F1
     vector appended to the probe score table to be routed in a single forward pass.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv, Linear

from agentrouter_train.config import extract_role_id, normalize_name
from agentrouter_train.inference.prompts import qid_md5
from agentrouter_train.models.router_gnn import RouterGNN


class ProbeCapabilityEncoder(nn.Module):
    """
    Encodes each agent's empirical F1 scores on M probe questions into:
      - Query-conditioned capability vector z_query(a, q) via Cross-Attention
      - Global capability summary z_global(a)
      - Compact score statistics vector z_stats(a)
      - Direct calibrated score residual (weighted centered F1 on similar probes)
    """

    def __init__(
        self,
        in_dim: int,
        hid_dim: int,
        num_tasks: int,
        dropout: float = 0.2,
        probe_dropout: float = 0.25,
        score_noise_std: float = 0.03,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hid_dim = int(hid_dim)
        self.probe_dropout = float(probe_dropout)
        self.score_noise_std = float(score_noise_std)

        # Query-to-Probe attention projections
        self.q_proj = nn.Linear(in_dim, hid_dim)
        self.k_proj = nn.Linear(in_dim, hid_dim)
        self.v_proj = nn.Linear(in_dim, hid_dim)
        self.probe_type_emb = nn.Embedding(num_tasks + 1, hid_dim)  # last idx = unknown type
        self.type_match_bias = nn.Parameter(torch.tensor(0.5))

        # Per-(agent, probe) score encoder over [raw_f1, centered_f1, raw_f1^2]
        self.score_val_mlp = nn.Sequential(
            nn.Linear(3, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
        )
        self.score_gate_mlp = nn.Sequential(
            nn.Linear(3, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
        )

        # Global scalar statistics encoder over [mean_s, std_s, mean_ds, max_s]
        self.stats_mlp = nn.Sequential(
            nn.Linear(4, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
        )

        self.dropout = nn.Dropout(p=dropout)
        self.ln_out = nn.LayerNorm(hid_dim * 3)

    def forward(
        self,
        q_raw: torch.Tensor,          # [1, Din]
        q_type_id: Optional[int],
        probe_q_embs: torch.Tensor,   # [M, Din]
        probe_type_ids: torch.Tensor, # [M] (-1 for unknown)
        probe_scores: torch.Tensor,   # [A, M] in [0, 1]
        valid_mask: Optional[torch.Tensor] = None,  # [M] bool (True = keep)
    ) -> Dict[str, torch.Tensor]:
        dev = q_raw.device
        A, M = probe_scores.shape
        if M == 0:
            zeros_3h = torch.zeros((A, self.hid_dim * 3), device=dev, dtype=q_raw.dtype)
            zeros_a = torch.zeros((A,), device=dev, dtype=q_raw.dtype)
            return {
                "cap_feat": zeros_3h,
                "attn_weights": torch.zeros((0,), device=dev, dtype=q_raw.dtype),
                "direct_centered_f1": zeros_a,
                "direct_raw_f1": zeros_a,
            }

        mask = (
            valid_mask.to(device=dev, dtype=torch.bool).clone()
            if valid_mask is not None
            else torch.ones((M,), device=dev, dtype=torch.bool)
        )

        # Training regularization: probe subsampling + score jitter
        S = probe_scores.to(device=dev, dtype=q_raw.dtype)
        if self.training:
            if self.score_noise_std > 0.0:
                S = (S + torch.randn_like(S) * self.score_noise_std).clamp(0.0, 1.0)
            if self.probe_dropout > 0.0 and int(mask.sum().item()) > 2:
                keep_draw = torch.rand((M,), device=dev) >= self.probe_dropout
                cand = mask & keep_draw
                if int(cand.sum().item()) >= 1:
                    mask = cand

        # Guarantee at least one active probe to avoid NaN softmax
        if not bool(mask.any().item()):
            mask = torch.ones((M,), device=dev, dtype=torch.bool)

        # Relative scores across currently active agents
        s_mean_across_agents = S.mean(dim=0, keepdim=True)  # [1, M]
        dS = S - s_mean_across_agents                       # [A, M]
        triples = torch.stack([S, dS, S * S], dim=-1)       # [A, M, 3]

        # Query-to-Probe cross-attention weights
        q_k = self.q_proj(q_raw)                            # [1, H]
        p_k = self.k_proj(probe_q_embs.to(dev))             # [M, H]
        attn_logits = torch.matmul(q_k, p_k.transpose(0, 1)).squeeze(0) / math.sqrt(self.hid_dim)

        p_tids = probe_type_ids.to(dev)
        if q_type_id is not None and q_type_id >= 0:
            type_match = (p_tids == int(q_type_id)).to(attn_logits.dtype)
            attn_logits = attn_logits + self.type_match_bias * type_match

        attn_logits = attn_logits.masked_fill(~mask, -1e9)
        alpha = F.softmax(attn_logits, dim=-1)              # [M]

        # Probe value context (semantic + question type)
        unk_idx = self.probe_type_emb.num_embeddings - 1
        safe_tids = torch.where(p_tids >= 0, p_tids.clamp(max=unk_idx - 1), torch.full_like(p_tids, unk_idx))
        p_ctx = self.v_proj(probe_q_embs.to(dev)) + self.probe_type_emb(safe_tids)  # [M, H]

        sc_val = self.score_val_mlp(triples)                # [A, M, H]
        sc_gate = torch.sigmoid(self.score_gate_mlp(triples))  # [A, M, H]
        v_am = self.dropout(sc_val + sc_gate * p_ctx.unsqueeze(0))  # [A, M, H]

        # Query-conditioned pooled representation
        z_query = torch.einsum("m,amh->ah", alpha, v_am)    # [A, H]

        # Global masked average representation
        mask_f = mask.to(q_raw.dtype)
        mask_w = mask_f / (mask_f.sum() + 1e-9)
        z_global = torch.einsum("m,amh->ah", mask_w, v_am)  # [A, H]

        # Global scalar statistics over active probes
        active_s = S[:, mask]                               # [A, M_act]
        active_ds = dS[:, mask]
        mean_s = active_s.mean(dim=-1)
        std_s = active_s.std(dim=-1, unbiased=False) if active_s.size(1) > 1 else torch.zeros_like(mean_s)
        mean_ds = active_ds.mean(dim=-1)
        max_s = active_s.max(dim=-1).values
        stats_vec = torch.stack([mean_s, std_s, mean_ds, max_s], dim=-1)  # [A, 4]
        z_stats = self.stats_mlp(stats_vec)                 # [A, H]

        cap_feat = self.ln_out(torch.cat([z_query, z_global, z_stats], dim=-1))  # [A, 3H]

        direct_raw_f1 = torch.matmul(S, alpha)              # [A]
        direct_centered_f1 = torch.matmul(dS, alpha)        # [A]

        return {
            "cap_feat": cap_feat,
            "attn_weights": alpha,
            "direct_centered_f1": direct_centered_f1,
            "direct_raw_f1": direct_raw_f1,
        }


class InductiveRouterGNN(nn.Module):
    """
    Inductive Capability-Conditioned Heterogeneous Graph Router.

    Drop-in replacement for ``RouterGNN`` that routes arbitrary unseen agents
    in a single forward pass using only their empirical scores on a small probe set.
    """

    DEFAULT_ROLE_VOCAB = list(RouterGNN.DEFAULT_ROLE_VOCAB)

    def __init__(
        self,
        in_dim: int,
        hid_dim: int,
        num_layers: int,
        metadata,
        dropout: float = 0.2,
        role_vocab: Optional[List[str]] = None,
        type_vocab: Optional[List[str]] = None,
        dataset_name: Optional[str] = None,
        type_vocab_path: Optional[str] = None,
        use_instance_norm: bool = False,
        probe_dropout: float = 0.25,
        score_noise_std: float = 0.03,
        logit_noise_std: float = 0.0,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hid_dim = int(hid_dim)
        self.num_layers = int(num_layers)
        self.use_instance_norm = bool(use_instance_norm)
        self.logit_noise_std = float(logit_noise_std)

        # Reuse RouterGNN's type vocab resolution logic cleanly
        helper = RouterGNN(
            in_dim=in_dim,
            hid_dim=hid_dim,
            num_layers=1,
            metadata=metadata,
            type_vocab=type_vocab,
            dataset_name=dataset_name,
            type_vocab_path=type_vocab_path,
        )
        self._type_vocab_list = list(helper._type_vocab_list)
        self._type_vocab_norm = list(helper._type_vocab_norm)
        self._type_index = dict(helper._type_index)
        self.num_tasks = len(self._type_vocab_list)
        del helper

        # Role vocabulary (+ 1 slot at the end for unseen custom roles)
        r_list = [normalize_name(r) for r in (role_vocab if role_vocab is not None else self.DEFAULT_ROLE_VOCAB)]
        self._role_vocab_list = list(dict.fromkeys(r_list))
        self._role_to_idx = {r: i for i, r in enumerate(self._role_vocab_list)}
        self.unk_role_idx = len(self._role_vocab_list)
        self.num_roles = len(self._role_vocab_list)

        # Node encoders
        self.lin_q = Linear(in_dim, hid_dim)
        self.lin_e = Linear(in_dim, hid_dim)
        self.role_emb = nn.Embedding(self.num_roles + 1, hid_dim)
        self.cap_encoder = ProbeCapabilityEncoder(
            in_dim=in_dim,
            hid_dim=hid_dim,
            num_tasks=self.num_tasks,
            dropout=dropout,
            probe_dropout=probe_dropout,
            score_noise_std=score_noise_std,
        )
        self.agent_in_fuse = nn.Sequential(
            nn.Linear(hid_dim * 4, hid_dim),
            nn.GELU(),
            nn.LayerNorm(hid_dim),
            nn.Linear(hid_dim, hid_dim),
        )

        # HGT stack
        self.convs = nn.ModuleList([
            HGTConv(in_channels=hid_dim, out_channels=hid_dim, metadata=metadata, heads=2)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(p=dropout)

        # Main & task scoring heads
        self.head_q = nn.Linear(hid_dim, hid_dim)
        self.head_a = nn.Linear(hid_dim, hid_dim)
        self.scorer = nn.Linear(hid_dim, 1)

        self.type_emb = nn.Embedding(self.num_tasks, hid_dim)
        self.type_proj = nn.Linear(hid_dim, hid_dim)
        self.head_t = nn.Linear(hid_dim, hid_dim)
        self.scorer_t = nn.Linear(hid_dim, 1)

        # Learnable skip weight for query-conditioned empirical F1 residual
        self.direct_f1_weight = nn.Parameter(torch.tensor(2.0))
        self.direct_task_weight = nn.Parameter(torch.tensor(1.5))

        # Attached probe bank (dynamic length M; persisted via export_probe_bank_state)
        self.register_buffer("_probe_q_embs", torch.zeros((0, in_dim)), persistent=False)
        self.register_buffer("_probe_type_ids", torch.zeros((0,), dtype=torch.long), persistent=False)
        self._probe_qids: List[str] = []
        self._agent_probe_scores: Dict[str, torch.Tensor] = {}

    def resolve_type_id(self, raw_type: Optional[str]) -> Optional[int]:
        if isinstance(raw_type, str) and raw_type.strip():
            return self._type_index.get(raw_type.strip().lower(), None)
        return None

    def set_probe_bank(
        self,
        probe_q_embs: torch.Tensor,
        probe_qids: Sequence[str],
        probe_types: Optional[Sequence[Optional[str]]] = None,
        agent_probe_scores: Optional[Dict[str, Sequence[float]]] = None,
    ) -> None:
        """
        Attach or update the anchor probe set used to featurize agents inductively.
        Can be updated at inference time without modifying any learned model weights.
        """
        dev = self.lin_q.weight.device if hasattr(self.lin_q, "weight") else probe_q_embs.device
        self._probe_q_embs = probe_q_embs.detach().to(device=dev, dtype=torch.float32)
        self._probe_qids = [str(q) for q in probe_qids]

        M = int(self._probe_q_embs.size(0))
        tids = []
        if probe_types is not None:
            for t in probe_types:
                tid = self.resolve_type_id(t)
                tids.append(int(tid) if tid is not None else -1)
        else:
            tids = [-1] * M
        self._probe_type_ids = torch.tensor(tids, dtype=torch.long, device=dev)

        self._agent_probe_scores = {}
        if agent_probe_scores:
            for aid, scores in agent_probe_scores.items():
                self.register_agent_scores(aid, scores)

    def register_agent_scores(self, agent_id: str, scores: Sequence[float] | torch.Tensor) -> None:
        """
        Zero-gradient onboarding of a new (or updated) agent into the inductive router.
        Only requires the agent's M probe F1 scores!
        """
        M = int(self._probe_q_embs.size(0))
        t = scores.detach().float().cpu() if isinstance(scores, torch.Tensor) else torch.tensor(list(scores), dtype=torch.float32)
        if M > 0 and t.numel() != M:
            raise ValueError(f"Agent '{agent_id}' probe score length ({t.numel()}) != probe bank size ({M}).")
        self._agent_probe_scores[str(agent_id)] = t

    def _gather_probe_scores(self, agent_names: Sequence[str], device: torch.device) -> torch.Tensor:
        M = int(self._probe_q_embs.size(0))
        A = len(agent_names)
        if M == 0:
            return torch.zeros((A, 0), device=device, dtype=torch.float32)

        rows: List[torch.Tensor] = []
        for aid in agent_names:
            sc = self._agent_probe_scores.get(str(aid))
            if sc is None:
                # Neutral fallback (0.5) if an agent has not been scored yet
                rows.append(torch.full((M,), 0.5, dtype=torch.float32))
            else:
                rows.append(sc.float())
        return torch.stack(rows, dim=0).to(device)

    def _resolve_role_indices(self, agent_names: Sequence[str], device: torch.device) -> torch.Tensor:
        idxs = []
        for aid in agent_names:
            r = extract_role_id(str(aid))
            idxs.append(self._role_to_idx.get(r, self.unk_role_idx))
        return torch.tensor(idxs, dtype=torch.long, device=device)

    def forward(
        self,
        data: HeteroData,
        probe_scores: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Forward pass returning the exact same key schema as ``RouterGNN`` plus ``probe_attn``.
        """
        dev = data["question"].x.device
        q_raw = data["question"].x  # [1, Din]
        agent_names = [str(a) for a in (getattr(data, "agent_names", None) or [])]
        A = int(data["agent"].x.size(0))
        if len(agent_names) != A:
            agent_names = [f"agent_{i}" for i in range(A)]

        type_id = self.resolve_type_id(getattr(data, "question_type", None))

        # Gather M probe scores [A, M]
        S = probe_scores.to(dev) if probe_scores is not None else self._gather_probe_scores(agent_names, dev)

        # Leave-One-Out mask during training so a probe question never peeks at itself
        M = int(self._probe_q_embs.size(0))
        valid_mask = torch.ones((M,), device=dev, dtype=torch.bool)
        if self.training and M > 0 and self._probe_qids:
            q_text = getattr(data, "question_text", None)
            if isinstance(q_text, str) and q_text:
                cur_qid = qid_md5(q_text)
                for m_idx, pqid in enumerate(self._probe_qids):
                    if pqid == cur_qid:
                        valid_mask[m_idx] = False

        cap_out = self.cap_encoder(
            q_raw=q_raw,
            q_type_id=type_id,
            probe_q_embs=self._probe_q_embs,
            probe_type_ids=self._probe_type_ids,
            probe_scores=S,
            valid_mask=valid_mask,
        )

        role_idxs = self._resolve_role_indices(agent_names, dev)
        r_emb = self.role_emb(role_idxs)  # [A, H]
        a_in = self.agent_in_fuse(torch.cat([cap_out["cap_feat"], r_emb], dim=-1))  # [A, H]

        x_dict = {
            "question": self.lin_q(q_raw),
            "entity": self.lin_e(data["entity"].x),
            "agent": a_in,
        }
        for conv in self.convs:
            x_dict = conv(x_dict, data.edge_index_dict)
            x_dict = {k: self.dropout(v) for k, v in x_dict.items()}

        q = x_dict["question"]
        a = x_dict["agent"]
        qh = self.head_q(q).expand_as(a)
        ah = self.head_a(a)
        h = self.dropout(torch.tanh(qh * ah))
        raw_logits = self.scorer(h).squeeze(-1) + self.direct_f1_weight * cap_out["direct_centered_f1"]

        if type_id is not None:
            t_vec = self.type_emb(torch.tensor([type_id], device=dev)).squeeze(0)
        else:
            t_vec = self.type_proj(q.squeeze(0))
        th = self.head_t(t_vec).unsqueeze(0).expand_as(ah)
        ht = self.dropout(torch.tanh(th * ah))
        task_logits = self.scorer_t(ht).squeeze(-1) + self.direct_task_weight * cap_out["direct_centered_f1"]
        p_task = torch.softmax(task_logits, dim=-1)

        logits = raw_logits
        if self.use_instance_norm and logits.numel() > 1:
            mu = logits.mean()
            sigma = logits.std(unbiased=False) + 1e-6
            logits = (logits - mu) / sigma

        if self.training and self.logit_noise_std > 0.0:
            logits = logits + torch.randn_like(logits) * self.logit_noise_std

        return {
            "logits": logits,
            "raw_logits": raw_logits,
            "task_logits": task_logits,
            "p_task": p_task,
            "gate_bb": torch.zeros(1, device=dev),
            "gate_role": torch.zeros(max(self.num_roles, 1), device=dev),
            "type_id": int(type_id) if type_id is not None else None,
            "probe_attn": cap_out["attn_weights"],
        }

    def export_probe_bank_state(self) -> Dict[str, Any]:
        """Serialize probe bank & registered agent scores for checkpoint saving."""
        return {
            "probe_q_embs": self._probe_q_embs.detach().cpu(),
            "probe_type_ids": self._probe_type_ids.detach().cpu(),
            "probe_qids": list(self._probe_qids),
            "agent_probe_scores": {k: v.detach().cpu() for k, v in self._agent_probe_scores.items()},
        }

    def load_probe_bank_state(self, state: Dict[str, Any]) -> None:
        """Restore probe bank & agent scores from a checkpoint."""
        dev = self.lin_q.weight.device if hasattr(self.lin_q, "weight") else torch.device("cpu")
        if "probe_q_embs" in state:
            self._probe_q_embs = state["probe_q_embs"].detach().to(dev)
        if "probe_type_ids" in state:
            self._probe_type_ids = state["probe_type_ids"].detach().to(dev)
        self._probe_qids = list(state.get("probe_qids", []))
        self._agent_probe_scores = {
            str(k): (v.detach().float().cpu() if isinstance(v, torch.Tensor) else torch.tensor(list(v), dtype=torch.float32))
            for k, v in (state.get("agent_probe_scores") or {}).items()
        }
