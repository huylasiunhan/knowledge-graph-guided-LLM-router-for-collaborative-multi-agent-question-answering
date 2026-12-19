# -*- coding: utf-8 -*-
"""
Few-Shot Agent Calibrators for Frozen Pretrained ``RouterGNN`` Checkpoints.

Implements:
  1. ``FrozenRouterCalibrator`` (Paper Upgrade — Method 1):
     Freezes the pretrained ``RouterGNN`` completely and optimizes ONLY a single
     new-agent representation ``v_new`` (parameterized via Hybrid Anchor Manifold
     interpolation ``sum_i softmax(alpha)_i * x_i + delta``) using:
       - Warm-start initialization from empirical probe-F1 similarity
       - Pairwise Bradley-Terry soft-margin calibration loss on pre-norm ``raw_logits``
         and ``task_logits`` against the frozen base agents
       - Auxiliary listwise KL loss over the (A + 1) agent distribution
       - L2 prior regularization preventing overfitting on small probe sets (M = 10..80)
  2. ``ClosedFormCalibrator`` (Method 3 — Fast Ridge Baseline):
     Fits a ridge-regressed linear scorer over frozen ``head_q(q)`` embeddings
     aligned to the base agents' logit scale in closed form (zero backprop).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, HeteroData

from agentrouter_train.config import extract_backbone_id, extract_role_id, normalize_name
from agentrouter_train.inference.prompts import qid_md5
from agentrouter_train.models.router_gnn import RouterGNN
from agentrouter_train.onboarding.graph_ops import inject_enrolled_agents
from agentrouter_train.onboarding.registry import EnrolledAgent


@dataclass
class CalibrationConfig:
    steps: int = 120
    lr: float = 0.05
    tau_target: float = 0.25
    tau_warmstart: float = 0.20
    role_match_bonus: float = 0.05
    lambda_alpha_prior: float = 0.01
    lambda_delta_l2: float = 0.02
    lambda_adapter_l2: float = 0.25
    lambda_adapter_type_l2: float = 0.02
    lambda_kl: float = 0.25
    lambda_task: float = 0.50
    use_hybrid_manifold: bool = True
    use_residual_adapter: bool = True
    edge_strategy: str = "inherit_role_or_heuristic"
    ridge_lambda: float = 1.0
    seed: int = 42
    device: str = "cpu"


def _compute_per_type_f1(
    probe_graphs: Sequence[HeteroData],
    probe_f1: Sequence[float],
) -> Dict[str, float]:
    buckets: Dict[str, List[float]] = defaultdict(list)
    for g, sc in zip(probe_graphs, probe_f1):
        qt = getattr(g, "question_type", None)
        key = qt.strip().lower() if isinstance(qt, str) and qt.strip() else "__unknown__"
        buckets[key].append(float(sc))
    return {k: round(sum(v) / max(len(v), 1), 6) for k, v in sorted(buckets.items())}


def _warmstart_weights(
    new_f1: torch.Tensor,         # [M]
    base_f1: torch.Tensor,        # [M, A]
    new_role: str,
    base_agent_names: Sequence[str],
    tau_warmstart: float = 0.20,
    role_match_bonus: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute warm-start log-weights ``alpha_0`` and probabilities ``w_0 = softmax(alpha_0)``
    combining negative MAE (captures both level and pattern) and centered cosine similarity,
    plus a gentle bonus for matching strategy role.
    """
    M, A = base_f1.shape
    diff_mae = (base_f1 - new_f1.unsqueeze(1)).abs().mean(dim=0)  # [A]

    # Centered cosine similarity (safe when variance is 0)
    new_c = new_f1 - new_f1.mean()
    base_c = base_f1 - base_f1.mean(dim=0, keepdim=True)
    denom = new_c.norm() * base_c.norm(dim=0) + 1e-6
    cos_sim = (base_c * new_c.unsqueeze(1)).sum(dim=0) / denom
    # Only weight cosine similarity when the new agent has non-trivial variance across probes
    cos_weight = 0.25 if float(new_c.norm().item()) > 1e-4 else 0.0

    sim = -diff_mae + cos_weight * cos_sim

    new_role_norm = normalize_name(new_role)
    if role_match_bonus > 0.0:
        bonus = torch.tensor(
            [role_match_bonus if extract_role_id(aid) == new_role_norm else 0.0 for aid in base_agent_names],
            dtype=sim.dtype,
            device=sim.device,
        )
        sim = sim + bonus

    alpha_0 = sim / max(float(tau_warmstart), 1e-4)
    alpha_0 = alpha_0 - alpha_0.max()
    w_0 = F.softmax(alpha_0, dim=0)
    return alpha_0, w_0


class FrozenRouterCalibrator:
    """
    Calibrates a brand-new agent into a **frozen** ``RouterGNN`` using only
    empirical F1 scores on ``M`` probe questions. Zero base router weights are modified.
    """

    def __init__(self, router: RouterGNN, config: Optional[CalibrationConfig] = None):
        self.router = router
        self.cfg = config or CalibrationConfig()

    def calibrate(
        self,
        agent_spec: Dict[str, Any],
        probe_graphs: Sequence[HeteroData],
        base_probe_f1: torch.Tensor | Sequence[Sequence[float]],
        new_agent_probe_f1: torch.Tensor | Sequence[float],
    ) -> EnrolledAgent:
        """
        Optimize ``v_new`` for a single new agent and return an ``EnrolledAgent`` record.

        Args:
          agent_spec: dict with ``id``, ``role``, and optional ``backbone_id``, ``prompt``, ``model``, ``top_k``.
          probe_graphs: list of ``M`` ``HeteroData`` graphs containing the ``A`` base agents.
          base_probe_f1: ``[M, A]`` F1 scores of the ``A`` base agents on ``probe_graphs``.
          new_agent_probe_f1: ``[M]`` F1 scores of the new agent on ``probe_graphs``.
        """
        if not probe_graphs:
            raise ValueError("probe_graphs must be non-empty.")

        torch.manual_seed(int(self.cfg.seed))
        dev = torch.device(self.cfg.device)
        self.router.to(dev)

        # Save & freeze router state cleanly
        was_training = self.router.training
        prev_req_grad = [p.requires_grad for p in self.router.parameters()]
        for p in self.router.parameters():
            p.requires_grad_(False)
        self.router.eval()

        try:
            M = len(probe_graphs)
            base_names = [str(a) for a in getattr(probe_graphs[0], "agent_names", [])]
            A = int(probe_graphs[0]["agent"].x.size(0))
            Din = int(probe_graphs[0]["agent"].x.size(-1))
            if len(base_names) != A:
                raise ValueError(f"Expected {A} agent_names in probe graph, got {len(base_names)}.")

            base_f1 = (
                base_probe_f1.detach().float().to(dev)
                if isinstance(base_probe_f1, torch.Tensor)
                else torch.tensor(base_probe_f1, dtype=torch.float32, device=dev)
            )
            new_f1 = (
                new_agent_probe_f1.detach().float().to(dev).reshape(-1)
                if isinstance(new_agent_probe_f1, torch.Tensor)
                else torch.tensor(list(new_agent_probe_f1), dtype=torch.float32, device=dev)
            )
            if base_f1.shape != (M, A):
                raise ValueError(f"base_probe_f1 shape {tuple(base_f1.shape)} != ({M}, {A}).")
            if new_f1.shape != (M,):
                raise ValueError(f"new_agent_probe_f1 shape {tuple(new_f1.shape)} != ({M},).")

            # Reference embedding bank X_base [A, Din]
            X_base = torch.stack([g["agent"].x.detach().float().to(dev) for g in probe_graphs], dim=0).mean(dim=0)

            # Warm-start initialization from probe similarity
            aid = str(agent_spec["id"])
            role = str(agent_spec.get("role") or extract_role_id(aid))
            bb_id = str(agent_spec.get("backbone_id") or extract_backbone_id(aid))
            top_k = int(agent_spec.get("top_k", 30))

            alpha_0, w_0 = _warmstart_weights(
                new_f1=new_f1,
                base_f1=base_f1,
                new_role=role,
                base_agent_names=base_names,
                tau_warmstart=self.cfg.tau_warmstart,
                role_match_bonus=self.cfg.role_match_bonus,
            )
            v_init = torch.matmul(w_0, X_base)  # [Din]

            # Pre-build batched HeteroData template with the new agent's edges attached once
            placeholder_entry = EnrolledAgent(
                agent_id=aid,
                role=role,
                backbone_id=bb_id,
                top_k=top_k,
                node_embedding=v_init.detach().cpu(),
            )
            templates: List[HeteroData] = []
            probe_type_ids: List[int] = []
            all_etypes = set()
            for g in probe_graphs:
                g_dev = g.to(dev)
                g_inj = inject_enrolled_agents(
                    g_dev,
                    [placeholder_entry],
                    edge_strategy=self.cfg.edge_strategy,
                    overwrite_existing=True,
                    clone=True,
                ).to(dev)
                templates.append(g_inj)
                all_etypes.update(g_inj.edge_types)
                tid = self.router.resolve_type_id(getattr(g, "question_type", None))
                probe_type_ids.append(int(tid) if tid is not None else -1)

            # Build clean homogeneous-schema Batch for single-pass vectorized HGTConv across all M probes
            clean_templates: List[HeteroData] = []
            for g_inj in templates:
                cg = HeteroData()
                for nt in ("question", "entity", "agent"):
                    cg[nt].x = g_inj[nt].x.detach().to(dev)
                for et in sorted(all_etypes):
                    if et in g_inj.edge_types and hasattr(g_inj[et], "edge_index") and g_inj[et].edge_index is not None:
                        cg[et].edge_index = g_inj[et].edge_index.detach().to(dev)
                    else:
                        cg[et].edge_index = torch.zeros((2, 0), dtype=torch.long, device=dev)
                clean_templates.append(cg)

            batched = Batch.from_data_list(clean_templates).to(dev)
            new_idx = len(base_names) if aid not in base_names else base_names.index(aid)
            A_tot = A + 1 if new_idx == A else A

            base_agent_x_flat = batched["agent"].x.detach()  # [M * A_tot, Din]
            new_slot_indices = torch.tensor([m * A_tot + new_idx for m in range(M)], dtype=torch.long, device=dev)
            new_slot_mask = torch.zeros((M * A_tot, 1), dtype=torch.bool, device=dev)
            new_slot_mask[new_slot_indices] = True

            # Precompute constant input projections for question & entity nodes
            with torch.no_grad():
                q_lin_const = self.router.lin_q(batched["question"].x).detach()
                e_lin_const = self.router.lin_e(batched["entity"].x).detach()

            type_ids_t = torch.tensor(probe_type_ids, dtype=torch.long, device=dev)
            has_known_type = (type_ids_t >= 0).unsqueeze(-1)  # [M, 1]
            with torch.no_grad():
                known_type_embs = self.router.type_emb(type_ids_t.clamp(min=0)).detach()  # [M, H]

            # Parameterize v_new + optional lightweight per-agent residual adapter
            # Match mean L2 norm of base embeddings so newly injected nodes never hijack HGTConv attention.
            H = int(self.router.hid_dim)
            T = int(self.router.num_tasks)
            base_emb_norm = X_base.norm(dim=-1).mean().clamp(min=1e-6).detach()

            if self.cfg.use_hybrid_manifold:
                alpha = nn.Parameter(alpha_0.clone())
                delta = nn.Parameter(torch.zeros(Din, device=dev, dtype=torch.float32))
                params: List[nn.Parameter] = [alpha, delta]

                def _build_v() -> torch.Tensor:
                    w = F.softmax(alpha, dim=0)
                    raw_v = torch.matmul(w, X_base) + delta
                    return F.normalize(raw_v, p=2, dim=0) * base_emb_norm
            else:
                v_param = nn.Parameter(v_init.clone())
                params = [v_param]

                def _build_v() -> torch.Tensor:
                    return F.normalize(v_param, p=2, dim=0) * base_emb_norm

            if self.cfg.use_residual_adapter:
                adapter_w = nn.Parameter(torch.zeros(H, device=dev, dtype=torch.float32))
                adapter_type_bias = nn.Parameter(torch.zeros(T, device=dev, dtype=torch.float32))
                adapter_bias = nn.Parameter(torch.zeros((), device=dev, dtype=torch.float32))
                params.extend([adapter_w, adapter_type_bias, adapter_bias])
            else:
                adapter_w = None
                adapter_type_bias = None
                adapter_bias = None

            base_cols = [i for i in range(A_tot) if i != new_idx] if new_idx == A else list(range(A))
            use_inorm = bool(getattr(self.router, "use_instance_norm", False)) and len(base_cols) > 1

            def _batched_logits_and_anchors(
                v_vec: torch.Tensor,
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                """
                Run one batched HGTConv pass and compute BOTH the new agent's logits
                and the detached in-graph base-agent anchors from the EXACT same forward pass.
                This eliminates any mean-shift mismatch between A-agent and (A+1)-agent HGTConv
                even when base_std is very small (~1e-3).
                """
                agent_x_cur = torch.where(
                    new_slot_mask,
                    v_vec.unsqueeze(0).expand_as(base_agent_x_flat),
                    base_agent_x_flat,
                )
                x_dict = {
                    "question": q_lin_const,
                    "entity": e_lin_const,
                    "agent": self.router.lin_a(agent_x_cur),
                }
                x_dict = self.router._run_convs(x_dict, batched.edge_index_dict, device_str=dev.type)
                q_out = x_dict["question"]                            # [M, H]
                a_all = x_dict["agent"].view(M, A_tot, H)             # [M, A_tot, H]

                qh = self.router.head_q(q_out)                        # [M, H]
                ah_all = self.router.head_a(a_all)                    # [M, A_tot, H]
                h_all = torch.tanh(qh.unsqueeze(1) * ah_all)          # [M, A_tot, H]
                raw_all = self.router.scorer(h_all).squeeze(-1)       # [M, A_tot]

                # Detached base-agent raw logits from the SAME graph pass
                cur_base_raw = raw_all[:, base_cols].detach()         # [M, A]
                if use_inorm:
                    cur_mu = cur_base_raw.mean(dim=1, keepdim=True)
                    cur_std = cur_base_raw.std(dim=1, unbiased=False, keepdim=True) + 1e-6
                    cur_anchor_main = (cur_base_raw - cur_mu) / cur_std
                else:
                    cur_mu = torch.zeros((M, 1), device=dev, dtype=raw_all.dtype)
                    cur_std = torch.ones((M, 1), device=dev, dtype=raw_all.dtype)
                    cur_anchor_main = cur_base_raw

                new_raw = raw_all[:, new_idx]                         # [M]

                # Adapter operates in standardized (z-score) units and scales by local cur_std[m]
                if self.cfg.use_residual_adapter and adapter_w is not None:
                    qh_norm = F.normalize(qh, p=2, dim=-1)
                    q_term = torch.matmul(qh_norm, adapter_w)         # [M]
                    tb_vals = torch.where(
                        type_ids_t >= 0,
                        adapter_type_bias[type_ids_t.clamp(min=0, max=max(T - 1, 0))],
                        torch.zeros(M, device=dev, dtype=q_term.dtype),
                    )
                    new_raw = new_raw + cur_std.squeeze(1) * (q_term + tb_vals + adapter_bias)

                new_main_scaled = (new_raw.unsqueeze(1) - cur_mu) / cur_std  # [M, 1]

                t_fallback = self.router.type_proj(q_out)             # [M, H]
                t_vecs = torch.where(has_known_type, known_type_embs, t_fallback)
                th = self.router.head_t(t_vecs)                       # [M, H]
                ht_all = torch.tanh(th.unsqueeze(1) * ah_all)         # [M, A_tot, H]
                task_all = self.router.scorer_t(ht_all).squeeze(-1)   # [M, A_tot]
                cur_base_task = task_all[:, base_cols].detach()       # [M, A]
                new_task = task_all[:, new_idx]                       # [M]

                return new_raw, new_main_scaled, cur_base_raw, cur_anchor_main, new_task, cur_base_task

            optimizer = torch.optim.Adam(params, lr=float(self.cfg.lr))
            tau = max(float(self.cfg.tau_target), 1e-4)

            y_pairs_mat = torch.sigmoid((new_f1.unsqueeze(1) - base_f1) / tau)  # [M, A]

            tgt_rows: List[torch.Tensor] = []
            for m in range(M):
                all_f1 = torch.cat([base_f1[m], new_f1[m].unsqueeze(0)], dim=0)
                if torch.all(all_f1 <= 0):
                    p = torch.ones_like(all_f1) / all_f1.numel()
                else:
                    p = F.softmax(all_f1 / tau, dim=0)
                p = 0.999 * p + 0.001 / all_f1.numel()
                tgt_rows.append(p)
            tgt_dists_mat = torch.stack(tgt_rows, dim=0)             # [M, A+1]

            init_loss_val: Optional[float] = None
            final_loss_val: float = 0.0

            for _ in range(max(1, int(self.cfg.steps))):
                optimizer.zero_grad()
                v_cur = _build_v()

                _, new_main_scaled, _, cur_anchor_main, new_task_all, cur_base_task = _batched_logits_and_anchors(v_cur)

                diff_main = new_main_scaled - cur_anchor_main
                diff_task = new_task_all.unsqueeze(1) - cur_base_task
                loss_main = F.binary_cross_entropy_with_logits(diff_main, y_pairs_mat)
                loss_task = F.binary_cross_entropy_with_logits(diff_task, y_pairs_mat)

                if self.cfg.lambda_kl > 0.0:
                    comb_logits = torch.cat([cur_anchor_main, new_main_scaled], dim=1)
                    loss_kl = F.kl_div(F.log_softmax(comb_logits, dim=1), tgt_dists_mat, reduction="batchmean")
                else:
                    loss_kl = torch.zeros((), device=dev)

                if self.cfg.use_hybrid_manifold:
                    reg = (
                        float(self.cfg.lambda_alpha_prior) * ((alpha - alpha_0) ** 2).mean()
                        + float(self.cfg.lambda_delta_l2) * (delta ** 2).mean()
                    )
                else:
                    reg = float(self.cfg.lambda_delta_l2) * ((v_cur - v_init) ** 2).mean()

                if self.cfg.use_residual_adapter and adapter_w is not None:
                    reg = reg + (
                        float(self.cfg.lambda_adapter_l2) * (adapter_w ** 2).mean()
                        + float(self.cfg.lambda_adapter_type_l2) * ((adapter_type_bias ** 2).mean() + adapter_bias ** 2)
                    )

                total_loss = (
                    loss_main
                    + float(self.cfg.lambda_task) * loss_task
                    + float(self.cfg.lambda_kl) * loss_kl
                    + reg
                )
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                optimizer.step()

                lv = float(total_loss.detach().cpu().item())
                if init_loss_val is None:
                    init_loss_val = lv
                final_loss_val = lv

            # Final embedding & probe pairwise ranking accuracy diagnostics
            with torch.no_grad():
                v_final = _build_v().detach()
                final_raw_all, _, cur_base_raw_final, _, _, _ = _batched_logits_and_anchors(v_final)
                pred_win = (final_raw_all.unsqueeze(1) - cur_base_raw_final) > 0
                true_diff = new_f1.unsqueeze(1) - base_f1
                decisive = true_diff.abs() > 1e-6
                total_pairs = int(decisive.sum().item())
                correct_pairs = int((pred_win[decisive] == (true_diff[decisive] > 0)).sum().item()) if total_pairs > 0 else 0

            # Saved in standardized z-score units (scaled dynamically by local base_std at inference)
            saved_adapter_w = adapter_w.detach().cpu() if adapter_w is not None else None
            saved_adapter_tb = adapter_type_bias.detach().cpu() if adapter_type_bias is not None else None
            saved_adapter_b = float(adapter_bias.detach().item()) if adapter_bias is not None else 0.0

            pairwise_acc = correct_pairs / max(total_pairs, 1)
            probe_qids = [qid_md5(getattr(g, "question_text", "") or "") for g in probe_graphs]
            probe_f1_list = [round(float(x), 6) for x in new_f1.detach().cpu().tolist()]

            top_neighbors = sorted(
                zip(base_names, w_0.detach().cpu().tolist()),
                key=lambda x: -x[1],
            )[:3]

            return EnrolledAgent(
                agent_id=aid,
                role=role,
                backbone_id=bb_id,
                prompt=str(agent_spec.get("prompt", "")),
                model=str(agent_spec.get("model", "")),
                top_k=top_k,
                node_embedding=v_final.cpu(),
                adapter_w=saved_adapter_w,
                adapter_type_bias=saved_adapter_tb,
                adapter_bias=saved_adapter_b,
                probe_qids=probe_qids,
                probe_f1_scores=probe_f1_list,
                per_type_f1=_compute_per_type_f1(probe_graphs, probe_f1_list),
                calibration_method="frozen_inversion",
                calibration_meta={
                    "num_probes": M,
                    "init_loss": round(float(init_loss_val or 0.0), 6),
                    "final_loss": round(final_loss_val, 6),
                    "probe_mean_f1": round(float(new_f1.mean().item()), 6),
                    "probe_pairwise_acc": round(pairwise_acc, 4),
                    "warmstart_top3": [(n, round(w, 4)) for n, w in top_neighbors],
                    "config": asdict(self.cfg),
                },
            )
        finally:
            for p, rg in zip(self.router.parameters(), prev_req_grad):
                p.requires_grad_(rg)
            self.router.train(was_training)


class ClosedFormCalibrator:
    """
    Fast zero-gradient baseline (Method 3):
    Maps probe F1 scores onto the frozen base agents' logit scale via per-probe
    linear calibration and solves Ridge Regression over frozen ``[head_q(q), 1]`` features.
    """

    def __init__(self, router: RouterGNN, ridge_lambda: float = 1.0, device: str = "cpu"):
        self.router = router
        self.ridge_lambda = float(ridge_lambda)
        self.device = torch.device(device)

    @torch.no_grad()
    def calibrate(
        self,
        agent_spec: Dict[str, Any],
        probe_graphs: Sequence[HeteroData],
        base_probe_f1: torch.Tensor | Sequence[Sequence[float]],
        new_agent_probe_f1: torch.Tensor | Sequence[float],
    ) -> EnrolledAgent:
        was_training = self.router.training
        self.router.to(self.device).eval()
        try:
            M = len(probe_graphs)
            base_f1 = (
                base_probe_f1.detach().float().to(self.device)
                if isinstance(base_probe_f1, torch.Tensor)
                else torch.tensor(base_probe_f1, dtype=torch.float32, device=self.device)
            )
            new_f1 = (
                new_agent_probe_f1.detach().float().to(self.device).reshape(-1)
                if isinstance(new_agent_probe_f1, torch.Tensor)
                else torch.tensor(list(new_agent_probe_f1), dtype=torch.float32, device=self.device)
            )

            q_feats: List[torch.Tensor] = []
            target_logits: List[torch.Tensor] = []

            # Fit global slope alpha: logit ≈ alpha * f1 + beta_m across base agents
            all_f1_centered = []
            all_logit_centered = []
            per_probe_means = []

            for m, g in enumerate(probe_graphs):
                enc = self.router.encode_graph(g.to(self.device))
                q_feats.append(enc["qh"][0].detach())  # [H]
                raw_l = enc["raw_logits"].detach()     # [A]
                f1_m = base_f1[m]                      # [A]
                all_f1_centered.append(f1_m - f1_m.mean())
                all_logit_centered.append(raw_l - raw_l.mean())
                per_probe_means.append((f1_m.mean(), raw_l.mean()))

            fc = torch.cat(all_f1_centered, dim=0)
            lc = torch.cat(all_logit_centered, dim=0)
            slope = float(((fc * lc).sum() / (fc.pow(2).sum() + 1e-4)).clamp(min=1e-3, max=10.0).item())

            for m in range(M):
                mu_f1, mu_l = per_probe_means[m]
                target_logits.append(mu_l + slope * (new_f1[m] - mu_f1))

            Q = torch.stack(q_feats, dim=0)                              # [M, H]
            ones = torch.ones((M, 1), device=self.device, dtype=Q.dtype)
            Phi = torch.cat([Q, ones], dim=1)                            # [M, H+1]
            y = torch.stack(target_logits, dim=0)                        # [M]

            # Closed-form Ridge: w = (Phi^T Phi + lambda I)^{-1} Phi^T y
            H1 = Phi.size(1)
            reg = self.ridge_lambda * torch.eye(H1, device=self.device, dtype=Q.dtype)
            reg[-1, -1] = 1e-4  # minimal penalty on intercept
            lhs = torch.matmul(Phi.transpose(0, 1), Phi) + reg
            rhs = torch.matmul(Phi.transpose(0, 1), y)
            w = torch.linalg.solve(lhs, rhs)                             # [H+1]

            # Also build a warm-start node_embedding so graph_ops can still attach the node
            base_names = [str(a) for a in getattr(probe_graphs[0], "agent_names", [])]
            X_base = torch.stack([g["agent"].x.detach().float().to(self.device) for g in probe_graphs], dim=0).mean(dim=0)
            aid = str(agent_spec["id"])
            role = str(agent_spec.get("role") or extract_role_id(aid))
            _, w_0 = _warmstart_weights(new_f1, base_f1, role, base_names)
            v_ws = torch.matmul(w_0, X_base)

            probe_qids = [qid_md5(getattr(g, "question_text", "") or "") for g in probe_graphs]
            probe_f1_list = [round(float(x), 6) for x in new_f1.detach().cpu().tolist()]

            return EnrolledAgent(
                agent_id=aid,
                role=role,
                backbone_id=str(agent_spec.get("backbone_id") or extract_backbone_id(aid)),
                prompt=str(agent_spec.get("prompt", "")),
                model=str(agent_spec.get("model", "")),
                top_k=int(agent_spec.get("top_k", 30)),
                node_embedding=v_ws.cpu(),
                closed_form_weights=w.cpu(),
                probe_qids=probe_qids,
                probe_f1_scores=probe_f1_list,
                per_type_f1=_compute_per_type_f1(probe_graphs, probe_f1_list),
                calibration_method="closed_form",
                calibration_meta={
                    "num_probes": M,
                    "ridge_lambda": self.ridge_lambda,
                    "fitted_slope": round(slope, 4),
                    "probe_mean_f1": round(float(new_f1.mean().item()), 6),
                },
            )
        finally:
            self.router.train(was_training)

    @torch.no_grad()
    def predict_logit(self, data: HeteroData, entry: EnrolledAgent) -> torch.Tensor:
        """Predict scalar raw logit for a closed-form calibrated agent on ``data``."""
        if entry.closed_form_weights is None:
            raise ValueError(f"EnrolledAgent '{entry.agent_id}' has no closed_form_weights.")
        enc = self.router.encode_graph(data.to(self.device))
        qh = enc["qh"][0]  # [H]
        w = entry.closed_form_weights.to(self.device)
        return torch.dot(qh, w[:-1]) + w[-1]
