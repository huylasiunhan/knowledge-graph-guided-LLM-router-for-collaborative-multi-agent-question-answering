# -*- coding: utf-8 -*-
"""
RouterGNN (dataset-aware type vocab, dynamic agent count)

- Backward-compatible with existing ``router.ckpt.pt`` state dicts.
- Supports arbitrary numbers of backbones/roles/agents at both train and eval time.
- Returns original keys plus ``raw_logits`` (pre-instance-norm logits used by
  few-shot agent calibration).
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv, Linear

from agentrouter_train.config import REPO_ROOT


class RouterGNN(nn.Module):
    """
    Knowledge-graph-guided heterogeneous router:
      - Message passing over (question, entity, agent) via HGTConv
      - Main logits: ``tanh(head_q(q) * head_a(a)) -> scorer -> raw_logits``
      - Task logits: ``tanh(head_t(t) * head_a(a)) -> scorer_t -> task_logits``
      - Works natively with variable agent counts ``A`` (supports dynamic injection
        of newly onboarded agents without changing router weights).
    """

    DEFAULT_BB_VOCAB = ["gpt_oss_20b", "llama3_8b_lite", "mixtral_8x7b", "qwen2p5_7b_turbo"]
    DEFAULT_ROLE_VOCAB = ["cot", "mad", "raw", "react_reflect", "sc", "summary"]

    DEFAULT_TYPE_VOCAB = [
        "comparison::Location", "comparison::Time", "comparison::Boolean", "comparison::Person", "comparison::Relation",
        "inference::Location", "inference::Time", "inference::Boolean", "inference::Person", "inference::Relation",
        "compositional::Location", "compositional::Time", "compositional::Boolean", "compositional::Person", "compositional::Relation",
        "bridge_comparison::Location", "bridge_comparison::Time", "bridge_comparison::Boolean", "bridge_comparison::Person", "bridge_comparison::Relation",
    ]

    def __init__(
        self,
        in_dim: int,
        hid_dim: int,
        num_layers: int,
        metadata,
        dropout: float = 0.2,
        num_backbones: Optional[int] = None,
        num_roles: Optional[int] = None,
        id_residual_weight: float = 0.5,
        bb_vocab: Optional[List[str]] = None,
        role_vocab: Optional[List[str]] = None,
        logit_noise_std: float = 0.0,
        type_vocab: Optional[List[str]] = None,
        use_instance_norm: bool = False,
        type_label_smoothing: float = 0.05,
        dataset_name: Optional[str] = None,
        type_vocab_path: Optional[str] = None,
    ):
        super().__init__()

        # Resolve dynamic backbone/role vocabularies cleanly
        if bb_vocab is not None:
            bb_vocab_list = list(bb_vocab)
            resolved_bb = len(bb_vocab_list)
        elif num_backbones is not None:
            resolved_bb = int(num_backbones)
            bb_vocab_list = (
                list(self.DEFAULT_BB_VOCAB)
                if resolved_bb == len(self.DEFAULT_BB_VOCAB)
                else [f"bb_{i}" for i in range(resolved_bb)]
            )
        else:
            bb_vocab_list = list(self.DEFAULT_BB_VOCAB)
            resolved_bb = len(bb_vocab_list)

        if role_vocab is not None:
            role_vocab_list = list(role_vocab)
            resolved_roles = len(role_vocab_list)
        elif num_roles is not None:
            resolved_roles = int(num_roles)
            role_vocab_list = (
                list(self.DEFAULT_ROLE_VOCAB)
                if resolved_roles == len(self.DEFAULT_ROLE_VOCAB)
                else [f"role_{i}" for i in range(resolved_roles)]
            )
        else:
            role_vocab_list = list(self.DEFAULT_ROLE_VOCAB)
            resolved_roles = len(role_vocab_list)

        self.in_dim = int(in_dim)
        self.hid_dim = int(hid_dim)
        self.num_layers = int(num_layers)
        self.num_backbones = max(1, resolved_bb)
        self.num_roles = max(1, resolved_roles)
        self.num_agents = self.num_backbones * self.num_roles
        self.logit_noise_std = float(logit_noise_std)
        self.use_instance_norm = bool(use_instance_norm)
        self.type_label_smoothing = float(type_label_smoothing)

        self._bb_vocab_list = bb_vocab_list
        self._role_vocab_list = role_vocab_list

        # Resolve type vocabulary by priority
        if type_vocab is not None:
            _type_vocab_list = list(type_vocab)
        elif dataset_name is not None:
            _type_vocab_list = self._load_type_vocab_from_dataset(dataset_name, type_vocab_path)
        else:
            _type_vocab_list = list(self.DEFAULT_TYPE_VOCAB)

        _type_vocab_list = self._dedup_preserve_order([self._norm_type_name(t) for t in _type_vocab_list])
        if not _type_vocab_list:
            print("[RouterGNN][WARN] Empty type vocab; fallback to DEFAULT_TYPE_VOCAB.")
            _type_vocab_list = list(self.DEFAULT_TYPE_VOCAB)

        self._type_vocab_list = _type_vocab_list
        self._type_vocab_norm = [self._norm_type_name(t) for t in self._type_vocab_list]
        self._type_index = {t: i for i, t in enumerate(self._type_vocab_norm)}
        self.num_tasks = len(self._type_vocab_list)

        # Input projections
        self.lin_q = Linear(in_dim, hid_dim)
        self.lin_e = Linear(in_dim, hid_dim)
        self.lin_a = Linear(in_dim, hid_dim)

        # HGT message passing stack
        self.convs = nn.ModuleList([
            HGTConv(in_channels=hid_dim, out_channels=hid_dim, metadata=metadata, heads=2)
            for _ in range(num_layers)
        ])

        # Legacy checkpoint-compatible buffers/modules (unused in forward)
        self.bb_emb = nn.Embedding(self.num_backbones, hid_dim)
        self.role_emb = nn.Embedding(self.num_roles, hid_dim)
        self.agent_fuse = nn.Sequential(nn.Linear(hid_dim * 3, hid_dim), nn.ReLU(), nn.Linear(hid_dim, hid_dim))
        self.film_gamma = nn.Linear(hid_dim, hid_dim)
        self.film_beta = nn.Linear(hid_dim, hid_dim)
        self.role_bias = nn.Embedding(self.num_roles, 1)
        self.agent_bias = nn.Embedding(self.num_agents, 1)
        nn.init.zeros_(self.agent_bias.weight)
        self.id_residual_weight = nn.Parameter(torch.tensor(float(id_residual_weight)))
        self.bb_center_alpha = nn.Parameter(torch.tensor(0.30))
        self.role_center_alpha = nn.Parameter(torch.tensor(0.30))
        self.bb_gate_head = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, self.num_backbones))
        self.role_gate_head = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, self.num_roles))
        self.ln_agent = nn.LayerNorm(hid_dim)

        # Main routing head (q ⊙ a)
        self.dropout = nn.Dropout(p=dropout)
        self.head_q = nn.Linear(hid_dim, hid_dim)
        self.head_a = nn.Linear(hid_dim, hid_dim)
        self.scorer = nn.Linear(hid_dim, 1)

        # Task/type routing head (t ⊙ a)
        self.type_emb = nn.Embedding(self.num_tasks, hid_dim)
        self.type_proj = nn.Linear(hid_dim, hid_dim)
        self.head_t = nn.Linear(hid_dim, hid_dim)
        self.scorer_t = nn.Linear(hid_dim, 1)

        # Legacy skill placeholders
        self.task_head = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.GELU(), nn.Linear(hid_dim, self.num_tasks))
        self._agent_task_skill_raw = nn.Parameter(torch.zeros(self.num_agents, self.num_tasks))
        self._bb_task_skill_raw = nn.Parameter(torch.zeros(self.num_backbones, self.num_tasks))
        nn.init.normal_(self._agent_task_skill_raw, mean=0.0, std=0.02)
        nn.init.normal_(self._bb_task_skill_raw, mean=0.0, std=0.02)
        self.softplus = nn.Softplus()

        self._convs_on_cpu = False

    # ---------------- utils ----------------
    @staticmethod
    def _norm(s: str) -> str:
        s = (s or "").strip().lower()
        return re.sub(r"[\s\-]+", "_", s)

    @staticmethod
    def _norm_type_name(s: str) -> str:
        return (s or "").strip().lower()

    @staticmethod
    def _dedup_preserve_order(items: List[str]) -> List[str]:
        seen = set()
        out = []
        for x in items:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    def _load_type_vocab_from_dataset(self, dataset_name: str, path_override: Optional[str] = None) -> List[str]:
        ds = (dataset_name or "").strip()
        if not ds:
            print("[RouterGNN][WARN] Empty dataset_name; using DEFAULT_TYPE_VOCAB.")
            return list(self.DEFAULT_TYPE_VOCAB)

        candidates = (
            [path_override]
            if path_override
            else [
                os.path.join("prompts", f"{ds}.json"),
                os.path.join(REPO_ROOT, "prompts", f"{ds}.json"),
            ]
        )
        path = next((p for p in candidates if p and os.path.isfile(p)), candidates[0])
        try:
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except FileNotFoundError:
            print(f"[RouterGNN][WARN] Type file not found: {path}; using DEFAULT_TYPE_VOCAB.")
            return list(self.DEFAULT_TYPE_VOCAB)
        except Exception as e:
            print(f"[RouterGNN][WARN] Failed to load {path}: {e}; using DEFAULT_TYPE_VOCAB.")
            return list(self.DEFAULT_TYPE_VOCAB)

        if isinstance(obj, list) and all(isinstance(x, str) for x in obj):
            return obj
        if isinstance(obj, dict):
            for key in ("type_vocab", "types", "labels"):
                val = obj.get(key)
                if isinstance(val, list) and all(isinstance(x, str) for x in val):
                    return val
        print(f"[RouterGNN][WARN] Unsupported type JSON in {path}; using DEFAULT_TYPE_VOCAB.")
        return list(self.DEFAULT_TYPE_VOCAB)

    def _parse_bb_role_id(self, name: str, bb2id: dict, role2id: dict) -> Tuple[int, int]:
        m = re.match(r"^backbone::(.+?)::agent::(.+)$", self._norm(name))
        if not m:
            raise ValueError(f"Agent name format error: {name}")
        bb = self._norm(m.group(1))
        role = self._norm(m.group(2))
        if bb not in bb2id:
            raise KeyError(f"Backbone '{bb}' not in vocab {list(bb2id.keys())}")
        if role not in role2id:
            raise KeyError(f"Role '{role}' not in vocab {list(role2id.keys())}")
        return bb2id[bb], role2id[role]

    def _apply_dropout_dict(self, x_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: self.dropout(v) for k, v in x_dict.items()}

    def _run_convs(self, x_dict: Dict[str, torch.Tensor], edge_index_dict, device_str: str) -> Dict[str, torch.Tensor]:
        try:
            out = x_dict
            for conv in self.convs:
                out = conv(out, edge_index_dict)
                out = self._apply_dropout_dict(out)
            return out
        except NotImplementedError:
            if device_str == "mps":
                if not self._convs_on_cpu:
                    self.convs.to("cpu")
                    self._convs_on_cpu = True
                    print("[RouterGNN] HGTConv fallback to CPU for MPS.")
                x_cpu = {k: v.cpu() for k, v in x_dict.items()}
                ei_cpu = {k: v.cpu() for k, v in edge_index_dict.items()}
                out_cpu = x_cpu
                for conv in self.convs:
                    out_cpu = conv(out_cpu, ei_cpu)
                    out_cpu = self._apply_dropout_dict(out_cpu)
                return {k: v.to(device_str) for k, v in out_cpu.items()}
            raise

    def resolve_type_id(self, raw_type: Optional[str]) -> Optional[int]:
        if isinstance(raw_type, str) and raw_type.strip():
            return self._type_index.get(self._norm_type_name(raw_type), None)
        return None

    # ---------------- forward ----------------
    def encode_graph(self, data: HeteroData) -> Dict[str, Any]:
        """
        Run full forward pass and return intermediate node embeddings alongside logits.
        Useful for closed-form calibration and representation diagnostics.
        """
        dev = data["question"].x.device
        device_str = dev.type

        x_dict = {
            "question": self.lin_q(data["question"].x),
            "entity": self.lin_e(data["entity"].x),
            "agent": self.lin_a(data["agent"].x),
        }
        x_dict = self._run_convs(x_dict, data.edge_index_dict, device_str=device_str)

        q = x_dict["question"]          # [1, H]
        a = x_dict["agent"]             # [A, H]
        qh = self.head_q(q).expand_as(a)  # [A, H]
        ah = self.head_a(a)             # [A, H]
        h = self.dropout(torch.tanh(qh * ah))
        raw_logits = self.scorer(h).squeeze(-1)  # [A]

        type_id = self.resolve_type_id(getattr(data, "question_type", None))
        if type_id is not None:
            t_vec = self.type_emb(torch.tensor([type_id], device=dev)).squeeze(0)
        else:
            t_vec = self.type_proj(q.squeeze(0))

        th = self.head_t(t_vec).unsqueeze(0).expand_as(ah)
        ht = self.dropout(torch.tanh(th * ah))
        task_logits = self.scorer_t(ht).squeeze(-1)
        p_task = torch.softmax(task_logits, dim=-1)

        logits = raw_logits
        if self.use_instance_norm and logits.numel() > 1:
            mu = logits.mean()
            sigma = logits.std(unbiased=False) + 1e-6
            logits = (logits - mu) / sigma

        if self.training and self.logit_noise_std > 0.0:
            logits = logits + torch.randn_like(logits) * self.logit_noise_std

        g_bb = torch.zeros(self.num_backbones, device=dev)
        g_ro = torch.zeros(self.num_roles, device=dev)

        return {
            "logits": logits,
            "raw_logits": raw_logits,
            "task_logits": task_logits,
            "p_task": p_task,
            "gate_bb": g_bb,
            "gate_role": g_ro,
            "type_id": int(type_id) if type_id is not None else None,
            "q_emb": q,
            "e_emb": x_dict["entity"],
            "a_emb": a,
            "qh": qh,
            "ah": ah,
            "t_vec": t_vec,
        }

    def forward(self, data: HeteroData) -> Dict[str, Any]:
        out = self.encode_graph(data)
        return {
            "logits": out["logits"],
            "raw_logits": out["raw_logits"],
            "task_logits": out["task_logits"],
            "p_task": out["p_task"],
            "gate_bb": out["gate_bb"],
            "gate_role": out["gate_role"],
            "type_id": out["type_id"],
        }
