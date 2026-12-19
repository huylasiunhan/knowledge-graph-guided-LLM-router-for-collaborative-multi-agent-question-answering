# -*- coding: utf-8 -*-
"""
Shared pytest fixtures and realistic synthetic KG-QA dataset builders.

The synthetic benchmark models 4 question types (2wiki-style) and 4 backbones x 3 roles = 12 agents
with clear domain specialization so tests verify both engineering correctness AND actual
few-shot onboarding gains when holding out a specialist backbone (LOBO).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

import pytest
import torch
from torch_geometric.data import HeteroData

from agentrouter_train.inference.cache_store import AnswerCacheStore
from agentrouter_train.inference.prompts import qid_md5


QTYPES = ["comparison", "inference", "compositional", "bridge_comparison"]
BACKBONES = [
    "BACKBONE::bb_alpha",       # strong on comparison
    "BACKBONE::bb_beta",        # strong on inference
    "BACKBONE::bb_gamma",       # strong on compositional
    "BACKBONE::bb_specialist",  # held-out specialist: dominant on bridge_comparison
]
ROLES = ["raw", "cot", "mad"]

# Ground-truth probability of exact correct answer per (backbone, question_type)
BB_TYPE_ACC = {
    "BACKBONE::bb_alpha":      {"comparison": 0.95, "inference": 0.20, "compositional": 0.20, "bridge_comparison": 0.15},
    "BACKBONE::bb_beta":       {"comparison": 0.20, "inference": 0.95, "compositional": 0.20, "bridge_comparison": 0.15},
    "BACKBONE::bb_gamma":      {"comparison": 0.20, "inference": 0.20, "compositional": 0.95, "bridge_comparison": 0.15},
    "BACKBONE::bb_specialist": {"comparison": 0.25, "inference": 0.25, "compositional": 0.25, "bridge_comparison": 0.98},
}


def build_synthetic_dataset(
    n_train: int = 48,
    n_val: int = 16,
    n_test: int = 24,
    dim: int = 32,
    cache_path: str | None = None,
    seed: int = 123,
) -> Dict[str, Any]:
    """
    Build deterministic synthetic HeteroData train/val/test splits + AnswerCacheStore.
    """
    g_rng = torch.Generator().manual_seed(seed)

    # Distinct prototype embeddings for each question type and each agent
    type_protos = {
        qt: torch.nn.functional.normalize(torch.randn(dim, generator=g_rng), p=2, dim=0)
        for qt in QTYPES
    }
    agent_ids = [f"{bb}::AGENT::{role}" for bb in BACKBONES for role in ROLES]
    agent_embs = torch.nn.functional.normalize(
        torch.randn(len(agent_ids), dim, generator=g_rng), p=2, dim=-1
    )

    cache_store = AnswerCacheStore(cache_path, auto_load=False)
    cache_rows: List[Tuple[str, str, str]] = []

    def _make_split(n: int, prefix: str) -> List[HeteroData]:
        graphs: List[HeteroData] = []
        for i in range(n):
            qt = QTYPES[i % len(QTYPES)]
            q_text = f"{prefix} question {i} about {qt} topic {i // len(QTYPES)}"
            gold = f"Entity_{prefix}_{i}"
            wrong = f"Wrong_{prefix}_{i}"
            md = qid_md5(q_text)

            q_vec = torch.nn.functional.normalize(
                type_protos[qt] + 0.15 * torch.randn(dim, generator=g_rng), p=2, dim=0
            )
            num_ent = 6
            ent_x = torch.nn.functional.normalize(
                type_protos[qt].unsqueeze(0) + 0.35 * torch.randn(num_ent, dim, generator=g_rng),
                p=2,
                dim=-1,
            )

            data = HeteroData()
            data["question"].x = q_vec.unsqueeze(0)
            data["entity"].x = ent_x
            data["agent"].x = agent_embs.clone()

            # Question <-> Entity (q_ref)
            q_src = torch.zeros(3, dtype=torch.long)
            q_dst = torch.tensor([0, 1, 2], dtype=torch.long)
            data[("question", "q_ref", "entity")].edge_index = torch.stack([q_src, q_dst], dim=0)
            data[("entity", "q_ref", "question")].edge_index = torch.stack([q_dst, q_src], dim=0)

            # Entity <-> Entity (rel)
            e_src = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
            e_dst = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
            data[("entity", "co_occur", "entity")].edge_index = torch.stack([e_src, e_dst], dim=0)

            # Question <-> Agent
            A = len(agent_ids)
            qa_src = torch.zeros(A, dtype=torch.long)
            qa_dst = torch.arange(A, dtype=torch.long)
            data[("question", "q2agent", "agent")].edge_index = torch.stack([qa_src, qa_dst], dim=0)
            data[("question", "q2agent", "agent")].trainable_mask = torch.ones(A, dtype=torch.uint8)
            data[("agent", "q2agent_rev", "question")].edge_index = torch.stack([qa_dst, qa_src], dim=0)
            data[("agent", "q2agent_rev", "question")].trainable_mask = torch.ones(A, dtype=torch.uint8)

            # Agent <-> Entity (manages / managed_by)
            man_s, man_d = [], []
            for a_idx, aid in enumerate(agent_ids):
                role_idx = a_idx % len(ROLES)
                for offset in range(3):
                    man_s.append(a_idx)
                    man_d.append((role_idx + offset) % num_ent)
            data[("agent", "manages", "entity")].edge_index = torch.tensor([man_s, man_d], dtype=torch.long)
            data[("agent", "manages", "entity")].trainable_mask = torch.zeros(len(man_s), dtype=torch.uint8)
            data[("entity", "managed_by", "agent")].edge_index = torch.tensor([man_d, man_s], dtype=torch.long)
            data[("entity", "managed_by", "agent")].trainable_mask = torch.zeros(len(man_s), dtype=torch.uint8)

            data.agent_names = list(agent_ids)
            data.entity_names = [f"E{k}" for k in range(num_ent)]
            data.question_text = q_text
            data.answer_text = gold
            data.question_type = qt
            data.example_id = i + 1

            # Populate deterministic specialist-structured answers
            for bb in BACKBONES:
                p_acc = BB_TYPE_ACC[bb][qt]
                for r_i, role in enumerate(ROLES):
                    aid = f"{bb}::AGENT::{role}"
                    # Slight role tie-breaker: cot slightly stronger
                    p_eff = min(0.99, p_acc + (0.03 if role == "cot" else 0.0))
                    draw = float(torch.rand((), generator=g_rng).item())
                    ans = gold if draw < p_eff else wrong
                    cache_rows.append((md, aid, ans))

            graphs.append(data)
        return graphs

    train_graphs = _make_split(n_train, "train")
    val_graphs = _make_split(n_val, "val")
    test_graphs = _make_split(n_test, "test")
    cache_store.put_many(cache_rows, flush=bool(cache_path))

    return {
        "train": train_graphs,
        "val": val_graphs,
        "test": test_graphs,
        "cache_store": cache_store,
        "agent_ids": agent_ids,
        "metadata": (list(train_graphs[0].node_types), list(train_graphs[0].edge_types)),
        "dim": dim,
    }


@pytest.fixture
def synthetic_env(tmp_path):
    cache_path = os.path.join(str(tmp_path), "agent_answers_cache.jsonl")
    ds = build_synthetic_dataset(
        n_train=48,
        n_val=16,
        n_test=24,
        dim=32,
        cache_path=cache_path,
        seed=42,
    )
    ds["tmp_path"] = tmp_path
    ds["cache_path"] = cache_path
    return ds
