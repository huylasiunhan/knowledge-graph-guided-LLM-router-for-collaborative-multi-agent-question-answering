# -*- coding: utf-8 -*-
"""
Smart Probe Set Selection (D_probe) for Few-Shot Agent Onboarding.

Selects a compact, high-information subset of M questions (typically M = 20..80)
from the base pool so that scoring a brand-new agent on only M questions accurately
reveals its strengths and weaknesses across question types and reasoning patterns.

Supported selection strategies:
  - ``"stratified_variance_diverse"`` (recommended default):
      1. Stratifies budget evenly across ``question_type`` classes.
      2. Scores each candidate by its inter-agent F1 variance (filtering out trivial
         all-right or impossible all-wrong questions that carry zero discriminative signal).
      3. Greedily selects anchors balancing normalized variance and semantic cosine
         diversity over ``data["question"].x`` (MMR / farthest-point selection).
  - ``"stratified"``: uniform random selection stratified by ``question_type``.
  - ``"random"``: uniform random baseline.
"""

from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from agentrouter_train.inference.cache_store import AnswerCacheStore
from agentrouter_train.inference.prompts import qid_md5
from agentrouter_train.text_utils import f1_score


def _norm_qtype(raw: Optional[str]) -> str:
    if isinstance(raw, str) and raw.strip():
        return raw.strip().lower()
    return "__unknown__"


def _allocate_stratified_quotas(type_counts: Dict[str, int], total_budget: int) -> Dict[str, int]:
    """Distribute ``total_budget`` across question types as evenly as capacity allows."""
    types = sorted(type_counts.keys())
    if not types or total_budget <= 0:
        return {}

    quotas = {t: 0 for t in types}
    remaining = min(int(total_budget), sum(type_counts.values()))
    active = [t for t in types if type_counts[t] > 0]

    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        next_active = []
        for t in active:
            if remaining <= 0:
                break
            cap = type_counts[t] - quotas[t]
            take = min(share, cap, remaining)
            quotas[t] += take
            remaining -= take
            if quotas[t] < type_counts[t]:
                next_active.append(t)
        active = next_active

    return quotas


def _greedy_variance_diverse_pick(
    candidates: List[Dict[str, Any]],
    quota: int,
    diversity_weight: float = 0.45,
) -> List[Dict[str, Any]]:
    """
    Maximal Marginal Relevance (MMR) style greedy selection combining:
      - Inter-agent F1 variance (discriminative power)
      - Minimum cosine distance to already-selected probe questions (semantic coverage)
    """
    if quota <= 0 or not candidates:
        return []
    if len(candidates) <= quota:
        return list(candidates)

    variances = torch.tensor([float(c["f1_var"]) for c in candidates], dtype=torch.float32)
    v_max = float(variances.max().item())
    v_min = float(variances.min().item())
    if v_max > v_min + 1e-12:
        norm_var = (variances - v_min) / (v_max - v_min)
    else:
        norm_var = torch.ones_like(variances)

    embs = torch.stack([c["q_emb"] for c in candidates], dim=0)  # [N, D]
    embs = F.normalize(embs, p=2, dim=-1)
    sim_mat = torch.matmul(embs, embs.transpose(0, 1)).clamp(-1.0, 1.0)  # [N, N]

    selected_idxs: List[int] = []
    chosen_mask = torch.zeros(len(candidates), dtype=torch.bool)

    # First pick: highest discriminative variance (tie-break deterministically by qid)
    first_idx = int(torch.argmax(norm_var).item())
    selected_idxs.append(first_idx)
    chosen_mask[first_idx] = True

    while len(selected_idxs) < quota:
        max_sim_to_selected = sim_mat[:, selected_idxs].max(dim=1).values  # [N]
        diversity = (1.0 - max_sim_to_selected) * 0.5  # map [-1, 1] -> [0, 1]
        score = (1.0 - diversity_weight) * norm_var + diversity_weight * diversity
        score = score.masked_fill(chosen_mask, -1e9)
        nxt = int(torch.argmax(score).item())
        selected_idxs.append(nxt)
        chosen_mask[nxt] = True

    return [candidates[i] for i in selected_idxs]


def select_probe_set(
    graphs: Sequence[Any],
    cache_store: Optional[AnswerCacheStore] = None,
    base_agent_ids: Optional[Sequence[str]] = None,
    num_probes: int = 40,
    strategy: str = "stratified_variance_diverse",
    diversity_weight: float = 0.45,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Select a compact probe set of ``num_probes`` questions from ``graphs``.

    Returns a JSON-serializable metadata dict containing:
      - ``probe_qids``: ordered list of selected 12-char MD5 question IDs
      - ``strategy``, ``num_probes``, ``seed``
      - ``per_type_counts``: breakdown of selected probes by ``question_type``
      - ``mean_f1_variance``: average inter-agent F1 variance across selected probes
      - ``items``: per-probe metadata (``qid_md5``, ``question_type``, ``f1_var``, ``mean_f1``)
    """
    if strategy not in ("stratified_variance_diverse", "stratified", "random"):
        raise ValueError(f"Unsupported probe selection strategy: {strategy}")

    rng = random.Random(int(seed))
    candidates: List[Dict[str, Any]] = []
    seen_qids = set()

    for idx, g in enumerate(graphs):
        q_text = getattr(g, "question_text", None)
        gold = getattr(g, "answer_text", None)
        if not isinstance(q_text, str) or not q_text.strip():
            continue
        md = qid_md5(q_text)
        if md in seen_qids:
            continue
        seen_qids.add(md)

        agents = list(base_agent_ids) if base_agent_ids is not None else [str(a) for a in (getattr(g, "agent_names", None) or [])]
        f1_vals: List[float] = []
        if cache_store is not None and isinstance(gold, str) and agents:
            for aid in agents:
                ans = cache_store.get(md, aid, default="") or ""
                f1_vals.append(float(f1_score(ans, gold)))

        if len(f1_vals) >= 2:
            t = torch.tensor(f1_vals, dtype=torch.float32)
            f1_var = float(t.var(unbiased=False).item())
            mean_f1 = float(t.mean().item())
        elif len(f1_vals) == 1:
            f1_var = 0.0
            mean_f1 = float(f1_vals[0])
        else:
            f1_var = 0.0
            mean_f1 = 0.0

        q_emb = g["question"].x.detach().float().cpu().reshape(-1)
        candidates.append({
            "graph_idx": idx,
            "qid_md5": md,
            "question_type": _norm_qtype(getattr(g, "question_type", None)),
            "f1_var": f1_var,
            "mean_f1": mean_f1,
            "q_emb": q_emb,
        })

    if not candidates:
        raise ValueError("No valid graphs with question_text found to build probe set.")

    budget = min(int(num_probes), len(candidates))

    if strategy == "random":
        pool = list(candidates)
        rng.shuffle(pool)
        selected = pool[:budget]
    else:
        by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in candidates:
            by_type[c["question_type"]].append(c)

        quotas = _allocate_stratified_quotas({t: len(v) for t, v in by_type.items()}, budget)
        selected = []
        for t in sorted(by_type.keys()):
            q_t = quotas.get(t, 0)
            if q_t <= 0:
                continue
            bucket = list(by_type[t])
            if strategy == "stratified":
                rng.shuffle(bucket)
                selected.extend(bucket[:q_t])
            else:
                # Prefer candidates with strictly positive variance when enough exist
                informative = [c for c in bucket if c["f1_var"] > 1e-8]
                if len(informative) >= q_t:
                    picked = _greedy_variance_diverse_pick(informative, q_t, diversity_weight=diversity_weight)
                else:
                    picked = list(informative)
                    picked_qids = {c["qid_md5"] for c in picked}
                    rest = [c for c in bucket if c["qid_md5"] not in picked_qids]
                    picked.extend(_greedy_variance_diverse_pick(rest, q_t - len(picked), diversity_weight=1.0))
                selected.extend(picked)

    per_type_counts: Dict[str, int] = defaultdict(int)
    for c in selected:
        per_type_counts[c["question_type"]] += 1

    mean_var = sum(c["f1_var"] for c in selected) / max(len(selected), 1)

    return {
        "strategy": strategy,
        "num_probes": len(selected),
        "seed": int(seed),
        "diversity_weight": float(diversity_weight),
        "mean_f1_variance": round(mean_var, 6),
        "per_type_counts": dict(sorted(per_type_counts.items())),
        "probe_qids": [c["qid_md5"] for c in selected],
        "items": [
            {
                "qid_md5": c["qid_md5"],
                "question_type": c["question_type"],
                "f1_var": round(c["f1_var"], 6),
                "mean_f1": round(c["mean_f1"], 6),
            }
            for c in selected
        ],
    }


def save_probe_set(probe_obj: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(probe_obj, f, ensure_ascii=False, indent=2)


def load_probe_set(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, list):
        return {"probe_qids": [str(x) for x in obj], "num_probes": len(obj), "strategy": "custom"}
    if not isinstance(obj, dict) or "probe_qids" not in obj:
        raise ValueError(f"Invalid probe set JSON at {path}: missing 'probe_qids'.")
    return obj


def extract_probe_graphs(
    graphs: Sequence[Any],
    probe_qids: Sequence[str],
) -> List[Any]:
    """Filter and order ``graphs`` to match ``probe_qids`` exactly."""
    by_qid: Dict[str, Any] = {}
    for g in graphs:
        q_text = getattr(g, "question_text", None)
        if isinstance(q_text, str) and q_text.strip():
            md = qid_md5(q_text)
            if md not in by_qid:
                by_qid[md] = g

    ordered: List[Any] = []
    missing: List[str] = []
    for qid in probe_qids:
        if qid in by_qid:
            ordered.append(by_qid[qid])
        else:
            missing.append(qid)
    if missing:
        print(f"[ProbeSet][Warn] {len(missing)}/{len(probe_qids)} probe_qids not found in provided graphs.")
    return ordered
