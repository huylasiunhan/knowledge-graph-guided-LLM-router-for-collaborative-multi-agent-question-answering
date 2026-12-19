# -*- coding: utf-8 -*-
"""
In-RAM HeteroData graph manipulation utilities for:
  1. Filtering out held-out backbones / agents (Leave-One-Backbone-Out experiments)
     without rebuilding ``.pt`` files.
  2. Dynamically injecting newly enrolled agents (node features + q2agent + manages edges)
     into existing ``HeteroData`` graphs at inference / calibration time.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Set, Tuple

import torch
from torch_geometric.data import HeteroData

from agentrouter_train.config import extract_backbone_id, extract_role_id, normalize_name
from agentrouter_train.onboarding.registry import EnrolledAgent


def _clone_hetero(data: HeteroData) -> HeteroData:
    """Safe deep clone of a PyG HeteroData graph preserving custom Python attributes."""
    cloned = data.clone()
    for attr in ("agent_names", "entity_names", "question_text", "answer_text", "question_type", "sample_id", "example_id", "meta"):
        if hasattr(data, attr):
            val = getattr(data, attr)
            if isinstance(val, list):
                setattr(cloned, attr, list(val))
            elif isinstance(val, dict):
                setattr(cloned, attr, dict(val))
            else:
                setattr(cloned, attr, val)
    return cloned


def filter_graph_agents(
    data: HeteroData,
    keep_agents: Optional[Iterable[str]] = None,
    exclude_agents: Optional[Iterable[str]] = None,
    exclude_backbones: Optional[Iterable[str]] = None,
    clone: bool = True,
) -> HeteroData:
    """
    Return a HeteroData graph containing only the surviving subset of agent nodes,
    remapping all agent-incident edge indices (``q2agent``, ``q2agent_rev``,
    ``manages``, ``managed_by``, etc.) and preserving ``trainable_mask`` when present.
    """
    g = _clone_hetero(data) if clone else data
    agent_names: List[str] = [str(a) for a in (getattr(g, "agent_names", None) or [])]
    num_agents = int(g["agent"].x.size(0))
    if len(agent_names) != num_agents:
        raise ValueError(f"agent_names length ({len(agent_names)}) != data['agent'].x rows ({num_agents}).")

    keep_set: Optional[Set[str]] = set(keep_agents) if keep_agents is not None else None
    excl_agents: Set[str] = set(exclude_agents or [])
    excl_bbs: Set[str] = {normalize_name(b.replace("BACKBONE::", "").replace("backbone::", "")) for b in (exclude_backbones or [])}

    kept_old_indices: List[int] = []
    kept_names: List[str] = []
    for idx, aid in enumerate(agent_names):
        if keep_set is not None and aid not in keep_set:
            continue
        if aid in excl_agents:
            continue
        bb_raw = extract_backbone_id(aid).replace("BACKBONE::", "").replace("backbone::", "")
        if excl_bbs and normalize_name(bb_raw) in excl_bbs:
            continue
        kept_old_indices.append(idx)
        kept_names.append(aid)

    if not kept_old_indices:
        raise ValueError("filter_graph_agents removed ALL agents from graph.")

    dev = g["agent"].x.device
    old_to_new = torch.full((num_agents,), -1, dtype=torch.long, device=dev)
    for new_i, old_i in enumerate(kept_old_indices):
        old_to_new[old_i] = new_i

    keep_idx_t = torch.tensor(kept_old_indices, dtype=torch.long, device=dev)
    g["agent"].x = g["agent"].x[keep_idx_t]
    g.agent_names = kept_names

    # Remap every edge type touching "agent"
    for etype in list(g.edge_types):
        stype, rel, dtype = etype
        if stype != "agent" and dtype != "agent":
            continue
        store = g[etype]
        if not hasattr(store, "edge_index") or store.edge_index is None:
            continue
        ei = store.edge_index
        src, dst = ei[0], ei[1]
        mask = torch.ones(ei.size(1), dtype=torch.bool, device=ei.device)
        if stype == "agent":
            new_src = old_to_new[src]
            mask = mask & (new_src >= 0)
        else:
            new_src = src
        if dtype == "agent":
            new_dst = old_to_new[dst]
            mask = mask & (new_dst >= 0)
        else:
            new_dst = dst

        store.edge_index = torch.stack([new_src[mask], new_dst[mask]], dim=0)
        if hasattr(store, "trainable_mask") and store.trainable_mask is not None and store.trainable_mask.numel() == ei.size(1):
            store.trainable_mask = store.trainable_mask[mask]

    return g


def _select_managed_entities_for_new_agent(
    data: HeteroData,
    role: str,
    top_k: int,
    edge_strategy: str,
) -> List[int]:
    """
    Choose entity node indices managed by a newly injected agent without calling any LLM.

    Strategies:
      - ``"inherit_role_or_heuristic"`` (default): copy managed entities from an existing
        agent in ``data`` sharing the same normalized role; if none exist, fall back to
        ``"heuristic"``.
      - ``"heuristic"``: select entities directly linked to the question via ``q_ref``/``support``,
        padded with leading entities up to ``top_k``.
      - ``"none"``: attach no agent-entity edges (ablation baseline).
    """
    num_entities = int(data["entity"].x.size(0))
    if num_entities == 0 or edge_strategy == "none":
        return []

    k = max(1, min(int(top_k), num_entities))
    norm_role = normalize_name(role)

    # 1) Role inheritance from existing managed edges in the graph
    if edge_strategy == "inherit_role_or_heuristic" and ("agent", "manages", "entity") in data.edge_types:
        agent_names = [str(a) for a in (getattr(data, "agent_names", None) or [])]
        matching_agent_idxs = [i for i, aid in enumerate(agent_names) if extract_role_id(aid) == norm_role]
        if matching_agent_idxs:
            ei = data[("agent", "manages", "entity")].edge_index
            if ei.numel() > 0:
                src_list = ei[0].tolist()
                dst_list = ei[1].tolist()
                # Prefer exact entities of the first matching role agent (cleanest topology match)
                target_ag = matching_agent_idxs[0]
                inherited = sorted({d for s, d in zip(src_list, dst_list) if s == target_ag and 0 <= d < num_entities})
                if inherited:
                    return inherited[:k]

    # 2) Heuristic fallback: question-linked entities + remaining entities up to top_k
    chosen: List[int] = []
    seen: Set[int] = set()
    for rel in ("support", "q_ref"):
        etype = ("question", rel, "entity")
        if etype in data.edge_types:
            ei = data[etype].edge_index
            if ei.numel() > 0:
                for ent_idx in ei[1].tolist():
                    if 0 <= ent_idx < num_entities and ent_idx not in seen:
                        seen.add(ent_idx)
                        chosen.append(ent_idx)
                        if len(chosen) >= k:
                            return chosen

    for ent_idx in range(num_entities):
        if ent_idx not in seen:
            chosen.append(ent_idx)
            if len(chosen) >= k:
                break
    return chosen


def inject_enrolled_agents(
    data: HeteroData,
    enrolled_agents: Sequence[EnrolledAgent],
    edge_strategy: str = "inherit_role_or_heuristic",
    overwrite_existing: bool = False,
    clone: bool = True,
) -> HeteroData:
    """
    Dynamically attach one or more newly enrolled agents into a ``HeteroData`` graph in RAM.

    For each new agent:
      - Appends its ``node_embedding`` (shape ``[Din]``) to ``data["agent"].x``
        (if ``node_embedding`` is None, uses mean of existing agent embeddings as neutral placeholder,
        e.g., for ``InductiveRouterGNN`` which uses probe scores instead of ``agent.x``).
      - Adds ``("question", "q2agent", "agent")`` and ``("agent", "q2agent_rev", "question")`` edges.
      - Adds ``("agent", "manages", "entity")`` and ``("entity", "managed_by", "agent")`` edges
        according to ``edge_strategy``.
      - Appends ``agent_id`` to ``data.agent_names``.
    """
    g = _clone_hetero(data) if clone else data
    if not enrolled_agents:
        return g

    dev = g["agent"].x.device
    dtype = g["agent"].x.dtype
    din = int(g["agent"].x.size(-1))
    agent_names: List[str] = [str(a) for a in (getattr(g, "agent_names", None) or [])]
    name_to_idx = {n: i for i, n in enumerate(agent_names)}
    fallback_emb = g["agent"].x.mean(dim=0) if g["agent"].x.size(0) > 0 else torch.zeros(din, device=dev, dtype=dtype)

    new_embs: List[torch.Tensor] = []
    new_meta: List[Tuple[int, EnrolledAgent]] = []

    for ag in enrolled_agents:
        emb = ag.node_embedding.to(device=dev, dtype=dtype) if ag.node_embedding is not None else fallback_emb.clone()
        if emb.numel() != din:
            raise ValueError(
                f"Enrolled agent '{ag.agent_id}' embedding dim ({emb.numel()}) != graph agent dim ({din})."
            )

        if ag.agent_id in name_to_idx:
            if overwrite_existing:
                g["agent"].x[name_to_idx[ag.agent_id]] = emb
            continue

        new_idx = len(agent_names)
        agent_names.append(ag.agent_id)
        name_to_idx[ag.agent_id] = new_idx
        new_embs.append(emb)
        new_meta.append((new_idx, ag))

    if not new_embs:
        return g

    g["agent"].x = torch.cat([g["agent"].x, torch.stack(new_embs, dim=0)], dim=0)
    g.agent_names = agent_names

    # Helper to append edges cleanly
    def _append_edges(etype: Tuple[str, str, str], src_add: List[int], dst_add: List[int], trainable_val: int) -> None:
        if not src_add:
            return
        add_ei = torch.tensor([src_add, dst_add], dtype=torch.long, device=dev)
        if etype in g.edge_types and hasattr(g[etype], "edge_index") and g[etype].edge_index is not None:
            g[etype].edge_index = torch.cat([g[etype].edge_index.to(dev), add_ei], dim=1)
            if hasattr(g[etype], "trainable_mask") and g[etype].trainable_mask is not None:
                add_tm = torch.full((len(src_add),), trainable_val, dtype=g[etype].trainable_mask.dtype, device=dev)
                g[etype].trainable_mask = torch.cat([g[etype].trainable_mask.to(dev), add_tm], dim=0)
        else:
            g[etype].edge_index = add_ei
            g[etype].trainable_mask = torch.full((len(src_add),), trainable_val, dtype=torch.uint8, device=dev)

    # 1) Add q2agent / q2agent_rev edges
    q2a_src = [0 for _ in new_meta]
    q2a_dst = [idx for idx, _ in new_meta]
    _append_edges(("question", "q2agent", "agent"), q2a_src, q2a_dst, trainable_val=1)
    _append_edges(("agent", "q2agent_rev", "question"), q2a_dst, q2a_src, trainable_val=1)

    # 2) Add manages / managed_by edges (only if graph uses them or strategy != "none")
    if edge_strategy != "none":
        man_src, man_dst = [], []
        for idx, ag in new_meta:
            ent_idxs = _select_managed_entities_for_new_agent(g, ag.role, ag.top_k, edge_strategy)
            for e_i in ent_idxs:
                man_src.append(idx)
                man_dst.append(e_i)
        _append_edges(("agent", "manages", "entity"), man_src, man_dst, trainable_val=0)
        _append_edges(("entity", "managed_by", "agent"), man_dst, man_src, trainable_val=0)

    return g
