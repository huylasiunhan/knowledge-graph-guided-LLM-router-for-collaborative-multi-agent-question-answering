# -*- coding: utf-8 -*-
"""Tests for onboarding core utilities: graph_ops, probe_selector, and AgentRegistry."""

import os

import pytest
import torch

from agentrouter_train.inference.cache_store import AnswerCacheStore
from agentrouter_train.inference.prompts import qid_md5
from agentrouter_train.onboarding.graph_ops import filter_graph_agents, inject_enrolled_agents
from agentrouter_train.onboarding.probe_selector import (
    extract_probe_graphs,
    load_probe_set,
    save_probe_set,
    select_probe_set,
)
from agentrouter_train.onboarding.registry import AgentRegistry, EnrolledAgent


def test_filter_graph_agents_preserves_topology_and_does_not_mutate(synthetic_env):
    g_orig = synthetic_env["train"][0]
    orig_agents = list(g_orig.agent_names)
    orig_num_x = g_orig["agent"].x.size(0)

    g_filt = filter_graph_agents(g_orig, exclude_backbones=["BACKBONE::bb_specialist"], clone=True)

    # Original untouched
    assert g_orig.agent_names == orig_agents
    assert g_orig["agent"].x.size(0) == orig_num_x

    # Filtered has 9 agents, zero bb_specialist, and valid edge indices in [0, 9)
    assert len(g_filt.agent_names) == 9
    assert g_filt["agent"].x.size(0) == 9
    assert all("bb_specialist" not in a for a in g_filt.agent_names)

    for etype in g_filt.edge_types:
        stype, _, dtype = etype
        ei = g_filt[etype].edge_index
        if stype == "agent" and ei.numel() > 0:
            assert int(ei[0].max()) < 9 and int(ei[0].min()) >= 0
        if dtype == "agent" and ei.numel() > 0:
            assert int(ei[1].max()) < 9 and int(ei[1].min()) >= 0

    # Removing all agents raises ValueError
    with pytest.raises(ValueError):
        filter_graph_agents(g_orig, keep_agents=["NON_EXISTENT_AGENT"])


@pytest.mark.parametrize("edge_strategy", ["inherit_role_or_heuristic", "heuristic", "none"])
def test_inject_enrolled_agents_all_strategies(synthetic_env, edge_strategy):
    g_base = filter_graph_agents(synthetic_env["train"][0], exclude_backbones=["BACKBONE::bb_specialist"])
    dim = synthetic_env["dim"]
    base_manages_edges = g_base[("agent", "manages", "entity")].edge_index.size(1)

    e1 = EnrolledAgent(agent_id="BACKBONE::new1::AGENT::cot", role="cot", top_k=3, node_embedding=torch.ones(dim))
    e2 = EnrolledAgent(agent_id="BACKBONE::new2::AGENT::custom_role", role="custom_role", top_k=2, node_embedding=-torch.ones(dim))

    g_inj = inject_enrolled_agents(g_base, [e1, e2], edge_strategy=edge_strategy, clone=True)

    # Base graph was not mutated
    assert len(g_base.agent_names) == 9
    assert len(g_inj.agent_names) == 11
    assert g_inj["agent"].x.size(0) == 11
    assert torch.allclose(g_inj["agent"].x[9], torch.ones(dim))
    assert torch.allclose(g_inj["agent"].x[10], -torch.ones(dim))

    # q2agent / q2agent_rev edges expanded to 11
    assert g_inj[("question", "q2agent", "agent")].edge_index.size(1) == 11
    assert g_inj[("agent", "q2agent_rev", "question")].edge_index.size(1) == 11

    # manages / managed_by edge counts match strategy
    new_manages = g_inj[("agent", "manages", "entity")].edge_index.size(1)
    if edge_strategy == "none":
        assert new_manages == base_manages_edges
    else:
        assert new_manages > base_manages_edges

    # Re-injecting duplicate without overwrite keeps count 11; with overwrite updates embedding
    e1_v2 = EnrolledAgent(agent_id="BACKBONE::new1::AGENT::cot", role="cot", node_embedding=torch.full((dim,), 7.0))
    g_dup = inject_enrolled_agents(g_inj, [e1_v2], overwrite_existing=False, clone=True)
    assert len(g_dup.agent_names) == 11
    assert torch.allclose(g_dup["agent"].x[9], torch.ones(dim))

    g_ow = inject_enrolled_agents(g_inj, [e1_v2], overwrite_existing=True, clone=True)
    assert torch.allclose(g_ow["agent"].x[9], torch.full((dim,), 7.0))


def test_probe_selector_filters_trivial_questions_and_stratifies(synthetic_env, tmp_path):
    graphs = synthetic_env["train"]
    cache = AnswerCacheStore(auto_load=False)
    base_agents = [a for a in synthetic_env["agent_ids"] if "bb_specialist" not in a]

    # First 24 questions: TRIVIAL (all agents get exact match -> variance = 0)
    # Last 24 questions: INFORMATIVE (half agents right, half wrong -> high variance = 0.25)
    for idx, g in enumerate(graphs):
        md = qid_md5(g.question_text)
        gold = g.answer_text
        for a_i, aid in enumerate(base_agents):
            if idx < 24:
                cache.put(md, aid, gold, flush=False)
            else:
                cache.put(md, aid, gold if (a_i % 2 == 0) else "totally wrong", flush=False)

    probe_obj = select_probe_set(
        graphs=graphs,
        cache_store=cache,
        base_agent_ids=base_agents,
        num_probes=16,
        strategy="stratified_variance_diverse",
        seed=42,
    )

    assert probe_obj["num_probes"] == 16
    # Evenly stratified across all 4 question types (4 each)
    assert probe_obj["per_type_counts"] == {
        "bridge_comparison": 4,
        "comparison": 4,
        "compositional": 4,
        "inference": 4,
    }
    # Must pick ONLY from informative high-variance questions (mean variance > 0.20)
    assert probe_obj["mean_f1_variance"] > 0.20

    # Save / load / extract_probe_graphs round-trip
    out_p = os.path.join(str(tmp_path), "probe_qids.json")
    save_probe_set(probe_obj, out_p)
    loaded = load_probe_set(out_p)
    assert loaded["probe_qids"] == probe_obj["probe_qids"]

    extracted = extract_probe_graphs(graphs, loaded["probe_qids"])
    assert len(extracted) == 16
    assert [qid_md5(g.question_text) for g in extracted] == loaded["probe_qids"]

    # Random & stratified baselines also succeed cleanly
    for strat in ("random", "stratified"):
        p_alt = select_probe_set(graphs, cache, base_agents, num_probes=12, strategy=strat, seed=7)
        assert p_alt["num_probes"] == 12


def test_agent_registry_persistence_and_merge(tmp_path):
    reg_path = os.path.join(str(tmp_path), "agent_registry.pt")
    reg = AgentRegistry.load_or_create(reg_path)
    assert len(reg) == 0

    e1 = EnrolledAgent(
        agent_id="BACKBONE::new_a::AGENT::cot",
        role="cot",
        prompt="Think step by step",
        model="org/model-a",
        node_embedding=torch.arange(16, dtype=torch.float32),
        probe_qids=["q1", "q2"],
        probe_f1_scores=[0.9, 0.8],
        per_type_f1={"comparison": 0.9, "inference": 0.8},
    )
    reg.add(e1)
    reg.save(reg_path)

    reg2 = AgentRegistry.load(reg_path)
    assert len(reg2) == 1
    assert "BACKBONE::new_a::AGENT::cot" in reg2
    got = reg2.get("BACKBONE::new_a::AGENT::cot")
    assert got is not None
    assert torch.allclose(got.node_embedding, torch.arange(16, dtype=torch.float32))
    assert got.per_type_f1["comparison"] == 0.9

    ov = reg2.to_agents_override()
    assert ov["BACKBONE::new_a::AGENT::cot"]["model"] == "org/model-a"

    assert reg2.remove("BACKBONE::new_a::AGENT::cot") is True
    assert len(reg2) == 0
