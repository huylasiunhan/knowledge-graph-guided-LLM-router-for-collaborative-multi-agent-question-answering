# -*- coding: utf-8 -*-
"""Tests for RouterGNN (dynamic vocabs, raw_logits, ckpt compat) and InductiveRouterGNN."""

import torch

from agentrouter_train.inference.prompts import qid_md5
from agentrouter_train.models import InductiveRouterGNN, RouterGNN
from agentrouter_train.onboarding.graph_ops import filter_graph_agents, inject_enrolled_agents
from agentrouter_train.onboarding.registry import EnrolledAgent


def test_router_gnn_dynamic_agent_counts_and_raw_logits(synthetic_env):
    g = synthetic_env["train"][0]
    metadata = synthetic_env["metadata"]
    dim = synthetic_env["dim"]

    # Arbitrary vocab sizes (3 backbones x 2 roles)
    model = RouterGNN(
        in_dim=dim,
        hid_dim=32,
        num_layers=2,
        metadata=metadata,
        bb_vocab=["bb_alpha", "bb_beta", "bb_gamma"],
        role_vocab=["raw", "cot"],
        dataset_name="2wiki",
        use_instance_norm=True,
    )
    model.eval()

    # Forward works natively on 12 agents
    out12 = model(g)
    assert set(["logits", "raw_logits", "task_logits", "p_task", "gate_bb", "gate_role", "type_id"]).issubset(out12.keys())
    assert out12["logits"].shape == (12,)
    assert out12["raw_logits"].shape == (12,)
    assert abs(float(out12["logits"].mean().item())) < 1e-4  # z-scored
    assert abs(float(out12["p_task"].sum().item()) - 1.0) < 1e-5
    assert out12["type_id"] is not None

    # Same weights immediately run on 9 agents (filtered) AND 14 agents (injected)!
    g9 = filter_graph_agents(g, exclude_backbones=["BACKBONE::bb_specialist"])
    out9 = model(g9)
    assert out9["logits"].shape == (9,)

    new_entries = [
        EnrolledAgent(agent_id="BACKBONE::new_x::AGENT::cot", role="cot", node_embedding=torch.randn(dim)),
        EnrolledAgent(agent_id="BACKBONE::new_y::AGENT::verifier", role="verifier", node_embedding=torch.randn(dim)),
    ]
    g14 = inject_enrolled_agents(g, new_entries)
    out14 = model(g14)
    assert out14["logits"].shape == (14,)
    assert out14["raw_logits"].shape == (14,)
    assert torch.isfinite(out14["logits"]).all()


def test_router_gnn_encode_graph_consistency(synthetic_env):
    g = synthetic_env["train"][0]
    model = RouterGNN(
        in_dim=synthetic_env["dim"],
        hid_dim=32,
        num_layers=2,
        metadata=synthetic_env["metadata"],
        dataset_name="2wiki",
        use_instance_norm=False,
    ).eval()

    enc = model.encode_graph(g)
    out = model(g)
    assert torch.allclose(enc["raw_logits"], out["raw_logits"], atol=1e-6)
    assert torch.allclose(enc["logits"], out["logits"], atol=1e-6)
    assert enc["qh"].shape == (len(g.agent_names), 32)
    assert enc["ah"].shape == (len(g.agent_names), 32)


def test_inductive_router_loo_masking_and_zero_grad_onboarding(synthetic_env):
    train_g = synthetic_env["train"]
    dim = synthetic_env["dim"]
    metadata = synthetic_env["metadata"]

    model = InductiveRouterGNN(
        in_dim=dim,
        hid_dim=32,
        num_layers=2,
        metadata=metadata,
        role_vocab=["raw", "cot", "mad"],
        dataset_name="2wiki",
        use_instance_norm=False,
        probe_dropout=0.0,
        score_noise_std=0.0,
    )

    # Use first 8 training graphs as probe bank
    probes = train_g[:8]
    probe_q_embs = torch.stack([g["question"].x.squeeze(0) for g in probes], dim=0)
    probe_qids = [qid_md5(g.question_text) for g in probes]
    probe_types = [g.question_type for g in probes]

    # Base agents get mediocre scores (0.3) across probes
    base_g = filter_graph_agents(train_g[0], exclude_backbones=["BACKBONE::bb_specialist"])
    base_names = base_g.agent_names
    scores_map = {aid: [0.3] * 8 for aid in base_names}

    model.set_probe_bank(
        probe_q_embs=probe_q_embs,
        probe_qids=probe_qids,
        probe_types=probe_types,
        agent_probe_scores=scores_map,
    )

    # 1) Verify Leave-One-Out masking during training: probe 0 must get ~0 attention weight when queried!
    model.train()
    out_train = model(filter_graph_agents(probes[0], exclude_backbones=["BACKBONE::bb_specialist"]))
    assert float(out_train["probe_attn"][0].item()) < 1e-6

    # During eval, probe 0 is NOT masked out
    model.eval()
    out_eval = model(filter_graph_agents(probes[0], exclude_backbones=["BACKBONE::bb_specialist"]))
    assert float(out_eval["probe_attn"][0].item()) > 1e-3

    # 2) Zero-gradient onboarding of a brand-new superstar agent + brand-new custom role!
    super_id = "BACKBONE::brand_new_llm::AGENT::super_verifier"
    weak_id = "BACKBONE::brand_new_weak::AGENT::raw"
    model.register_agent_scores(super_id, [1.0] * 8)
    model.register_agent_scores(weak_id, [0.0] * 8)

    g_test = filter_graph_agents(synthetic_env["test"][0], exclude_backbones=["BACKBONE::bb_specialist"])
    g_test_aug = inject_enrolled_agents(
        g_test,
        [
            EnrolledAgent(agent_id=super_id, role="super_verifier", node_embedding=None),
            EnrolledAgent(agent_id=weak_id, role="raw", node_embedding=None),
        ],
    )
    out_aug = model(g_test_aug)
    names_aug = g_test_aug.agent_names
    idx_super = names_aug.index(super_id)
    idx_weak = names_aug.index(weak_id)

    # With positive direct_f1_weight, superstar agent must strictly beat weak agent immediately with ZERO training!
    assert float(out_aug["raw_logits"][idx_super]) > float(out_aug["raw_logits"][idx_weak])
    assert torch.isfinite(out_aug["logits"]).all()

    # 3) Verify probe bank checkpoint round-trip
    bank_state = model.export_probe_bank_state()
    model2 = InductiveRouterGNN(
        in_dim=dim,
        hid_dim=32,
        num_layers=2,
        metadata=metadata,
        role_vocab=["raw", "cot", "mad"],
        dataset_name="2wiki",
        use_instance_norm=False,
    )
    model2.load_state_dict(model.state_dict())
    model2.load_probe_bank_state(bank_state)
    model2.eval()
    out_aug2 = model2(g_test_aug)
    assert torch.allclose(out_aug["raw_logits"], out_aug2["raw_logits"], atol=1e-5)
