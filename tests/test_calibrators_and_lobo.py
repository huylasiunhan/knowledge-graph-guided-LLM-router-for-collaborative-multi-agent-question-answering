# -*- coding: utf-8 -*-
"""
Algorithmic & end-to-end verification tests for:
  - FrozenRouterCalibrator (Method 1: zero base weight drift, ranking convergence, specialization)
  - ClosedFormCalibrator (Method 3: ridge baseline)
  - Full Leave-One-Backbone-Out (LOBO) benchmark comparing Base vs Zero-Shot vs Calibrated vs Inductive
"""

import os

import pytest
import torch

from agentrouter_train.evaluator import RouterEvaluator
from agentrouter_train.onboarding.calibrator import (
    CalibrationConfig,
    ClosedFormCalibrator,
    FrozenRouterCalibrator,
)
from agentrouter_train.onboarding.graph_ops import filter_graph_agents
from agentrouter_train.onboarding.probe_selector import extract_probe_graphs, select_probe_set
from agentrouter_train.onboarding.registry import AgentRegistry
from agentrouter_train.text_utils import f1_score
from scripts.run_lobo_benchmark import _train_base_router, run_lobo
from tests.conftest import build_synthetic_dataset


@pytest.fixture(scope="module")
def trained_base_bundle(tmp_path_factory):
    """Train one clean base RouterGNN once per module to keep CPU test runtime fast."""
    torch.manual_seed(42)
    td = tmp_path_factory.mktemp("cal_bundle")
    cache_path = os.path.join(str(td), "agent_answers_cache.jsonl")
    ds = build_synthetic_dataset(n_train=48, n_val=16, n_test=24, dim=32, cache_path=cache_path, seed=42)
    train_base = [filter_graph_agents(g, exclude_backbones=["BACKBONE::bb_specialist"]) for g in ds["train"]]
    val_base = [filter_graph_agents(g, exclude_backbones=["BACKBONE::bb_specialist"]) for g in ds["val"]]
    test_base = [filter_graph_agents(g, exclude_backbones=["BACKBONE::bb_specialist"]) for g in ds["test"]]

    model = _train_base_router(
        train_graphs=train_base,
        val_graphs=val_base,
        cache_path=cache_path,
        out_dir=os.path.join(str(td), "base_model"),
        dataset="2wiki",
        router_arch="router_gnn",
        epochs=6,
        hid_dim=32,
        layers=2,
        lr=3e-3,
        topk_eval=1,
        device="cpu",
    )
    return {
        "ds": ds,
        "cache_path": cache_path,
        "model": model,
        "train_base": train_base,
        "val_base": val_base,
        "test_base": test_base,
        "tmp_dir": str(td),
    }


def test_frozen_calibrator_does_not_modify_base_weights_and_ranks_correctly(trained_base_bundle):
    model = trained_base_bundle["model"]
    train_base = trained_base_bundle["train_base"]
    test_base = trained_base_bundle["test_base"]
    ds = trained_base_bundle["ds"]
    cache_store = ds["cache_store"]
    base_names = train_base[0].agent_names

    # Snapshot every parameter tensor of base router BEFORE calibration
    before_params = {k: v.detach().clone() for k, v in model.state_dict().items()}

    probe_obj = select_probe_set(train_base, cache_store, num_probes=24, seed=42)
    probe_graphs = extract_probe_graphs(train_base, probe_obj["probe_qids"])
    ordered_qids, base_f1_mat, _ = cache_store.compute_f1_for_graphs(probe_graphs, base_names)

    # Calibrate an unseen specialist agent (dominant on bridge_comparison)
    spec_id = "BACKBONE::bb_specialist::AGENT::cot"
    spec_f1 = [
        float(f1_score(cache_store.get(md, spec_id, default="") or "", g.answer_text))
        for g, md in zip(probe_graphs, ordered_qids)
    ]

    cal = FrozenRouterCalibrator(
        model,
        CalibrationConfig(steps=100, lr=0.05, use_hybrid_manifold=True, use_residual_adapter=True, seed=42, device="cpu"),
    )
    enrolled_spec = cal.calibrate(
        {"id": spec_id, "role": "cot", "backbone_id": "BACKBONE::bb_specialist", "top_k": 3},
        probe_graphs,
        base_f1_mat,
        spec_f1,
    )

    # 1) Base router weights MUST be 100% bit-for-bit identical (strictly frozen!)
    for k, v in model.state_dict().items():
        assert torch.equal(v, before_params[k]), f"Base router parameter {k} was mutated during calibration!"

    # 2) Loss strictly decreased & pairwise accuracy on probe set is solid (Bayes-optimal ~0.72 under IID noise)
    meta = enrolled_spec.calibration_meta
    assert meta["final_loss"] < meta["init_loss"]
    assert meta["probe_pairwise_acc"] >= 0.65, f"Got probe_pairwise_acc={meta['probe_pairwise_acc']}"
    assert enrolled_spec.node_embedding is not None
    assert enrolled_spec.node_embedding.shape == (ds["dim"],)
    assert enrolled_spec.adapter_w is not None
    assert enrolled_spec.adapter_type_bias is not None

    # 3) Calibrate a deliberately terrible dummy agent (0.0 F1 everywhere)
    enrolled_bad = cal.calibrate(
        {"id": "BACKBONE::terrible::AGENT::raw", "role": "raw", "top_k": 3},
        probe_graphs,
        base_f1_mat,
        [0.0] * len(probe_graphs),
    )

    # On bridge_comparison test questions, specialist logit MUST beat both terrible agent AND base agents!
    reg = AgentRegistry()
    reg.add(enrolled_spec)
    reg.add(enrolled_bad)
    ev = RouterEvaluator(model, cache_store, device="cpu", registry=reg)

    bridge_tests = [g for g in test_base if g.question_type == "bridge_comparison"]
    assert len(bridge_tests) > 0
    spec_beats_bad = 0
    spec_is_top1 = 0
    for g in bridge_tests:
        names, raw_l, _ = ev.score_graph(g)
        if float(raw_l[names.index(spec_id)]) > float(raw_l[names.index("BACKBONE::terrible::AGENT::raw")]):
            spec_beats_bad += 1
        if names[int(torch.argmax(raw_l).item())] == spec_id:
            spec_is_top1 += 1
    assert spec_beats_bad == len(bridge_tests)
    assert spec_is_top1 >= len(bridge_tests) - 1, f"Specialist won top-1 on {spec_is_top1}/{len(bridge_tests)} bridge_comparison questions"


def test_frozen_calibrator_ablation_modes_and_closed_form_baseline(trained_base_bundle):
    model = trained_base_bundle["model"]
    train_base = trained_base_bundle["train_base"]
    test_base = trained_base_bundle["test_base"]
    cache_store = trained_base_bundle["ds"]["cache_store"]
    base_names = train_base[0].agent_names

    probe_obj = select_probe_set(train_base, cache_store, num_probes=20, seed=42)
    probe_graphs = extract_probe_graphs(train_base, probe_obj["probe_qids"])
    ordered_qids, base_f1_mat, _ = cache_store.compute_f1_for_graphs(probe_graphs, base_names)

    spec_id = "BACKBONE::bb_specialist::AGENT::cot"
    spec_f1 = [
        float(f1_score(cache_store.get(md, spec_id, default="") or "", g.answer_text))
        for g, md in zip(probe_graphs, ordered_qids)
    ]

    # Ablation: pure input-embedding inversion (no residual adapter, unconstrained)
    cal_free = FrozenRouterCalibrator(
        model,
        CalibrationConfig(
            steps=50,
            lr=0.05,
            use_hybrid_manifold=False,
            use_residual_adapter=False,
            seed=42,
            device="cpu",
        ),
    )
    e_free = cal_free.calibrate({"id": spec_id, "role": "cot"}, probe_graphs, base_f1_mat, spec_f1)
    assert e_free.adapter_w is None
    assert e_free.calibration_meta["final_loss"] < e_free.calibration_meta["init_loss"]

    # Closed-form Ridge baseline (Method 3)
    cf = ClosedFormCalibrator(model, ridge_lambda=1.0, device="cpu")
    e_cf = cf.calibrate({"id": spec_id, "role": "cot"}, probe_graphs, base_f1_mat, spec_f1)
    assert e_cf.closed_form_weights is not None
    assert e_cf.calibration_method == "closed_form"

    reg = AgentRegistry({spec_id: e_cf})
    ev = RouterEvaluator(model, cache_store, device="cpu", registry=reg)
    metrics = ev.evaluate_split(test_base, topk=1, split_name="cf_test", disable_tqdm=True)
    assert 0.0 <= metrics["F1"] <= 1.0
    assert metrics["enrolled_analytics"]["num_enrolled"] == 1


def test_end_to_end_lobo_benchmark_improves_over_base(trained_base_bundle, tmp_path):
    """
    Full LOBO verification: hold out `bb_specialist` (dominant on bridge_comparison),
    onboard it with ONLY 24 probe questions, and verify BOTH Method 1 (frozen_inversion)
    and Method 2 (inductive_router) strictly outperform `base_only` on the held-out test split!
    """
    ds = trained_base_bundle["ds"]
    out_dir = os.path.join(str(tmp_path), "lobo_run")
    report = run_lobo(
        train_graphs_full=ds["train"],
        val_graphs_full=ds["val"],
        test_graphs_full=ds["test"],
        cache_store=ds["cache_store"],
        held_out_backbone="BACKBONE::bb_specialist",
        probe_sizes=[24],
        out_dir=out_dir,
        dataset="2wiki",
        epochs=6,
        hid_dim=32,
        layers=2,
        lr=3e-3,
        topk_eval=1,
        cal_steps=100,
        cal_lr=0.05,
        include_inductive=True,
        device="cpu",
        seed=42,
    )

    assert os.path.isfile(os.path.join(out_dir, "lobo_results.json"))
    assert os.path.isfile(os.path.join(out_dir, "lobo_report.md"))

    by_method = {r["method"]: r for r in report["results"]}
    assert set(["base_only", "zero_shot_id", "closed_form_ridge", "frozen_inversion", "inductive_router"]).issubset(by_method.keys())

    base_f1 = by_method["base_only"]["F1"]
    fi_f1 = by_method["frozen_inversion"]["F1"]
    ind_f1 = by_method["inductive_router"]["F1"]

    print(
        f"\n[LOBO Summary] base_only={base_f1:.3f} | zero_shot={by_method['zero_shot_id']['F1']:.3f} | "
        f"closed_form={by_method['closed_form_ridge']['F1']:.3f} | "
        f"frozen_inversion={fi_f1:.3f} | inductive_router={ind_f1:.3f}"
    )

    assert by_method["frozen_inversion"]["enrolled_topk_rate"] > 0.0
    assert by_method["inductive_router"]["enrolled_topk_rate"] > 0.0
    assert fi_f1 > base_f1, f"Expected frozen_inversion ({fi_f1:.3f}) > base_only ({base_f1:.3f})"
    assert ind_f1 > base_f1, f"Expected inductive_router ({ind_f1:.3f}) > base_only ({base_f1:.3f})"
