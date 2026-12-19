#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Automated Leave-One-Backbone-Out (LOBO) Benchmark for Few-Shot Agent Onboarding.

Evaluates onboarding a completely unseen backbone (e.g., 6 agents) using only
M in {10, 20, 40, 80} probe questions and compares:
  1. Base-only RouterGNN (without held-out backbone)
  2. Zero-Shot ID Injection (raw BERT ID embedding, no probe calibration)
  3. Closed-Form Ridge Calibration (Method 3)
  4. Frozen-Router Hybrid Manifold Embedding Inversion (Method 1)
  5. InductiveRouterGNN Zero-Gradient Onboarding (Method 2, optional via --include_inductive)
  6. Oracle Upper Bound (with all agents)
"""

import argparse
import json
import os
import sys
from types import SimpleNamespace
from typing import Any, Dict, List

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agentrouter_train.config import extract_backbone_id, extract_role_id, normalize_name
from agentrouter_train.evaluator import RouterEvaluator
from agentrouter_train.inference.cache_store import AnswerCacheStore
from agentrouter_train.inference.prompts import qid_md5
from agentrouter_train.io_utils import load_pyg
from agentrouter_train.onboarding.calibrator import (
    CalibrationConfig,
    ClosedFormCalibrator,
    FrozenRouterCalibrator,
)
from agentrouter_train.onboarding.graph_ops import filter_graph_agents
from agentrouter_train.onboarding.probe_selector import extract_probe_graphs, select_probe_set
from agentrouter_train.onboarding.registry import AgentRegistry, EnrolledAgent
from agentrouter_train.text_utils import f1_score
from agentrouter_train.trainer import Trainer


def _train_base_router(
    train_graphs,
    val_graphs,
    cache_path: str,
    out_dir: str,
    dataset: str,
    router_arch: str,
    epochs: int,
    hid_dim: int,
    layers: int,
    lr: float,
    topk_eval: int,
    device: str,
    probe_graphs=None,
    agent_dropout: float = 0.0,
):
    args = SimpleNamespace(
        pt_path="",
        json_dir="",
        out_dir=out_dir,
        cache_path=cache_path,
        agents_cfg="",
        enrolled_agents="",
        registry="",
        exclude_backbones=None,
        router_arch=router_arch,
        hid_dim=hid_dim,
        layers=layers,
        dropout=0.2,
        lr=lr,
        topk_eval=topk_eval,
        dataset=dataset,
        device=device,
        use_llm=0,
        llm_model="",
        llm_temp=0.2,
        llm_max_tokens=512,
        llm_workers_train=4,
        llm_delay=0.0,
        target_tau=0.25,
        label_smooth=1e-3,
        type_label_smoothing=0.05,
        use_instance_norm=1,
        shuffle=True,
        probe_dropout=0.25,
        score_noise_std=0.03,
        agent_dropout=agent_dropout,
    )
    trainer = Trainer(args, graphs=train_graphs)
    if router_arch == "inductive" and probe_graphs is not None:
        trainer.attach_probe_bank(probe_graphs)

    best_f1 = -1.0
    best_state = None
    for _ in range(epochs):
        trainer.train(trainer.graphs, json_dir="", disable_tqdm=True)
        _, val_f1 = trainer.evaluate(val_graphs, json_dir="", split_name="val", allow_new_llm=False, disable_tqdm=True)
        if val_f1 > best_f1 + 1e-12:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}

    if best_state is not None:
        trainer.model.load_state_dict(best_state)
    trainer.model.eval()
    return trainer.model


def run_lobo(
    train_graphs_full,
    val_graphs_full,
    test_graphs_full,
    cache_store: AnswerCacheStore,
    held_out_backbone: str,
    probe_sizes: List[int],
    out_dir: str,
    dataset: str = "2wiki",
    epochs: int = 10,
    hid_dim: int = 128,
    layers: int = 2,
    lr: float = 1e-4,
    topk_eval: int = 3,
    cal_steps: int = 100,
    cal_lr: float = 0.05,
    probe_strategy: str = "stratified_variance_diverse",
    include_inductive: bool = True,
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)

    # Identify held-out agents and their original BERT ID embeddings (for Zero-Shot ID baseline)
    all_agent_names = [str(a) for a in getattr(train_graphs_full[0], "agent_names", [])]
    norm_held = normalize_name(held_out_backbone.replace("BACKBONE::", "").replace("backbone::", ""))
    held_out_agents: List[str] = []
    held_out_raw_embs: Dict[str, torch.Tensor] = {}
    for idx, aid in enumerate(all_agent_names):
        bb_norm = normalize_name(extract_backbone_id(aid).replace("BACKBONE::", "").replace("backbone::", ""))
        if bb_norm == norm_held:
            held_out_agents.append(aid)
            held_out_raw_embs[aid] = train_graphs_full[0]["agent"].x[idx].detach().float().cpu()

    if not held_out_agents:
        raise ValueError(f"No agents matched held_out_backbone='{held_out_backbone}' in {all_agent_names}.")

    # Filter out held-out backbone from train/val/test
    train_base = [filter_graph_agents(g, exclude_backbones=[held_out_backbone], clone=True) for g in train_graphs_full]
    val_base = [filter_graph_agents(g, exclude_backbones=[held_out_backbone], clone=True) for g in val_graphs_full]
    test_base = [filter_graph_agents(g, exclude_backbones=[held_out_backbone], clone=True) for g in test_graphs_full]
    base_names = [str(a) for a in getattr(train_base[0], "agent_names", [])]

    # 1) Train base RouterGNN (without held-out backbone)
    base_model = _train_base_router(
        train_graphs=train_base,
        val_graphs=val_base,
        cache_path=cache_store.cache_path or "",
        out_dir=os.path.join(out_dir, "base_router"),
        dataset=dataset,
        router_arch="router_gnn",
        epochs=epochs,
        hid_dim=hid_dim,
        layers=layers,
        lr=lr,
        topk_eval=topk_eval,
        device=device,
    )

    # Evaluate Base-only (no held-out backbone)
    ev_base = RouterEvaluator(base_model, cache_store, device=device)
    m_base = ev_base.evaluate_split(test_base, topk=topk_eval, split_name="test_base", disable_tqdm=True)

    # 2) Zero-Shot ID Injection baseline (raw ID embeddings, zero calibration)
    zs_registry = AgentRegistry()
    for aid in held_out_agents:
        zs_registry.add(
            EnrolledAgent(
                agent_id=aid,
                role=extract_role_id(aid),
                backbone_id=extract_backbone_id(aid),
                node_embedding=held_out_raw_embs[aid],
                calibration_method="zero_shot_id",
            )
        )
    ev_zs = RouterEvaluator(base_model, cache_store, device=device, registry=zs_registry)
    m_zs = ev_zs.evaluate_split(test_base, topk=topk_eval, split_name="test_zeroshot", disable_tqdm=True)

    # 3) Sweep probe sizes M
    rows: List[Dict[str, Any]] = [
        {
            "method": "base_only",
            "probe_size": 0,
            "EM": m_base["EM"],
            "F1": m_base["F1"],
            "enrolled_topk_rate": 0.0,
            "oracle_F1": m_base["oracle_F1"],
        },
        {
            "method": "zero_shot_id",
            "probe_size": 0,
            "EM": m_zs["EM"],
            "F1": m_zs["F1"],
            "enrolled_topk_rate": m_zs["enrolled_analytics"]["topk_selection_rate"],
            "oracle_F1": m_zs["oracle_F1"],
        },
    ]

    for M in probe_sizes:
        probe_obj = select_probe_set(
            graphs=train_base,
            cache_store=cache_store,
            num_probes=int(M),
            strategy=probe_strategy,
            seed=seed,
        )
        probe_graphs = extract_probe_graphs(train_base, probe_obj["probe_qids"])
        ordered_qids, base_f1_mat, _ = cache_store.compute_f1_for_graphs(probe_graphs, base_names)

        # Method 3: Closed-Form Ridge Calibration
        cf_cal = ClosedFormCalibrator(base_model, ridge_lambda=1.0, device=device)
        cf_reg = AgentRegistry()
        # Method 1: Frozen-Router Hybrid Manifold Embedding Inversion
        fi_cal = FrozenRouterCalibrator(
            base_model,
            CalibrationConfig(steps=cal_steps, lr=cal_lr, seed=seed, device=device),
        )
        fi_reg = AgentRegistry()

        new_scores_map: Dict[str, List[float]] = {}
        for aid in held_out_agents:
            spec = {"id": aid, "role": extract_role_id(aid), "backbone_id": extract_backbone_id(aid), "top_k": 30}
            scores = [
                float(f1_score(cache_store.get(md, aid, default="") or "", getattr(g, "answer_text", "") or ""))
                for g, md in zip(probe_graphs, ordered_qids)
            ]
            new_scores_map[aid] = scores
            cf_reg.add(cf_cal.calibrate(spec, probe_graphs, base_f1_mat, scores))
            fi_reg.add(fi_cal.calibrate(spec, probe_graphs, base_f1_mat, scores))

        m_cf = RouterEvaluator(base_model, cache_store, device=device, registry=cf_reg).evaluate_split(
            test_base, topk=topk_eval, split_name=f"cf_M{M}", disable_tqdm=True
        )
        m_fi = RouterEvaluator(base_model, cache_store, device=device, registry=fi_reg).evaluate_split(
            test_base, topk=topk_eval, split_name=f"fi_M{M}", disable_tqdm=True
        )

        rows.append({
            "method": "closed_form_ridge",
            "probe_size": int(M),
            "EM": m_cf["EM"],
            "F1": m_cf["F1"],
            "enrolled_topk_rate": m_cf["enrolled_analytics"]["topk_selection_rate"],
            "oracle_F1": m_cf["oracle_F1"],
        })
        rows.append({
            "method": "frozen_inversion",
            "probe_size": int(M),
            "EM": m_fi["EM"],
            "F1": m_fi["F1"],
            "enrolled_topk_rate": m_fi["enrolled_analytics"]["topk_selection_rate"],
            "oracle_F1": m_fi["oracle_F1"],
        })

        # Method 2: InductiveRouterGNN (zero-gradient onboarding on same M probes)
        if include_inductive:
            ind_model = _train_base_router(
                train_graphs=train_base,
                val_graphs=val_base,
                cache_path=cache_store.cache_path or "",
                out_dir=os.path.join(out_dir, f"inductive_M{M}"),
                dataset=dataset,
                router_arch="inductive",
                epochs=epochs,
                hid_dim=hid_dim,
                layers=layers,
                lr=lr * 2.0,
                topk_eval=topk_eval,
                device=device,
                probe_graphs=probe_graphs,
                agent_dropout=0.25,
            )
            ind_reg = AgentRegistry()
            for aid in held_out_agents:
                ind_reg.add(
                    EnrolledAgent(
                        agent_id=aid,
                        role=extract_role_id(aid),
                        backbone_id=extract_backbone_id(aid),
                        node_embedding=None,
                        probe_qids=ordered_qids,
                        probe_f1_scores=new_scores_map[aid],
                        calibration_method="inductive",
                    )
                )
            m_ind = RouterEvaluator(ind_model, cache_store, device=device, registry=ind_reg).evaluate_split(
                test_base, topk=topk_eval, split_name=f"ind_M{M}", disable_tqdm=True
            )
            rows.append({
                "method": "inductive_router",
                "probe_size": int(M),
                "EM": m_ind["EM"],
                "F1": m_ind["F1"],
                "enrolled_topk_rate": m_ind["enrolled_analytics"]["topk_selection_rate"],
                "oracle_F1": m_ind["oracle_F1"],
            })

    report = {
        "held_out_backbone": held_out_backbone,
        "held_out_agents": held_out_agents,
        "base_agent_count": len(base_names),
        "topk_eval": topk_eval,
        "probe_strategy": probe_strategy,
        "results": rows,
    }

    with open(os.path.join(out_dir, "lobo_results.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Write Markdown summary table
    md = [
        f"# Leave-One-Backbone-Out (LOBO) Benchmark — `{held_out_backbone}`",
        "",
        f"- **Base agents:** {len(base_names)} | **Held-out agents:** {len(held_out_agents)} | **Top-k:** {topk_eval}",
        f"- **Probe selection:** `{probe_strategy}`",
        "",
        "| Method | Probe Size (M) | Test EM (%) | Test F1 (%) | Enrolled Top-k Rate (%) | Oracle F1 (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md.append(
            f"| `{r['method']}` | {r['probe_size']} | {r['EM']*100:.2f}% | {r['F1']*100:.2f}% | "
            f"{r['enrolled_topk_rate']*100:.1f}% | {r['oracle_F1']*100:.2f}% |"
        )
    with open(os.path.join(out_dir, "lobo_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    return report


def parse_args():
    ap = argparse.ArgumentParser(description="Run Leave-One-Backbone-Out (LOBO) onboarding benchmark.")
    ap.add_argument("--train_pt", type=str, required=True)
    ap.add_argument("--val_pt", type=str, required=True)
    ap.add_argument("--test_pt", type=str, required=True)
    ap.add_argument("--cache_path", type=str, required=True)
    ap.add_argument("--held_out_backbone", type=str, required=True, help="e.g., BACKBONE::gpt_oss_20b")
    ap.add_argument("--probe_sizes", nargs="+", type=int, default=[10, 20, 40, 80])
    ap.add_argument("--probe_strategy", type=str, default="stratified_variance_diverse")
    ap.add_argument("--dataset", type=str, default="2wiki")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--hid_dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--topk_eval", type=int, default=3)
    ap.add_argument("--cal_steps", type=int, default=120)
    ap.add_argument("--cal_lr", type=float, default=0.05)
    ap.add_argument("--include_inductive", action="store_true")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_args()
    report = run_lobo(
        train_graphs_full=load_pyg(args.train_pt),
        val_graphs_full=load_pyg(args.val_pt),
        test_graphs_full=load_pyg(args.test_pt),
        cache_store=AnswerCacheStore(args.cache_path, auto_load=True),
        held_out_backbone=args.held_out_backbone,
        probe_sizes=args.probe_sizes,
        out_dir=args.out_dir,
        dataset=args.dataset,
        epochs=args.epochs,
        hid_dim=args.hid_dim,
        layers=args.layers,
        lr=args.lr,
        topk_eval=args.topk_eval,
        cal_steps=args.cal_steps,
        cal_lr=args.cal_lr,
        probe_strategy=args.probe_strategy,
        include_inductive=args.include_inductive,
        device=args.device,
        seed=args.seed,
    )
    print(f"[DONE] LOBO report written to {os.path.join(args.out_dir, 'lobo_report.md')}")
    for r in report["results"]:
        print(f"  {r['method']:<20} M={r['probe_size']:<3} EM={r['EM']*100:5.2f}% F1={r['F1']*100:5.2f}%")


if __name__ == "__main__":
    main()
