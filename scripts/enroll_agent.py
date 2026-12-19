#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Onboard (enroll) one or more brand-new agents into a trained AgentRouter
using ONLY a small probe dataset (no full router retraining required).

Supports all 3 onboarding methods:
  - ``frozen_inversion`` (default for RouterGNN): freezes checkpoint and optimizes
    only ``v_new`` via Hybrid Manifold + Bradley-Terry pairwise calibration (~1-2s).
  - ``closed_form``: zero-gradient Ridge Regression baseline on frozen ``head_q(q)``.
  - ``inductive`` (for InductiveRouterGNN): zero-gradient registration of probe F1 scores.

Example:
  python scripts/enroll_agent.py \
      --agent_cfg configs/experiments/enroll_agent_example.yaml \
      --ckpt runs/2wiki/router.ckpt.pt \
      --probe_qids runs/2wiki/probe_qids.json \
      --pt_path data/2wiki_train_pyg.pt \
      --json_dir data/2wiki_train_json \
      --cache_path runs/2wiki/agent_answers_cache.jsonl \
      --registry_out runs/2wiki/agent_registry.pt
"""

import argparse
import asyncio
import os
import sys
from typing import Any, Dict, List

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agentrouter_train.config import discover_vocab_from_agents, load_agents_override
from agentrouter_train.inference.api_client import OpenAILLM
from agentrouter_train.inference.cache_store import AnswerCacheStore
from agentrouter_train.inference.prompts import qid_md5
from agentrouter_train.inference.vllm_runner import collect_unique_questions, run_vllm_for_agents
from agentrouter_train.io_utils import find_json_by_question, load_pyg, read_json, truncate
from agentrouter_train.models.inductive_router import InductiveRouterGNN
from agentrouter_train.models.router_gnn import RouterGNN
from agentrouter_train.onboarding.calibrator import (
    CalibrationConfig,
    ClosedFormCalibrator,
    FrozenRouterCalibrator,
    _compute_per_type_f1,
)
from agentrouter_train.onboarding.graph_ops import filter_graph_agents
from agentrouter_train.onboarding.probe_selector import extract_probe_graphs, load_probe_set
from agentrouter_train.onboarding.registry import AgentRegistry, EnrolledAgent
from agentrouter_train.text_utils import f1_score


def load_router_from_ckpt(ckpt_path: str, sample_graph, device: str):
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")

    ckpt_args = ckpt.get("args", {}) or {}
    router_arch = ckpt.get("router_arch", ckpt_args.get("router_arch", "router_gnn"))
    metadata = ckpt.get("metadata") or (list(sample_graph.node_types), list(sample_graph.edge_types))
    in_dim = int(sample_graph["question"].x.size(-1))
    hid_dim = int(ckpt_args.get("hid_dim", 128))
    layers = int(ckpt_args.get("layers", 2))
    dataset_name = ckpt_args.get("dataset", None)
    use_instance_norm = bool(ckpt_args.get("use_instance_norm", 1))

    agent_names = [str(a) for a in getattr(sample_graph, "agent_names", [])]
    bb_vocab = ckpt.get("bb_vocab")
    role_vocab = ckpt.get("role_vocab")
    if bb_vocab is None or role_vocab is None:
        bb_d, role_d = discover_vocab_from_agents(
            agent_names,
            fallback_bb=RouterGNN.DEFAULT_BB_VOCAB,
            fallback_role=RouterGNN.DEFAULT_ROLE_VOCAB,
        )
        bb_vocab = bb_vocab or bb_d
        role_vocab = role_vocab or role_d

    if router_arch == "inductive":
        model = InductiveRouterGNN(
            in_dim=in_dim,
            hid_dim=hid_dim,
            num_layers=layers,
            metadata=metadata,
            role_vocab=role_vocab,
            dataset_name=dataset_name,
            use_instance_norm=use_instance_norm,
        )
    else:
        model = RouterGNN(
            in_dim=in_dim,
            hid_dim=hid_dim,
            num_layers=layers,
            metadata=metadata,
            bb_vocab=bb_vocab,
            role_vocab=role_vocab,
            dataset_name=dataset_name,
            use_instance_norm=use_instance_norm,
        )

    state = ckpt["model"]
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    if isinstance(model, InductiveRouterGNN) and "probe_bank" in ckpt:
        model.load_probe_bank_state(ckpt["probe_bank"])

    return model, ckpt


def score_missing_with_api(
    agents: List[Dict[str, Any]],
    probe_graphs,
    json_dir: str,
    cache_store: AnswerCacheStore,
    temperature: float = 0.2,
    max_tokens: int = 512,
    concurrency: int = 8,
) -> int:
    llm = OpenAILLM(temperature=temperature, max_tokens=max_tokens, max_workers=concurrency)
    if not llm.available():
        raise RuntimeError("API scoring requested (--score_backend api), but TOGETHER_API_KEY / together SDK unavailable.")
    llm.set_agents({a["id"]: a for a in agents})

    jobs, meta = [], []
    for g in probe_graphs:
        q_text = getattr(g, "question_text", "") or ""
        md = qid_md5(q_text)
        jpath = find_json_by_question(json_dir, q_text) if json_dir else None
        gjson = read_json(jpath) if jpath else {}
        ctx = truncate(gjson.get("context", ""))
        for ag in agents:
            if cache_store.has(md, ag["id"]):
                continue
            jobs.append({
                "agent_id": ag["id"],
                "agent_role": ag["role"],
                "agent_prompt": ag["prompt"],
                "question": q_text,
                "context": ctx,
                "entity_block": "",
                "relation_block": "",
                "max_answer_words": 20,
            })
            meta.append((md, ag["id"]))

    if not jobs:
        return 0
    answers = asyncio.run(llm.answer_batch_async(jobs, concurrency=concurrency))
    return cache_store.put_many([(md, aid, ans) for (md, aid), ans in zip(meta, answers)], flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description="Few-shot onboard new agent(s) into a trained AgentRouter.")
    ap.add_argument("--agent_cfg", type=str, required=True, help="YAML/JSON file defining the new agent(s)")
    ap.add_argument("--ckpt", type=str, required=True, help="Trained router checkpoint (router.ckpt.pt)")
    ap.add_argument("--probe_qids", type=str, required=True, help="Probe set JSON (probe_qids.json)")
    ap.add_argument("--pt_path", type=str, required=True, help="Graph .pt file containing the probe questions")
    ap.add_argument("--json_dir", type=str, default="", help="Matching JSON dir (needed only if running live LLM scoring)")
    ap.add_argument("--cache_path", type=str, required=True, help="Answer cache JSONL (base + newly scored answers)")
    ap.add_argument("--registry_out", type=str, required=True, help="Output agent_registry.pt path (merges if exists)")
    ap.add_argument(
        "--exclude_backbones",
        nargs="*",
        default=None,
        help="Optional backbones to exclude from base graphs (auto-read from ckpt if omitted)",
    )
    ap.add_argument(
        "--method",
        type=str,
        default="auto",
        choices=["auto", "frozen_inversion", "closed_form", "inductive"],
        help="Calibration method ('auto' picks inductive for InductiveRouterGNN else frozen_inversion)",
    )
    ap.add_argument(
        "--score_backend",
        type=str,
        default="cache",
        choices=["cache", "vllm", "api"],
        help="How to obtain answers for uncached (probe_q, new_agent) pairs",
    )
    # Calibration hyperparameters
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--tau_target", type=float, default=0.25)
    ap.add_argument("--tau_warmstart", type=float, default=0.20)
    ap.add_argument("--lambda_alpha_prior", type=float, default=0.01)
    ap.add_argument("--lambda_delta_l2", type=float, default=0.001)
    ap.add_argument("--lambda_adapter_l2", type=float, default=0.02)
    ap.add_argument("--lambda_kl", type=float, default=0.25)
    ap.add_argument("--lambda_task", type=float, default=0.50)
    ap.add_argument("--ridge_lambda", type=float, default=1.0)
    ap.add_argument("--no_hybrid_manifold", action="store_true")
    ap.add_argument("--no_residual_adapter", action="store_true")
    ap.add_argument("--edge_strategy", type=str, default="inherit_role_or_heuristic")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_args()

    # 1) Load graphs, probe set, cache, and agent specs
    all_graphs = load_pyg(args.pt_path)
    probe_obj = load_probe_set(args.probe_qids)
    probe_qids = probe_obj["probe_qids"]
    probe_graphs_raw = extract_probe_graphs(all_graphs, probe_qids)
    if not probe_graphs_raw:
        raise RuntimeError(f"None of the probe_qids from {args.probe_qids} were found in {args.pt_path}.")

    # Load router checkpoint (check if ckpt recorded excluded backbones for LOBO)
    model, ckpt = load_router_from_ckpt(args.ckpt, probe_graphs_raw[0], device=args.device)
    excl_bbs = args.exclude_backbones if args.exclude_backbones is not None else ckpt.get("exclude_backbones")
    if excl_bbs:
        probe_graphs = [filter_graph_agents(g, exclude_backbones=excl_bbs, clone=True) for g in probe_graphs_raw]
    else:
        probe_graphs = probe_graphs_raw

    new_agents = list(load_agents_override(args.agent_cfg).values())
    if not new_agents:
        raise ValueError(f"No agents defined in {args.agent_cfg}.")

    cache_store = AnswerCacheStore(args.cache_path, auto_load=True)

    # 2) Score uncached (probe, new_agent) pairs if requested
    if args.score_backend == "vllm":
        if not args.json_dir:
            raise ValueError("--json_dir is required when --score_backend vllm is selected.")
        samples = collect_unique_questions([args.pt_path], [args.json_dir], allowed_qids=set(probe_qids))
        run_vllm_for_agents(agents=new_agents, samples=samples, cache_store=cache_store)
    elif args.score_backend == "api":
        score_missing_with_api(new_agents, probe_graphs, args.json_dir, cache_store)

    # 3) Compute F1 matrices for base agents and new agents on D_probe
    base_agent_names = [str(a) for a in getattr(probe_graphs[0], "agent_names", [])]
    ordered_qids, base_f1_mat, _ = cache_store.compute_f1_for_graphs(probe_graphs, base_agent_names)

    method = args.method
    if method == "auto":
        method = "inductive" if isinstance(model, InductiveRouterGNN) else "frozen_inversion"

    registry = AgentRegistry.load_or_create(args.registry_out)

    # 4) Calibrate / enroll each new agent
    for ag in new_agents:
        aid = ag["id"]
        missing_count = sum(1 for md in ordered_qids if not cache_store.has(md, aid))
        if missing_count > 0:
            print(f"[Warn] Agent '{aid}' is missing cached answers on {missing_count}/{len(ordered_qids)} probe questions.")

        new_f1_scores: List[float] = []
        for g, md in zip(probe_graphs, ordered_qids):
            gold = getattr(g, "answer_text", "") or ""
            ans = cache_store.get(md, aid, default="") or ""
            new_f1_scores.append(float(f1_score(ans, gold)))

        if method == "inductive":
            entry = EnrolledAgent(
                agent_id=aid,
                role=ag["role"],
                backbone_id=ag.get("backbone_id", ""),
                prompt=ag.get("prompt", ""),
                model=ag.get("model", ""),
                top_k=int(ag.get("top_k", 30)),
                node_embedding=None,
                probe_qids=ordered_qids,
                probe_f1_scores=[round(x, 6) for x in new_f1_scores],
                per_type_f1=_compute_per_type_f1(probe_graphs, new_f1_scores),
                calibration_method="inductive",
                calibration_meta={
                    "num_probes": len(ordered_qids),
                    "probe_mean_f1": round(sum(new_f1_scores) / max(len(new_f1_scores), 1), 6),
                },
            )
        elif method == "closed_form":
            if not isinstance(model, RouterGNN):
                raise TypeError("closed_form calibration requires a RouterGNN checkpoint.")
            cal = ClosedFormCalibrator(model, ridge_lambda=args.ridge_lambda, device=args.device)
            entry = cal.calibrate(ag, probe_graphs, base_f1_mat, new_f1_scores)
        else:
            if not isinstance(model, RouterGNN):
                raise TypeError("frozen_inversion calibration requires a RouterGNN checkpoint.")
            cfg = CalibrationConfig(
                steps=args.steps,
                lr=args.lr,
                tau_target=args.tau_target,
                tau_warmstart=args.tau_warmstart,
                lambda_alpha_prior=args.lambda_alpha_prior,
                lambda_delta_l2=args.lambda_delta_l2,
                lambda_adapter_l2=args.lambda_adapter_l2,
                lambda_kl=args.lambda_kl,
                lambda_task=args.lambda_task,
                use_hybrid_manifold=(not args.no_hybrid_manifold),
                use_residual_adapter=(not args.no_residual_adapter),
                edge_strategy=args.edge_strategy,
                seed=args.seed,
                device=args.device,
            )
            cal = FrozenRouterCalibrator(model, config=cfg)
            entry = cal.calibrate(ag, probe_graphs, base_f1_mat, new_f1_scores)

        registry.add(entry)
        meta = entry.calibration_meta
        print(
            f"[Enrolled] {aid} | method={entry.calibration_method} | "
            f"probe_F1={meta.get('probe_mean_f1', 0.0):.4f} | "
            f"pair_acc={meta.get('probe_pairwise_acc', '-')} | "
            f"per_type={entry.per_type_f1}"
        )

    registry.save(args.registry_out)
    print(f"\n[OK] Saved AgentRegistry ({len(registry)} agents) -> {args.registry_out}")


if __name__ == "__main__":
    main()
