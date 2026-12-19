#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Dedicated evaluation script for AgentRouter checkpoints (base or with enrolled AgentRegistry).

Example:
  python scripts/eval_router.py \
      --ckpt runs/2wiki/router.ckpt.pt \
      --pt_path data/2wiki_test_pyg.pt \
      --cache_path runs/2wiki/agent_answers_cache.jsonl \
      --registry runs/2wiki/agent_registry.pt \
      --topk 3 \
      --out_json runs/2wiki/eval_with_enrolled.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agentrouter_train.evaluator import RouterEvaluator
from agentrouter_train.inference.cache_store import AnswerCacheStore
from agentrouter_train.io_utils import load_pyg
from agentrouter_train.onboarding.graph_ops import filter_graph_agents
from agentrouter_train.onboarding.registry import AgentRegistry
from scripts.enroll_agent import load_router_from_ckpt


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate AgentRouter with optional enrolled AgentRegistry.")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--pt_path", type=str, required=True)
    ap.add_argument("--cache_path", type=str, required=True)
    ap.add_argument("--registry", type=str, default="", help="Optional agent_registry.pt")
    ap.add_argument("--exclude_backbones", nargs="*", default=None)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--topk_sweep", action="store_true", help="Also sweep top-1..top-A")
    ap.add_argument("--per_agent", action="store_true", help="Also compute per-agent EM/F1")
    ap.add_argument("--edge_strategy", type=str, default="inherit_role_or_heuristic")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--out_json", type=str, default="")
    return ap.parse_args()


def main():
    args = parse_args()
    graphs = load_pyg(args.pt_path)
    model, ckpt = load_router_from_ckpt(args.ckpt, graphs[0], device=args.device)

    excl_bbs = args.exclude_backbones if args.exclude_backbones is not None else ckpt.get("exclude_backbones")
    if excl_bbs:
        graphs = [filter_graph_agents(g, exclude_backbones=excl_bbs, clone=True) for g in graphs]

    cache_store = AnswerCacheStore(args.cache_path, auto_load=True)
    registry = AgentRegistry.load(args.registry) if (args.registry and os.path.exists(args.registry)) else None

    evaluator = RouterEvaluator(
        model=model,
        cache_store=cache_store,
        device=args.device,
        registry=registry,
        edge_strategy=args.edge_strategy,
    )

    metrics = evaluator.evaluate_split(graphs, topk=args.topk, split_name="eval")
    report = {"summary": metrics}
    if args.topk_sweep:
        report["topk_sweep"] = evaluator.run_topk_sweep(graphs, split_name="eval")
    if args.per_agent:
        report["per_agent"] = evaluator.compute_per_agent_metrics(graphs)

    print(
        f"\n[Eval Summary] EM={metrics['EM']*100:.2f}% | F1={metrics['F1']*100:.2f}% | "
        f"Oracle EM={metrics['oracle_EM']*100:.2f}% | Oracle F1={metrics['oracle_F1']*100:.2f}%"
    )
    if registry is not None:
        ea = metrics["enrolled_analytics"]
        print(
            f"[Enrolled Analytics] count={ea['num_enrolled']} | "
            f"top-{args.topk} selection={ea['topk_selection_rate']*100:.1f}% | "
            f"top-1 selection={ea['top1_selection_rate']*100:.1f}% | "
            f"mean prob mass={ea['mean_prob_mass']*100:.2f}%"
        )

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"[OK] Saved evaluation report -> {args.out_json}")


if __name__ == "__main__":
    main()
