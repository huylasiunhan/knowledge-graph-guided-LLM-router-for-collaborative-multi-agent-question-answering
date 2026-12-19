#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Select a compact, high-information Probe Set (D_probe) for Few-Shot Agent Onboarding.

Example:
  python scripts/select_probe_set.py \
      --pt_path data/2wiki_train_pyg.pt \
      --cache_path runs/2wiki/agent_answers_cache.jsonl \
      --num_probes 40 \
      --strategy stratified_variance_diverse \
      --out runs/2wiki/probe_qids.json
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agentrouter_train.inference.cache_store import AnswerCacheStore
from agentrouter_train.io_utils import load_pyg
from agentrouter_train.onboarding.graph_ops import filter_graph_agents
from agentrouter_train.onboarding.probe_selector import save_probe_set, select_probe_set


def parse_args():
    ap = argparse.ArgumentParser(description="Select stratified high-variance probe questions.")
    ap.add_argument("--pt_path", type=str, required=True, help="Source .pt graph file (typically train or val)")
    ap.add_argument("--cache_path", type=str, default="", help="Cached base-agent answers JSONL")
    ap.add_argument("--num_probes", type=int, default=40, help="Number of probe questions M")
    ap.add_argument(
        "--strategy",
        type=str,
        default="stratified_variance_diverse",
        choices=["stratified_variance_diverse", "stratified", "random"],
    )
    ap.add_argument("--diversity_weight", type=float, default=0.45)
    ap.add_argument(
        "--exclude_backbones",
        nargs="*",
        default=None,
        help="Optional backbones to exclude when computing inter-agent variance (for strict LOBO)",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, required=True, help="Output probe_qids.json path")
    return ap.parse_args()


def main():
    args = parse_args()
    graphs = load_pyg(args.pt_path)
    if args.exclude_backbones:
        graphs = [filter_graph_agents(g, exclude_backbones=args.exclude_backbones, clone=True) for g in graphs]

    cache_store = AnswerCacheStore(args.cache_path, auto_load=True) if args.cache_path else None
    probe_obj = select_probe_set(
        graphs=graphs,
        cache_store=cache_store,
        num_probes=args.num_probes,
        strategy=args.strategy,
        diversity_weight=args.diversity_weight,
        seed=args.seed,
    )
    save_probe_set(probe_obj, args.out)
    print(f"[OK] Saved {probe_obj['num_probes']} probe questions -> {args.out}")
    print(f"     strategy={probe_obj['strategy']} | mean_f1_var={probe_obj['mean_f1_variance']:.4f}")
    print(f"     per_type_counts={probe_obj['per_type_counts']}")


if __name__ == "__main__":
    main()
