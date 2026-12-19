#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Precompute agent answers offline using vLLM (one backbone loaded at a time)
and write them into ``agent_answers_cache.jsonl`` compatible with AgentRouter.

Supports both:
  - Full dataset precomputation (default, 100% compatible with existing Colab pipeline)
  - Probe-only scoring for a brand-new agent via ``--qids_file runs/<exp>/probe_qids.json``
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agentrouter_train.config import load_agents_override
from agentrouter_train.inference.cache_store import AnswerCacheStore
from agentrouter_train.inference.vllm_runner import (
    DEFAULT_HF_MODEL_MAP,
    cleanup_vllm,
    collect_unique_questions,
    resolve_vllm_kwargs,
    run_vllm_for_agents,
)
from agentrouter_train.onboarding.probe_selector import load_probe_set


def parse_args():
    ap = argparse.ArgumentParser(description="Precompute agent answers offline using vLLM.")
    ap.add_argument("--pt_paths", nargs="+", required=True, help="List of .pt graph files (train/val/test)")
    ap.add_argument("--json_dirs", nargs="+", required=True, help="Matching list of JSON graph directories")
    ap.add_argument("--agents_cfg", type=str, default="prompts/roles.json", help="Agents JSON or YAML config")
    ap.add_argument("--cache_path", type=str, required=True, help="Output path for agent_answers_cache.jsonl")
    ap.add_argument(
        "--qids_file",
        type=str,
        default="",
        help="Optional probe_qids.json path to restrict inference to only M probe questions",
    )
    ap.add_argument(
        "--only_backbones",
        nargs="*",
        default=None,
        help="Optional subset of backbone IDs to run (e.g., BACKBONE::qwen2p5_7b_turbo)",
    )
    ap.add_argument(
        "--model_map_json",
        type=str,
        default="",
        help="Optional JSON string or file path overriding backbone_id -> HuggingFace model name",
    )
    ap.add_argument(
        "--mixtral_quant",
        type=str,
        default="auto",
        choices=["auto", "compressed-tensors", "fp8", "awq", "awq_marlin", "gptq", "gptq_marlin", "none"],
        help="Quantization for Mixtral-8x7B ('auto' detects W4A16/AWQ/FP8 automatically)",
    )
    ap.add_argument(
        "--purge_backbones",
        nargs="*",
        default=None,
        help="Optional backbone IDs to delete from cache before running inference",
    )
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--max_tokens_oss", type=int, default=4096, help="Higher token budget for reasoning models")
    ap.add_argument("--max_answer_words", type=int, default=20)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    ap.add_argument("--tensor_parallel_size", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=64)
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.cache_path)), exist_ok=True)

    model_map = dict(DEFAULT_HF_MODEL_MAP)
    if args.model_map_json:
        if os.path.isfile(args.model_map_json):
            with open(args.model_map_json, "r", encoding="utf-8") as f:
                model_map.update(json.load(f))
        else:
            model_map.update(json.loads(args.model_map_json))

    agents_map = load_agents_override(args.agents_cfg)
    agents = list(agents_map.values())

    cache_store = AnswerCacheStore(args.cache_path, auto_load=True)
    if args.purge_backbones:
        n_removed = cache_store.purge_backbones(args.purge_backbones)
        print(f"[Purge] Removed {n_removed} cached entries for {args.purge_backbones} from {args.cache_path}")

    allowed_qids = None
    if args.qids_file:
        probe_obj = load_probe_set(args.qids_file)
        allowed_qids = set(probe_obj["probe_qids"])
        print(f"[Info] Restricting inference to {len(allowed_qids)} probe questions from {args.qids_file}")

    samples = collect_unique_questions(args.pt_paths, args.json_dirs, allowed_qids=allowed_qids)
    print(f"[Info] Loaded {len(samples)} unique questions across {len(args.pt_paths)} split(s).")
    print(f"[Info] Existing cache entries: {len(cache_store)} ({args.cache_path})")

    written = run_vllm_for_agents(
        agents=agents,
        samples=samples,
        cache_store=cache_store,
        model_map=model_map,
        only_backbones=args.only_backbones,
        mixtral_quant=args.mixtral_quant,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        max_tokens_reasoning=args.max_tokens_oss,
        max_answer_words=args.max_answer_words,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        batch_size=args.batch_size,
    )
    print(f"\n[DONE] Cache ready at: {args.cache_path} (newly written: {written}, total: {len(cache_store)})")


if __name__ == "__main__":
    main()
