# -*- coding: utf-8 -*-
"""
Offline vLLM batch inference runner for both full dataset precomputation
and probe-only new-agent scoring.
"""

from __future__ import annotations

import gc
import os
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
from tqdm import tqdm

from agentrouter_train.config import get_hf_model_map
from agentrouter_train.inference.cache_store import AnswerCacheStore
from agentrouter_train.inference.prompts import build_qa_messages, clean_answer, qid_md5
from agentrouter_train.io_utils import find_json_by_question, load_pyg, read_json, truncate


DEFAULT_HF_MODEL_MAP: Dict[str, str] = {
    "BACKBONE::qwen2p5_7b_turbo": "Qwen/Qwen2.5-7B-Instruct",
    "BACKBONE::llama3_8b_lite": "meta-llama/Meta-Llama-3-8B-Instruct",
    "BACKBONE::gpt_oss_20b": "openai/gpt-oss-20b",
    "BACKBONE::mixtral_8x7b": "nm-testing/Mixtral-8x7B-Instruct-v0.1-W4A16-quantized",
}


def collect_unique_questions(
    pt_paths: Sequence[str],
    json_dirs: Sequence[str],
    allowed_qids: Optional[Set[str]] = None,
) -> Dict[str, Dict[str, str]]:
    """
    Collect ``{q_md5: {"question": q_text, "context": truncated_context}}`` across splits.
    If ``allowed_qids`` is provided, only loads those specific probe questions!
    """
    if len(pt_paths) != len(json_dirs):
        raise ValueError("pt_paths and json_dirs must have the same number of entries.")

    samples: Dict[str, Dict[str, str]] = {}
    for pt_path, json_dir in zip(pt_paths, json_dirs):
        if not os.path.exists(pt_path):
            print(f"[Warn] Skipping missing pt_path: {pt_path}")
            continue
        graphs = load_pyg(pt_path)
        for data in graphs:
            q_text = getattr(data, "question_text", None)
            if not isinstance(q_text, str) or not q_text.strip():
                continue
            md = qid_md5(q_text)
            if allowed_qids is not None and md not in allowed_qids:
                continue
            if md in samples:
                continue
            jpath = find_json_by_question(json_dir, q_text)
            if not jpath:
                continue
            gjson = read_json(jpath)
            ctx = truncate(gjson.get("context", ""))
            samples[md] = {"question": q_text, "context": ctx}
    return samples


def resolve_vllm_kwargs(
    backbone_id: str,
    hf_model: str,
    mixtral_quant: str = "auto",
    gpu_memory_utilization: float = 0.90,
    max_model_len: int = 8192,
    tensor_parallel_size: int = 1,
) -> Dict[str, Any]:
    """Compute safe vLLM ``LLM(...)`` initialization arguments per backbone architecture."""
    kwargs: Dict[str, Any] = {
        "model": hf_model,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": max_model_len,
        "tensor_parallel_size": tensor_parallel_size,
        "trust_remote_code": True,
    }

    model_lc = hf_model.lower()
    major, _ = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)

    if "mixtral" in backbone_id.lower() or "mixtral" in model_lc:
        kwargs["enforce_eager"] = True
        q = (mixtral_quant or "auto").lower()
        if q == "auto":
            if "w4a16" in model_lc or "compressed" in model_lc:
                kwargs["dtype"] = "float16"
            elif "awq" in model_lc:
                kwargs["quantization"] = "awq_marlin"
                kwargs["dtype"] = "float16"
            elif major >= 9:
                kwargs["quantization"] = "fp8"
            else:
                kwargs["dtype"] = "float16"
        elif q != "none":
            kwargs["quantization"] = q
            if q in ("awq", "awq_marlin", "gptq", "gptq_marlin", "compressed-tensors"):
                kwargs["dtype"] = "float16"
    elif "gpt-oss" in model_lc:
        pass
    else:
        kwargs["dtype"] = "bfloat16"

    return kwargs


def cleanup_vllm(llm: Any) -> None:
    """Release vLLM worker processes and GPU memory cleanly between backbones."""
    try:
        from vllm.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
        )
        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass
    try:
        del llm
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def run_vllm_for_agents(
    agents: Sequence[Dict[str, Any]],
    samples: Dict[str, Dict[str, str]],
    cache_store: AnswerCacheStore,
    model_map: Optional[Dict[str, str]] = None,
    only_backbones: Optional[Sequence[str]] = None,
    mixtral_quant: str = "auto",
    temperature: float = 0.2,
    top_p: float = 0.95,
    max_tokens: int = 512,
    max_tokens_reasoning: int = 4096,
    max_answer_words: int = 20,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.90,
    tensor_parallel_size: int = 1,
    batch_size: int = 64,
    run_sanity_check: bool = True,
) -> int:
    """
    Execute vLLM inference for uncached ``(question, agent)`` pairs grouped by model/backbone
    and stream cleaned results into ``cache_store``.
    Returns total number of newly computed answers.
    """
    resolved_map = dict(DEFAULT_HF_MODEL_MAP)
    resolved_map.update(get_hf_model_map())
    if model_map:
        resolved_map.update(model_map)

    by_backbone: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ag in agents:
        bb = str(ag.get("backbone_id", "")).strip() or f"MODEL::{ag.get('model', ag['id'])}"
        by_backbone[bb].append(ag)

    target_backbones = list(only_backbones) if only_backbones else list(by_backbone.keys())
    total_written = 0

    from vllm import LLM, SamplingParams

    for bb in target_backbones:
        if bb not in by_backbone:
            print(f"[Warn] Backbone '{bb}' not found in agent specs; skipping.")
            continue

        bb_agents = by_backbone[bb]
        # Explicit per-agent `model` overrides backbone map (crucial for brand-new models)
        hf_model = next((str(a["model"]).strip() for a in bb_agents if a.get("model")), None) or resolved_map.get(bb)
        if not hf_model:
            raise ValueError(f"No HuggingFace model mapped for backbone '{bb}'.")

        merge_sys = any(bool(a.get("merge_system_into_user", False)) for a in bb_agents) or ("mixtral" in hf_model.lower())
        is_reasoning = any(bool(a.get("is_reasoning", False)) for a in bb_agents) or (
            "gpt-oss" in hf_model.lower() or "deepseek-r1" in hf_model.lower()
        )

        pending: List[Tuple[str, str, List[Dict[str, str]]]] = []
        for md, qinfo in samples.items():
            for ag in bb_agents:
                aid = ag["id"]
                if cache_store.has(md, aid):
                    continue
                msgs = build_qa_messages(
                    agent_role=ag.get("role", aid),
                    agent_prompt=ag.get("prompt", ""),
                    question=qinfo["question"],
                    context=qinfo["context"],
                    max_answer_words=max_answer_words,
                    merge_system_into_user=merge_sys,
                )
                pending.append((md, aid, msgs))

        if not pending:
            print(f"[Skip] {bb}: all {len(samples) * len(bb_agents)} pairs already cached.")
            continue

        print(f"\n========== Loading {bb} -> {hf_model} ({len(pending)} prompts) ==========")
        llm_kwargs = resolve_vllm_kwargs(
            backbone_id=bb,
            hf_model=hf_model,
            mixtral_quant=mixtral_quant,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            tensor_parallel_size=tensor_parallel_size,
        )
        print(f"[vLLM] Init kwargs: {llm_kwargs}")
        llm = LLM(**llm_kwargs)

        eff_max_tokens = max_tokens_reasoning if is_reasoning else max_tokens
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=eff_max_tokens,
        )

        if run_sanity_check:
            sanity_msgs = build_qa_messages(
                agent_role="raw",
                agent_prompt="Answer the question briefly.",
                question="What is the capital of France?",
                context="Paris is the capital and most populous city of France.",
                max_answer_words=10,
                merge_system_into_user=merge_sys,
            )
            sanity_out = llm.chat(messages=[sanity_msgs], sampling_params=sampling_params, use_tqdm=False)
            sanity_first = sanity_out[0].outputs[0] if (sanity_out and sanity_out[0].outputs) else None
            sanity_raw = (sanity_first.text or "").strip() if sanity_first else ""
            sanity_fr = getattr(sanity_first, "finish_reason", None) if sanity_first else None
            sanity_ans = clean_answer(sanity_raw, max_answer_words=10, finish_reason=sanity_fr, is_reasoning=is_reasoning)
            print(f"[SanityCheck] {bb} finish_reason={sanity_fr!r} raw={sanity_raw[:160]!r} -> cleaned={sanity_ans!r}")
            if not sanity_raw or sanity_ans.lower() == "no answer":
                cleanup_vllm(llm)
                raise RuntimeError(
                    f"Sanity check FAILED for {bb} ({hf_model}): got empty/'No answer' output (raw={sanity_raw!r})."
                )

        truncated_count = 0
        pbar = tqdm(total=len(pending), desc=f"Infer[{bb}]", unit="prompt")
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            conv_batch = [item[2] for item in chunk]
            outputs = llm.chat(messages=conv_batch, sampling_params=sampling_params, use_tqdm=False)

            batch_rows: List[Tuple[str, str, str]] = []
            for (md, aid, _), out in zip(chunk, outputs):
                first = out.outputs[0] if out.outputs else None
                raw_txt = (first.text or "").strip() if first else ""
                fr = getattr(first, "finish_reason", None) if first else None
                if fr == "length":
                    truncated_count += 1
                ans = clean_answer(
                    raw_txt,
                    max_answer_words=max_answer_words,
                    finish_reason=fr,
                    is_reasoning=is_reasoning,
                )
                batch_rows.append((md, aid, ans))
            total_written += cache_store.put_many(batch_rows, flush=True)
            pbar.update(len(chunk))
        pbar.close()

        trunc_pct = truncated_count / max(len(pending), 1) * 100.0
        print(f"[Stats] {bb}: finish_reason=='length' = {truncated_count}/{len(pending)} ({trunc_pct:.2f}%)")
        print(f"[OK] Finished {bb}. Unloading model...")
        cleanup_vllm(llm)

    return total_written
