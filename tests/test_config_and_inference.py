# -*- coding: utf-8 -*-
"""Tests for unified configuration, agent spec expansion, prompt parsing, cache store, and shims."""

import os

import pytest
import yaml

from agentrouter_train.config import (
    DEFAULT_BACKBONES_YAML,
    DEFAULT_ROLES_JSON,
    DEFAULT_STRATEGIES_YAML,
    discover_vocab_from_agents,
    extract_backbone_id,
    extract_role_id,
    get_hf_model_map,
    get_together_model_map,
    load_agents_override,
    load_backbones_config,
    load_strategies_config,
    parse_agent_id,
    resolve_agent_specs,
)
from agentrouter_train.inference.cache_store import AnswerCacheStore
from agentrouter_train.inference.prompts import (
    build_qa_messages,
    clean_answer,
    is_blank_or_unknown,
    qid_md5,
    unwrap_answer_text,
)


def test_agent_id_parsing_and_dynamic_vocab():
    assert parse_agent_id("BACKBONE::qwen2p5_7b_turbo::AGENT::cot") == ("qwen2p5_7b_turbo", "cot")
    assert parse_agent_id("backbone::DeepSeek-R1::agent::React-Reflect") == ("deepseek_r1", "react_reflect")
    assert parse_agent_id("custom_single_agent") == (None, None)

    assert extract_backbone_id("BACKBONE::mixtral_8x7b::AGENT::mad") == "BACKBONE::mixtral_8x7b"
    assert extract_backbone_id("plain_name") == "<UNK_BB>"
    assert extract_role_id("BACKBONE::mixtral_8x7b::AGENT::mad") == "mad"
    assert extract_role_id("Verifier-Agent") == "verifier_agent"

    # Supports arbitrary counts (not hardcoded 4x6)
    ids = [
        "BACKBONE::bb1::AGENT::raw",
        "BACKBONE::bb1::AGENT::cot",
        "BACKBONE::bb2::AGENT::raw",
        "BACKBONE::bb3::AGENT::verifier",
    ]
    bbs, roles = discover_vocab_from_agents(ids)
    assert bbs == ["bb1", "bb2", "bb3"]
    assert roles == ["cot", "raw", "verifier"]


def test_canonical_yaml_configs_and_roles_json():
    bbs = load_backbones_config(DEFAULT_BACKBONES_YAML)
    assert len(bbs) == 5
    assert "BACKBONE::qwen2p5_7b_turbo" in bbs
    assert "BACKBONE::deepseek_r1_qwen7b" in bbs
    assert get_hf_model_map()["BACKBONE::gpt_oss_20b"] == "openai/gpt-oss-20b"
    assert get_hf_model_map()["BACKBONE::deepseek_r1_qwen7b"] == "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    assert "BACKBONE::mixtral_8x7b" in get_together_model_map()

    strats = load_strategies_config(DEFAULT_STRATEGIES_YAML)
    assert set(strats.keys()) == {"raw", "cot", "sc", "mad", "react_reflect", "summary"}
    for name, cfg in strats.items():
        assert cfg["prompt"].strip()
        assert cfg["top_k"] > 0

    roles_map = load_agents_override(DEFAULT_ROLES_JSON)
    assert len(roles_map) == 24


def test_resolve_agent_specs_inheritance_and_shorthand(tmp_path):
    spec = {
        "agents": [
            {
                "id": "BACKBONE::deepseek_r1::AGENT::cot",
                "role": "cot",
                "model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
            },
            {
                "backbone_id": "gemma3_12b",
                "model": "google/gemma-3-12b-it",
                "roles": ["raw", "mad"],
            },
        ]
    }
    p = tmp_path / "new_agents.yaml"
    p.write_text(yaml.safe_dump(spec), encoding="utf-8")

    resolved = load_agents_override(str(p))
    assert len(resolved) == 3
    assert "BACKBONE::deepseek_r1::AGENT::cot" in resolved
    assert "BACKBONE::gemma3_12b::AGENT::raw" in resolved
    assert "BACKBONE::gemma3_12b::AGENT::mad" in resolved

    # Prompt and top_k inherited from strategies.yaml automatically
    cot_entry = resolved["BACKBONE::deepseek_r1::AGENT::cot"]
    assert "step-by-step" in cot_entry["prompt"]
    assert cot_entry["top_k"] == 40
    assert cot_entry["is_reasoning"] is True


def test_prompts_unwrapping_and_reasoning_guard():
    msgs_std = build_qa_messages("cot", "think", "Q?", "Ctx", max_answer_words=10, merge_system_into_user=False)
    assert len(msgs_std) == 2 and msgs_std[0]["role"] == "system"

    msgs_merged = build_qa_messages("cot", "think", "Q?", "Ctx", max_answer_words=10, merge_system_into_user=True)
    assert len(msgs_merged) == 1 and msgs_merged[0]["role"] == "user"

    # Standard JSON extraction
    assert unwrap_answer_text('{"answer": "Paris"}') == "Paris"
    # Reasoning tags (<think> and assistantfinal)
    assert unwrap_answer_text('<think>considering London vs Paris</think> {"answer": "Paris"}') == "Paris"
    assert unwrap_answer_text('analysis... assistantfinal {"answer": "1994"}') == "1994"

    # Truncated mid-reasoning guard prevents dumping raw CoT into answer
    trunc = clean_answer(
        "Let me carefully trace hop 1 and hop 2 without finishing",
        max_answer_words=20,
        finish_reason="length",
        is_reasoning=True,
    )
    assert trunc == "No answer"
    assert is_blank_or_unknown(trunc) is True
    assert is_blank_or_unknown("Paris") is False


def test_answer_cache_store_crud_and_purge(tmp_path):
    cpath = os.path.join(str(tmp_path), "cache.jsonl")
    store = AnswerCacheStore(cpath, auto_load=False)
    q1 = qid_md5("Where is Paris?")
    q2 = qid_md5("Who wrote Hamlet?")

    store.put(q1, "BACKBONE::bb1::AGENT::cot", "France")
    store.put_many([
        (q1, "BACKBONE::bb2::AGENT::cot", "No answer"),
        (q2, "BACKBONE::bb1::AGENT::raw", "Shakespeare"),
        (q2, "BACKBONE::bb2::AGENT::cot", "William Shakespeare"),
    ])

    assert len(store) == 4
    assert store.has(q1, "BACKBONE::bb1::AGENT::cot")
    assert store.get(q1, "BACKBONE::bb1::AGENT::cot") == "France"

    stats = store.stats_by_backbone()
    assert stats["BACKBONE::bb2"]["count"] == 2
    assert stats["BACKBONE::bb2"]["no_answer"] == 1

    # Reload from disk
    reloaded = AnswerCacheStore(cpath, auto_load=True)
    assert len(reloaded) == 4
    assert reloaded.get(q2, "BACKBONE::bb1::AGENT::raw") == "Shakespeare"

    # Purge a backbone atomically
    removed = reloaded.purge_backbones(["BACKBONE::bb2"])
    assert removed == 2
    assert len(reloaded) == 2
    assert not reloaded.has(q1, "BACKBONE::bb2::AGENT::cot")

    # Verify disk persistence after purge
    reloaded2 = AnswerCacheStore(cpath, auto_load=True)
    assert len(reloaded2) == 2


def test_backward_compatible_shims():
    from agentrouter_train.model import RouterGNN as LegacyRouterGNN
    from agentrouter_train.models.router_gnn import RouterGNN as NewRouterGNN
    from agentrouter_train.llm import OpenAILLM as LegacyLLM
    from agentrouter_train.inference.api_client import OpenAILLM as NewLLM
    from scripts.AgentTrainer import Trainer as LegacyTrainer
    from agentrouter_train.trainer import Trainer as NewTrainer

    assert LegacyRouterGNN is NewRouterGNN
    assert LegacyLLM is NewLLM
    assert LegacyTrainer is NewTrainer
