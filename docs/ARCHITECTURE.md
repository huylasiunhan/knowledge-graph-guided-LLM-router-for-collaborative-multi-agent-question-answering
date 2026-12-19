# AgentRouter Refactored Architecture

This document describes the modular codebase structure after refactoring **AgentRouter** to support **Few-Shot Inductive Agent Onboarding** (adding new LLM agents via a small probe set without retraining the router from scratch) while keeping 100% backward compatibility with existing checkpoints, caches, and `colab_train_and_eval.ipynb`.

---

## 1. High-Level Architecture

```mermaid
flowchart LR
    subgraph CFG["1. Configuration Layer (configs/ & prompts/)"]
        BB["configs/backbones.yaml"]
        ST["configs/strategies.yaml"]
        EX["configs/experiments/*.yaml"]
        PR["prompts/{dataset}.json, roles.json"]
    end

    subgraph GRAPH["2. Graph Build Layer (graph_build/)"]
        GB["build_graph_all.py -> *.graph.json -> *.pt"]
    end

    subgraph CORE["3. Core Library (agentrouter_train/)"]
        MOD["models/<br/>RouterGNN & InductiveRouterGNN"]
        INF["inference/<br/>prompts, cache_store, api_client, vllm_runner"]
        ONB["onboarding/<br/>probe_selector, calibrator, graph_ops, registry"]
        TRN["trainer.py & evaluator.py"]
    end

    subgraph CLI["4. Thin CLI Scripts (scripts/)"]
        S1["train_router.py / precompute_cache_vllm.py"]
        S2["select_probe_set.py / enroll_agent.py"]
        S3["eval_router.py / run_lobo_benchmark.py"]
    end

    CFG --> CORE
    GRAPH --> CORE
    CORE --> CLI
```

---

## 2. Directory & Module Breakdown

| Path | Responsibility |
| :--- | :--- |
| `configs/backbones.yaml` | Single source of truth for backbone metadata (`hf_model`, `together_model`, `quantization`, `is_reasoning`, `max_tokens`). |
| `configs/strategies.yaml` | Canonical QA reasoning strategies (`raw`, `cot`, `sc`, `mad`, `react_reflect`, `summary`) with prompt templates and `top_k`. |
| `configs/experiments/` | Experiment presets (`2wiki_base.yaml`, `2wiki_lobo.yaml`, `enroll_agent_example.yaml`). |
| `agentrouter_train/config.py` | Agent-ID parsing (`parse_agent_id`, `discover_vocab_from_agents`) and YAML/JSON spec resolution with automatic role-prompt inheritance. |
| `agentrouter_train/models/router_gnn.py` | Base heterogeneous graph router (`RouterGNN`) supporting dynamic agent counts, arbitrary backbone/role vocabs, and pre-norm `raw_logits` export. |
| `agentrouter_train/models/inductive_router.py` | Paper upgrade Method 2 (`InductiveRouterGNN` + `ProbeCapabilityEncoder`) with Query-to-Probe Cross-Attention and zero-gradient agent onboarding. |
| `agentrouter_train/inference/prompts.py` | Shared QA chat prompt builder, reasoning-tag unwrapper (`<think>`, `assistantfinal`), and answer cleaner. |
| `agentrouter_train/inference/cache_store.py` | Thread-safe `AnswerCacheStore` over `agent_answers_cache.jsonl` with purge, backbone diagnostics, and F1/EM matrix extraction. |
| `agentrouter_train/inference/api_client.py` | Async Together/OpenAI wrapper (`OpenAILLM`) backed by shared prompt utilities. |
| `agentrouter_train/inference/vllm_runner.py` | Offline vLLM batch runner supporting both full-split precomputation and probe-only scoring (`allowed_qids`). |
| `agentrouter_train/onboarding/probe_selector.py` | Stratified high-variance + MMR semantic diversity probe set selection (`probe_qids.json`). |
| `agentrouter_train/onboarding/graph_ops.py` | In-RAM `filter_graph_agents` (for LOBO hold-out) and `inject_enrolled_agents` (for zero-rebuild dynamic node & edge attachment). |
| `agentrouter_train/onboarding/calibrator.py` | Method 1 (`FrozenRouterCalibrator` with Hybrid Manifold + Bradley-Terry calibration) and Method 3 (`ClosedFormCalibrator` Ridge baseline). |
| `agentrouter_train/onboarding/registry.py` | Persistent `AgentRegistry` (`agent_registry.pt`) storing `EnrolledAgent` records. |
| `agentrouter_train/trainer.py` | Unified `Trainer` supporting both `RouterGNN` and `InductiveRouterGNN`, `--exclude_backbones`, `agent_dropout`, and dynamic vocabs. |
| `agentrouter_train/evaluator.py` | Stateless `RouterEvaluator` with dynamic top-k sweeps (`1..A`), per-type EM/F1, Oracle upper bound, and enrolled-agent routing analytics. |

---

## 3. Backward Compatibility Guarantees

1. **Legacy imports preserved:**
   - `from agentrouter_train.model import RouterGNN` (shim re-export)
   - `from agentrouter_train.llm import OpenAILLM` (shim re-export)
   - `from AgentTrainer import Trainer` inside `scripts/` (shim re-export)
2. **Legacy checkpoints & caches preserved:**
   - Existing `router.ckpt.pt` state dicts load cleanly into `RouterGNN` without weight conversion.
   - Existing `agent_answers_cache.jsonl` line format (`{"qid_md5", "agent_id", "answer"}`) is unchanged.
3. **Existing Colab notebook (`colab_train_and_eval.ipynb`) preserved:**
   - Every CLI flag on `scripts/precompute_cache_vllm.py` and `scripts/train_router.py` remains valid and produces the exact expected output files (`router.ckpt.pt`, `epoch_train_log.jsonl`, `eval_only_topk1_24_results.jsonl`).
