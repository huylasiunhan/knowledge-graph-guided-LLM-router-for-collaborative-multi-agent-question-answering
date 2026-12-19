# AgentRouter — Knowledge-Graph-Guided Multi-Agent LLM Router (with Few-Shot Agent Onboarding)

**AgentRouter** learns a knowledge-graph-guided heterogeneous routing policy (`HGTConv`) over collaborative multi-agent QA ensembles (LLM Backbones × Prompting Strategies) and extends the framework with **Few-Shot Inductive Agent Onboarding**: plug brand-new LLM agents or custom strategies into a trained router by scoring them on only a compact probe set ($M \approx 20\text{--}80$ questions), without retraining from scratch or rebuilding `.pt` graphs.

---

## Documentation

- **[Architecture Overview](docs/ARCHITECTURE.md)** — Refactored modular package layout, single-source YAML configs, and backward-compatibility notes.
- **[Paper Upgrade Specification](docs/PAPER_UPGRADE_FEWSHOT_ONBOARDING.md)** — Mathematical formulation of Stratified High-Variance Probe Selection, Frozen-Router Hybrid Manifold Embedding Inversion (Method 1), `InductiveRouterGNN` (Method 2), Closed-Form Ridge Calibration (Method 3), Dynamic Graph Injection, and the LOBO Benchmark Protocol.
- **[Onboarding & LOBO User Guide](docs/ONBOARDING_GUIDE.md)** — Step-by-step CLI commands to enroll new agents and run Leave-One-Backbone-Out experiments.

---

## Repository Structure

```text
.
├── configs/
│   ├── backbones.yaml                  # Canonical LLM backbone definitions
│   ├── strategies.yaml                 # Canonical QA strategy templates (raw, cot, sc, mad, react_reflect, summary)
│   └── experiments/                    # Base, LOBO, and new-agent onboarding YAML templates
├── docs/                               # Architecture, paper upgrade math, and user guides
├── graph_build/                        # Knowledge-graph extraction & PyG HeteroData builders
├── agentrouter_train/
│   ├── config.py                       # Unified config/spec loader & dynamic vocab discovery
│   ├── models/                         # RouterGNN & InductiveRouterGNN (Probe Cross-Attention)
│   ├── inference/                      # Shared QA prompts, AnswerCacheStore, API client, vLLM runner
│   ├── onboarding/                     # probe_selector, calibrator, graph_ops, registry
│   ├── trainer.py                      # Offline/online Trainer (supports LOBO & inductive training)
│   └── evaluator.py                    # Dynamic top-k sweep, per-type metrics, enrolled analytics
├── prompts/                            # Dataset question-type vocabs & legacy roles.json
├── scripts/                            # CLI entrypoints (graph build, cache, train, enroll, eval, LOBO)
├── tests/                              # Comprehensive pytest unit + integration + LOBO test suite
├── colab_train_and_eval.ipynb          # Base 2Wiki pipeline (graph build, vLLM cache, base train/eval)
├── colab_fewshot_onboarding.ipynb      # Checkpoint-aware few-shot new-agent onboarding pipeline
└── colab_lobo_benchmark.ipynb          # Checkpoint-aware LOBO & InductiveRouterGNN paper benchmark
```

---

## Standardized Models

| Group | Backbone ID | HuggingFace Model | VRAM (vLLM) | Usage |
| :--- | :--- | :--- | :--- | :--- |
| Base (24 agents = 4 × 6 roles) | `qwen2p5_7b_turbo` | `Qwen/Qwen2.5-7B-Instruct` | ~15 GB (BF16) | Base router training |
| Base | `llama3_8b_lite` | `meta-llama/Meta-Llama-3-8B-Instruct` | ~16 GB (BF16) | Base router training |
| Base *(LOBO held-out)* | `gpt_oss_20b` | `openai/gpt-oss-20b` | ~14 GB (MXFP4) | Base training / LOBO unseen backbone |
| Base | `mixtral_8x7b` | `nm-testing/Mixtral-8x7B-Instruct-v0.1-W4A16-quantized` | ~25 GB (W4A16) | Base router training |
| **New Onboarded Agents (#5)** | **`deepseek_r1_qwen7b`** | **`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`** *(ungated)* | **~15 GB (BF16)** | **Few-shot onboarding (`cot` + custom `verifier`)** |

---

## Quickstart

### 1. Environment Setup

```bash
conda create -n GraphRAG python=3.11 -y
conda activate GraphRAG
pip install -r requirements.txt
python -m spacy download en_core_web_trf
```

### 2. Build Graphs & Train Base Router

```bash
# Build heterogeneous graphs (2WikiMultihopQA example)
python scripts/build_graph_all.py \
  --task 2wiki --split train --limit 100 \
  --out_json data/2wiki_json --out_pyg data/2wiki_pyg.pt --embed 1 --use_llm 0

# Enrich question types & embed to ordered .pt
python scripts/enrich_question_type.py \
  --dataset 2wiki --in_dir data/2wiki_json --out_dir data/2wiki_json_typed --split train

python scripts/reembed_json_to_pt.py \
  --json_dir data/2wiki_json_typed --out_pt data/2wiki_train_pyg.pt \
  --embed 1 --model_name bert-base-uncased --pooling mean

# Precompute answers offline with vLLM (optional; supports --qids_file for probe-only scoring)
python scripts/precompute_cache_vllm.py \
  --pt_paths data/2wiki_train_pyg.pt data/2wiki_val_pyg.pt data/2wiki_test_pyg.pt \
  --json_dirs data/2wiki_train_json data/2wiki_val_json data/2wiki_test_json \
  --agents_cfg prompts/roles.json \
  --cache_path runs/2wiki/agent_answers_cache.jsonl

# Train RouterGNN offline from cache
python scripts/train_router.py \
  --pt_path data/2wiki_train_pyg.pt --json_dir data/2wiki_train_json \
  --val_pt_path data/2wiki_val_pyg.pt --val_json_dir data/2wiki_val_json \
  --test_pt_path data/2wiki_test_pyg.pt --test_json_dir data/2wiki_test_json \
  --out_dir runs/2wiki --dataset 2wiki --epochs 20 --device cuda --use_llm 0 --eval_allow_llm 0
```

### 3. Onboard a New Agent Without Retraining (Few-Shot Probe Scoring)

```bash
# 1) Select a compact 40-question stratified high-variance probe set
python scripts/select_probe_set.py \
  --pt_path data/2wiki_train_pyg.pt \
  --cache_path runs/2wiki/agent_answers_cache.jsonl \
  --num_probes 40 \
  --out runs/2wiki/probe_qids.json

# 2) Score & calibrate new agent(s) defined in YAML (takes ~1-2s on CPU once scored)
python scripts/enroll_agent.py \
  --agent_cfg configs/experiments/enroll_agent_example.yaml \
  --ckpt runs/2wiki/router.ckpt.pt \
  --probe_qids runs/2wiki/probe_qids.json \
  --pt_path data/2wiki_train_pyg.pt \
  --json_dir data/2wiki_train_json \
  --cache_path runs/2wiki/agent_answers_cache.jsonl \
  --registry_out runs/2wiki/agent_registry.pt \
  --score_backend vllm \
  --method frozen_inversion

# 3) Evaluate with the newly onboarded agent(s) dynamically injected
python scripts/eval_router.py \
  --ckpt runs/2wiki/router.ckpt.pt \
  --pt_path data/2wiki_test_pyg.pt \
  --cache_path runs/2wiki/agent_answers_cache.jsonl \
  --registry runs/2wiki/agent_registry.pt \
  --topk 3 --topk_sweep --per_agent
```

See [docs/ONBOARDING_GUIDE.md](docs/ONBOARDING_GUIDE.md) for `InductiveRouterGNN` (zero-gradient onboarding) and automated Leave-One-Backbone-Out (LOBO) benchmark commands.

---

## Running Tests

```bash
pytest -v tests/
```
