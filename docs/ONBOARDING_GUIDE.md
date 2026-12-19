# Few-Shot Agent Onboarding & LOBO User Guide

This guide walks through the end-to-end workflow for adding a brand-new agent (new LLM backbone and/or custom prompting strategy) to an existing **AgentRouter** without retraining from scratch, as well as running **Leave-One-Backbone-Out (LOBO)** evaluations.

> **Interactive Notebooks (Checkpoint-Aware, Colab + Local Ready):**
> - **[colab_fewshot_onboarding.ipynb](../colab_fewshot_onboarding.ipynb)** — Checks for an existing `router.ckpt.pt` (reuses it automatically or trains from scratch if absent), selects a compact probe set, enrolls the canonical 5th model (`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`), verifies zero base checkpoint drift via SHA-256, plots Before vs After charts, and exports a `.zip` report.
> - **[colab_lobo_benchmark.ipynb](../colab_lobo_benchmark.ipynb)** — Runs the full Leave-One-Backbone-Out benchmark holding out `BACKBONE::gpt_oss_20b` across probe sizes $M \in \{10, 20, 40, 80\}$ comparing Base-only, Zero-Shot ID, Closed-Form Ridge, Frozen Inversion (with/without adapter), `InductiveRouterGNN`, and Oracle upper bound, reusing saved checkpoints automatically.

---

## Standardized Model Roster

To keep experiments reproducible and GPU-friendly (verified on Colab Pro **A100 40GB / H100**), the project standardizes on **4 base backbones (24 base agents)** plus **1 canonical 5th backbone (2 new agents)** for few-shot onboarding:

| Role in Pipeline | Backbone ID | HuggingFace Model | Precision / VRAM | Agents |
| :--- | :--- | :--- | :--- | :--- |
| Base #1 | `BACKBONE::qwen2p5_7b_turbo` | `Qwen/Qwen2.5-7B-Instruct` | BF16 (~15 GB) | 6 strategies (`raw`, `cot`, `sc`, `mad`, `react_reflect`, `summary`) |
| Base #2 | `BACKBONE::llama3_8b_lite` | `meta-llama/Meta-Llama-3-8B-Instruct` | BF16 (~16 GB) | 6 strategies |
| Base #3 *(LOBO held-out)* | `BACKBONE::gpt_oss_20b` | `openai/gpt-oss-20b` | MXFP4 (~14 GB) | 6 strategies |
| Base #4 | `BACKBONE::mixtral_8x7b` | `nm-testing/Mixtral-8x7B-Instruct-v0.1-W4A16-quantized` | W4A16 (~25 GB) | 6 strategies |
| **New Agent Backbone (#5)** | **`BACKBONE::deepseek_r1_qwen7b`** | **`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`** *(ungated)* | **BF16 (~15 GB)** | **`cot`** (inherited) + **`verifier`** (brand-new strategy) |

**Why `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`?**
- **100% ungated** on HuggingFace (zero license gating issues on Colab).
- **Compact (~15 GB BF16)** — loads fast in vLLM on L4 24GB, A100 40GB, or H100.
- **Distinct reasoning paradigm (`<think>...</think>`)** natively supported by `agentrouter_train/inference/prompts.py`, testing both a **new backbone** (`cot`) and a **new unseen role** (`verifier`) simultaneously.
- For **LOBO benchmarking (`colab_lobo_benchmark.ipynb`)**, no extra model download is required: `BACKBONE::gpt_oss_20b` (6 agents) is held out from the existing 24-agent cache as the unseen backbone.

---

## Workflow 1: Plug a New Agent into an Existing `router.ckpt.pt` (Method 1)

### Step 1 — Select a Compact Probe Set (`probe_qids.json`)

Run once per trained router/dataset to select $M$ high-variance, type-stratified, semantically diverse probe questions:

```bash
python scripts/select_probe_set.py \
  --pt_path data/2wiki_train_pyg.pt \
  --cache_path runs/2wiki/agent_answers_cache.jsonl \
  --num_probes 40 \
  --strategy stratified_variance_diverse \
  --out runs/2wiki/probe_qids.json
```

### Step 2 — Declare the New Agent(s) in YAML

Create a small YAML file (see [configs/experiments/enroll_agent_example.yaml](../configs/experiments/enroll_agent_example.yaml)):

```yaml
agents:
  # Inherits `cot` prompt & top_k from configs/strategies.yaml automatically
  - id: "BACKBONE::deepseek_r1_qwen7b::AGENT::cot"
    backbone_id: "BACKBONE::deepseek_r1_qwen7b"
    role: "cot"
    model: "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    is_reasoning: true
    max_tokens: 4096

  # Or expand a full new backbone across multiple strategies at once:
  # - backbone_id: "BACKBONE::gemma3_12b"
  #   model: "google/gemma-3-12b-it"
  #   roles: ["raw", "cot", "sc", "mad", "react_reflect", "summary"]
```

### Step 3 — Score on the $M$ Probe Questions & Enroll (~1–2s calibration)

#### Option A: Score on-the-fly with local vLLM (only $M$ prompts instead of full train set!)
```bash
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
```

#### Option B: Pre-score probe questions separately via `precompute_cache_vllm.py --qids_file`
```bash
python scripts/precompute_cache_vllm.py \
  --pt_paths data/2wiki_train_pyg.pt \
  --json_dirs data/2wiki_train_json \
  --agents_cfg configs/experiments/enroll_agent_example.yaml \
  --qids_file runs/2wiki/probe_qids.json \
  --cache_path runs/2wiki/agent_answers_cache.jsonl

python scripts/enroll_agent.py \
  --agent_cfg configs/experiments/enroll_agent_example.yaml \
  --ckpt runs/2wiki/router.ckpt.pt \
  --probe_qids runs/2wiki/probe_qids.json \
  --pt_path data/2wiki_train_pyg.pt \
  --cache_path runs/2wiki/agent_answers_cache.jsonl \
  --registry_out runs/2wiki/agent_registry.pt \
  --score_backend cache \
  --method frozen_inversion
```

> Re-running `enroll_agent.py` with another YAML merges into the same `agent_registry.pt` — you can onboard agents incrementally over time without ever touching `router.ckpt.pt`.

### Step 4 — Evaluate with Enrolled Agents Dynamically Injected

```bash
python scripts/eval_router.py \
  --ckpt runs/2wiki/router.ckpt.pt \
  --pt_path data/2wiki_test_pyg.pt \
  --cache_path runs/2wiki/agent_answers_cache.jsonl \
  --registry runs/2wiki/agent_registry.pt \
  --topk 3 \
  --topk_sweep \
  --per_agent \
  --out_json runs/2wiki/eval_with_enrolled.json
```

Or pass `--enrolled_agents runs/2wiki/agent_registry.pt` directly to `scripts/train_router.py --eval_only`.

---

## Workflow 2: Train `InductiveRouterGNN` Once for Zero-Gradient Onboarding (Method 2)

```bash
# 1) Train InductiveRouterGNN once (auto-selects probe_qids.json if --probe_qids omitted)
python scripts/train_router.py \
  --router_arch inductive \
  --pt_path data/2wiki_train_pyg.pt \
  --json_dir data/2wiki_train_json \
  --val_pt_path data/2wiki_val_pyg.pt \
  --val_json_dir data/2wiki_val_json \
  --test_pt_path data/2wiki_test_pyg.pt \
  --test_json_dir data/2wiki_test_json \
  --out_dir runs/2wiki_inductive \
  --dataset 2wiki \
  --probe_size 40 \
  --agent_dropout 0.25 \
  --epochs 20 --device cuda --use_llm 0 --eval_allow_llm 0 --resume ""

# 2) Onboard any new agent with ZERO gradient steps (--method auto picks "inductive")
python scripts/enroll_agent.py \
  --agent_cfg configs/experiments/enroll_agent_example.yaml \
  --ckpt runs/2wiki_inductive/router.ckpt.pt \
  --probe_qids runs/2wiki_inductive/probe_qids.json \
  --pt_path data/2wiki_train_pyg.pt \
  --cache_path runs/2wiki_inductive/agent_answers_cache.jsonl \
  --registry_out runs/2wiki_inductive/agent_registry.pt \
  --method auto
```

---

## Workflow 3: Run Leave-One-Backbone-Out (LOBO) Benchmark on Existing Cache

If you already have a 24-agent cache (e.g., from `colab_train_and_eval.ipynb`), you can benchmark all onboarding methods immediately with **zero additional LLM calls**:

```bash
python scripts/run_lobo_benchmark.py \
  --train_pt data/2wiki_train_pyg.pt \
  --val_pt data/2wiki_val_pyg.pt \
  --test_pt data/2wiki_test_pyg.pt \
  --cache_path runs/2wiki/agent_answers_cache.jsonl \
  --held_out_backbone BACKBONE::gpt_oss_20b \
  --probe_sizes 10 20 40 80 \
  --dataset 2wiki \
  --include_inductive \
  --out_dir runs/lobo_gpt_oss_20b \
  --device cuda
```

Outputs:
- `runs/lobo_gpt_oss_20b/lobo_results.json` — full numeric metrics per method and probe size $M$.
- `runs/lobo_gpt_oss_20b/lobo_report.md` — ready-to-paste Markdown comparison table.
