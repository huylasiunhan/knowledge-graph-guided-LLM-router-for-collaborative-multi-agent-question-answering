# Paper Upgrade: Few-Shot Inductive Agent Onboarding for KG-Guided Multi-Agent QA Routing

## 1. Motivation & Problem Formulation

In the baseline **AgentRouter** framework, each agent node $a \in \mathcal{A}$ in the heterogeneous knowledge graph $G = (\{q, \mathcal{E}, \mathcal{A}\}, \mathcal{R})$ is initialized using the pretrained BERT embedding of its string identifier (e.g., `BACKBONE::qwen2p5_7b_turbo::AGENT::cot`). Although the heterogeneous graph transformer (`HGTConv`) and bilinear-tanh scoring heads (`head_q`, `head_a`, `scorer`) share parameters across all agent nodes—making the forward pass structurally agnostic to the agent count $|\mathcal{A}|$—the baseline router is **transductive with respect to agent identities**:

- It memorizes the empirical strengths of the $A$ training agents from their fixed ID embeddings.
- Introducing a newly released LLM or custom prompt strategy $a_{\text{new}} \notin \mathcal{A}_{\text{base}}$ either produces uncalibrated guesses (from an unseen name string) or requires re-evaluating $a_{\text{new}}$ across the entire training set and retraining `RouterGNN` from scratch.

### Few-Shot Onboarding Objective

Given:
1. A base router trained on base agent pool $\mathcal{A}_{\text{base}}$ ($|\mathcal{A}_{\text{base}}| = A$),
2. A compact, representative **Probe Set** $\mathcal{D}_{\text{probe}} = \{(G_m, q_m, t_m, y_m)\}_{m=1}^{M}$ with $M \ll |\mathcal{D}_{\text{train}}|$ (typically $M \in [20, 80]$), and
3. Empirical QA scores of a new agent $a_{\text{new}}$ evaluated **only** on $\mathcal{D}_{\text{probe}}$:
   $$\mathbf{s}_{\text{new}} = \big[f_1(a_{\text{new}}, q_1), \dots, f_1(a_{\text{new}}, q_M)\big] \in [0, 1]^M,$$

our goal is to route queries across the expanded pool $\mathcal{A}_{\text{base}} \cup \{a_{\text{new}}\}$ with calibrated logits on unseen test questions—**without retraining the base router weights** and **without rebuilding `.pt` graph files**.

---

## 2. Component 1: Informative Probe Set Selection (`probe_selector.py`)

Randomly sampling $M$ probe questions wastes budget on trivial questions (where all agents achieve F1 = 1) or impossible questions (where all agents achieve F1 = 0). We construct $\mathcal{D}_{\text{probe}}$ using **Stratified High-Variance MMR Diversity Selection**:

1. **Type Stratification:** Partition the candidate pool by `question_type` (e.g., `comparison`, `inference`, `compositional`, `bridge_comparison` on 2WikiMultihopQA) and allocate quotas evenly.
2. **Inter-Agent Variance Filtering:** Using the cached answers of base agents $\mathcal{A}_{\text{base}}$ (strictly excluding any held-out agents in LOBO evaluations), compute each question's discriminative variance:
   $$v(q) = \operatorname{Var}_{a \in \mathcal{A}_{\text{base}}}\!\big(f_1(a, q)\big).$$
   Prefer strictly informative candidates ($v(q) > 0$).
3. **Greedy Diversity Selection (MMR):** Within each type bucket, iteratively add the candidate $q^*$ maximizing a convex combination of normalized variance $\tilde{v}(q)$ and semantic distance to previously selected probes $\mathcal{S}$:
   $$q^* = \arg\max_{q \notin \mathcal{S}} \left[ (1 - \gamma)\,\tilde{v}(q) + \gamma \cdot \frac{1 - \max_{p \in \mathcal{S}} \cos(\mathbf{h}_q, \mathbf{h}_p)}{2} \right],$$
   where $\mathbf{h}_q = \text{data}[\text{"question"}].x$ is the normalized question embedding and $\gamma \in [0, 1]$ (default $\gamma = 0.45$).

---

## 3. Component 2: Three Onboarding Calibration Methods

We implement and compare three complementary mechanisms covering both **drop-in compatibility with existing checkpoints** and **end-to-end inductive meta-routing**.

### Method 1 (Plug-and-Play, Zero Router Retraining): Frozen-Router Hybrid Manifold Embedding Inversion (`FrozenRouterCalibrator`)

Works directly on **any already-trained `RouterGNN` checkpoint** (`router.ckpt.pt`). All router weights $\theta$ are frozen in `eval()` mode.

#### 3.1 Hybrid Anchor-Manifold Parameterization
Directly optimizing an unconstrained vector $\mathbf{v}_{\text{new}} \in \mathbb{R}^{D_{\text{in}}}$ ($D_{\text{in}} = 768$) from only $M = 20\text{--}40$ probes risks drifting off the learned input manifold of `lin_a` and `HGTConv`. Instead, we parameterize $\mathbf{v}_{\text{new}}$ as a **warm-started convex anchor interpolation plus a regularized residual**:
$$\mathbf{v}_{\text{new}}(\boldsymbol{\alpha}, \boldsymbol{\delta}) = \sum_{i=1}^{A} \operatorname{softmax}(\boldsymbol{\alpha})_i \, \mathbf{x}_{a_i} + \boldsymbol{\delta}, \qquad \boldsymbol{\alpha} \in \mathbb{R}^{A},\; \boldsymbol{\delta} \in \mathbb{R}^{D_{\text{in}}},$$
where $\mathbf{X}_{\text{base}} = [\mathbf{x}_{a_1}, \dots, \mathbf{x}_{a_A}]^\top$ are the base agents' input embeddings.

The warm-start log-weights $\boldsymbol{\alpha}^{(0)}$ combine negative probe MAE (capturing both performance level and pattern), centered cosine similarity, and a small strategy role-match bonus $\eta_{\text{role}}$:
$$\alpha_i^{(0)} = \frac{1}{\tau_w}\Big( -\operatorname{MAE}(\mathbf{s}_{\text{new}}, \mathbf{s}_i) + 0.25\,\cos_{\text{centered}}(\mathbf{s}_{\text{new}}, \mathbf{s}_i) + \eta_{\text{role}}\,\mathbb{I}[\operatorname{role}(a_{\text{new}}) = \operatorname{role}(a_i)] \Big).$$

Once optimized, $\mathbf{v}_{\text{new}}^* = \sum_i \operatorname{softmax}(\boldsymbol{\alpha}^*)_i \mathbf{x}_{a_i} + \boldsymbol{\delta}^* \in \mathbb{R}^{D_{\text{in}}}$ collapses into a single standard node feature vector.

#### 3.1b Breaking the Frozen Subspace Bottleneck: Lightweight Per-Agent Residual Adapter
A key empirical finding when onboarding an **out-of-hull specialist** (a new LLM that excels on a question type where *all* base training backbones were weak) is that a frozen `lin_a -> HGTConv -> head_a` trained solely on $B$ base backbones spans a low-dimensional subspace aligned with those $B$ backbones. A single static input vector $\mathbf{v}_{\text{new}}$ alone therefore struggles to score high on an unseen specialty without interfering with other question types.

To overcome this bottleneck while keeping **100% of `router.ckpt.pt` strictly frozen**, `FrozenRouterCalibrator` matches the L2 norm of $\mathbf{v}_{\text{new}}$ to the mean norm of $\mathbf{X}_{\text{base}}$ (so injecting multiple new agents simultaneously never perturbs `HGTConv` attention over base agents) and jointly fits a tiny per-agent residual adapter $(\mathbf{w}_{\text{new}} \in \mathbb{R}^H, \mathbf{b}_{\text{type}} \in \mathbb{R}^T, b_0 \in \mathbb{R})$ (only $H + T + 1 \approx 133$ floats per new agent) directly in standardized z-score units on the frozen HGT question representation $\hat{\mathbf{q}}_h = \operatorname{norm}(\text{head}_q(\mathbf{q}))$:
$$\ell^{\text{raw}}_{m, \text{new}} = \ell^{\text{GNN}}_{m, \text{new}}(\mathbf{v}_{\text{new}}) + \sigma^{\text{base}}_m\Big(\mathbf{w}_{\text{new}}^\top \hat{\mathbf{q}}_{h,m} + b_{\text{type}}[t_m] + b_0\Big),$$
where $\sigma^{\text{base}}_m$ is the local dispersion of the base agents' raw logits on graph $m$ (1.0 when `use_instance_norm=False`). Setting `use_residual_adapter=False` cleanly toggles pure input-embedding inversion for ablation experiments.

#### 3.2 Pairwise Bradley-Terry + Base-Anchored Scale Normalization
For each probe graph $G_m$, we precompute the frozen anchor **pre-instance-norm** raw logits $\ell^{\text{raw}}_{m, i}$ and task logits $\ell^{\text{task}}_{m, i}$ for all $i \in \{1, \dots, A\}$. When `RouterGNN` is trained with `use_instance_norm=True`, raw logits can have an arbitrary small standard deviation (e.g., $\sigma \approx 0.08$). To keep calibration gradients at $O(1)$ softmax scale without shifting base anchors, we standardize both $\ell^{\text{raw}}_{m,\text{new}}$ and $\ell^{\text{raw}}_{m,i}$ using the **frozen base-agent mean and std** $(\mu_m^{\text{base}}, \sigma_m^{\text{base}})$:
$$\tilde{\ell}_{m, \text{new}} = \frac{\ell^{\text{raw}}_{m, \text{new}} - \mu_m^{\text{base}}}{\sigma_m^{\text{base}} + \epsilon}, \qquad \tilde{\ell}_{m, i} = \frac{\ell^{\text{raw}}_{m, i} - \mu_m^{\text{base}}}{\sigma_m^{\text{base}} + \epsilon}.$$

We define soft pairwise preference targets between $a_{\text{new}}$ and every base agent $a_i$:
$$y_{m, i} = \sigma\!\left(\frac{f_1(a_{\text{new}}, q_m) - f_1(a_i, q_m)}{\tau}\right).$$

Even a small probe set of $M = 40$ questions with $A = 18$ base agents generates $M \times A = 720$ pairwise calibration constraints! The optimization objective over $(\boldsymbol{\alpha}, \boldsymbol{\delta})$ is:
$$\mathcal{L}(\boldsymbol{\alpha}, \boldsymbol{\delta}) = \mathcal{L}_{\text{BT}}^{\text{main}} + \lambda_{\text{task}}\,\mathcal{L}_{\text{BT}}^{\text{task}} + \lambda_{\text{KL}}\,\mathcal{L}_{\text{KL}}^{(A+1)} + \lambda_{\alpha}\,\|\boldsymbol{\alpha} - \boldsymbol{\alpha}^{(0)}\|_2^2 + \lambda_{\delta}\,\|\boldsymbol{\delta}\|_2^2,$$
where
$$\mathcal{L}_{\text{BT}}^{\text{main}} = \frac{1}{MA}\sum_{m=1}^{M}\sum_{i=1}^{A} \operatorname{BCEWithLogits}\!\big(\ell^{\text{raw}}_{m,\text{new}} - \ell^{\text{raw}}_{m,i},\; y_{m,i}\big),$$
and $\mathcal{L}_{\text{KL}}^{(A+1)}$ aligns the $(A+1)$-way softmax over $[\ell^{\text{raw}}_{m,1:A}, \ell^{\text{raw}}_{m,\text{new}}]$ to the F1-induced soft target distribution. Convergence typically takes 100–120 Adam steps (~1–2 seconds on CPU).

---

### Method 2 (End-to-End Zero-Gradient Onboarding): `InductiveRouterGNN`

When training a router once from scratch is acceptable, **`InductiveRouterGNN`** (`agentrouter_train/models/inductive_router.py`) eliminates backbone-ID inputs entirely so that **any future agent is onboarded in a single forward pass with zero gradient steps**.

#### 3.3 Query-Conditioned Probe Cross-Attention (`ProbeCapabilityEncoder`)
Given the target question embedding $\mathbf{h}_q$, question type $t_q$, probe embeddings $\{\mathbf{h}_{q_m}, t_m\}_{m=1}^M$, and agent probe F1 matrix $S \in [0, 1]^{A \times M}$:

1. **Relative probe features:** Center each probe column across active agents: $\Delta S_{a, m} = S_{a, m} - \frac{1}{A}\sum_{a'} S_{a', m}$, forming per-(agent, probe) triples $[S_{a,m}, \Delta S_{a,m}, S_{a,m}^2]$.
2. **Type-aware query-to-probe attention:**
   $$\alpha_m(q) = \operatorname{softmax}_m\!\left(\frac{(W_Q \mathbf{h}_q)^\top (W_K \mathbf{h}_{q_m})}{\sqrt{H}} + b_{\text{type}}\,\mathbb{I}[t_q = t_m]\right).$$
3. **Gated capability pooling:** Combine score-modulated probe value vectors into query-conditioned $\mathbf{z}^{\text{query}}_a(q)$, global average $\mathbf{z}^{\text{global}}_a$, and summary statistics $\mathbf{z}^{\text{stats}}_a$, then fuse with a **role-only** embedding $\mathbf{e}_{\text{role}}(a)$ (with a dedicated `<UNK_ROLE>` slot for unseen custom strategies) before `HGTConv` message passing.
4. **Calibrated direct score residual:** Add a learnable scalar skip connection $w_{\text{dir}} \sum_{m=1}^M \alpha_m(q)\,\Delta S_{a,m}$ directly to `raw_logits` and `task_logits` to guarantee monotonic sensitivity to empirical probe gains even for out-of-distribution agent profiles.

#### 3.4 Anti-Memorization Training Regularization
Because training involves a finite pool of base agents, `InductiveRouterGNN` enforces four inductive regularizers during training:
- **Leave-One-Out (LOO) Probe Masking:** Automatically masks column $m$ whenever the current training question matches probe $q_m$ (zero target leakage).
- **Probe Dropout (`probe_dropout`):** Randomly drops a fraction of probes each training step for robustness to smaller $M$.
- **Score Jitter (`score_noise_std`):** Perturbs $S$ with $\mathcal{N}(0, \sigma^2)$ noise clamped to $[0, 1]$.
- **Agent Dropout (`agent_dropout`):** Randomly subsamples active agents per training step via `filter_graph_agents`.

---

### Method 3 (Fast Linear Baseline): `ClosedFormCalibrator`

Fits a global F1-to-logit slope $\hat{\beta}$ on frozen base agent logits across $\mathcal{D}_{\text{probe}}$, maps $a_{\text{new}}$'s probe scores onto the base logit scale $\hat{\ell}_{m, \text{new}} = \bar{\ell}_m + \hat{\beta}(f_1(a_{\text{new}}, q_m) - \bar{f}_{1, m})$, and solves Ridge Regression in closed form over frozen `head_q(q)` representations. Useful as an ultra-fast zero-backprop ablation baseline.

---

## 4. Component 3: Dynamic On-the-Fly Graph Injection (`graph_ops.py`)

To avoid rebuilding `.pt` datasets or calling LLMs to construct entity links for newly onboarded agents:
- **`filter_graph_agents`**: Clones a `HeteroData` graph in RAM, removes excluded backbones/agents, and remaps all agent-incident edge indices (`q2agent`, `q2agent_rev`, `manages`, `managed_by`).
- **`inject_enrolled_agents`**: Appends newly enrolled agents to `data["agent"].x`, connects bidirectional `q2agent`/`q2agent_rev` edges, and synthesizes `manages`/`managed_by` edges with zero LLM cost via:
  1. `inherit_role_or_heuristic` (default): inherits managed entities from an existing agent sharing the same normalized `role` (or falls back to `support`/`q_ref` heuristic for brand-new roles),
  2. `heuristic`: connects directly to question-hit (`support`/`q_ref`) and top-K entities, or
  3. `none`: isolates `q2agent` routing without entity edges (ablation).

---

## 5. Leave-One-Backbone-Out (LOBO) Evaluation Protocol

To rigorously validate zero-retrain onboarding without requiring new API runs:
1. Hold out one complete backbone (6 agents, e.g., `BACKBONE::gpt_oss_20b`) from `train`, `val`, and `test` via `filter_graph_agents`.
2. Train the base router on the remaining 3 backbones (18 agents).
3. Select $M \in \{10, 20, 40, 80\}$ probe questions strictly from the base pool.
4. Enroll the 6 unseen agents using only their $M$ probe scores and compare on `test`:
   - `base_only` (18 agents)
   - `zero_shot_id` (naive ID injection without probe calibration)
   - `closed_form_ridge` (Method 3)
   - `frozen_inversion` (Method 1)
   - `inductive_router` (Method 2)
   - `oracle` (upper bound across all 24 agents)
5. Track **Test EM**, **Test F1**, **Enrolled Top-k Selection Rate**, **Enrolled Top-1 Rate**, and **Mean Enrolled Probability Mass** across question types.

### Real-World New-Model Onboarding Setup (`colab_fewshot_onboarding.ipynb`)
Beyond LOBO evaluation on the 4 base backbones, we standardize on **`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`** (`BACKBONE::deepseek_r1_qwen7b`, ungated, ~15 GB BF16 VRAM) as the canonical **5th unseen backbone** to demonstrate live onboarding of both:
1. **`BACKBONE::deepseek_r1_qwen7b::AGENT::cot`** — unseen reasoning model paired with an existing strategy (`cot`), and
2. **`BACKBONE::deepseek_r1_qwen7b::AGENT::verifier`** — unseen reasoning model paired with a **brand-new custom strategy** (`verifier`, mapped to `<UNK_ROLE>` in `InductiveRouterGNN` and heuristic/q-ref entity links in `graph_ops.py`).
