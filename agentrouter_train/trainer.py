# -*- coding: utf-8 -*-
"""
Core Trainer for AgentRouter (supports both ``RouterGNN`` and ``InductiveRouterGNN``).

Improvements over legacy ``scripts/AgentTrainer.py``:
  - Dynamic backbone & role vocabulary discovery (no hardcoded 4x6 restriction).
  - Supports ``exclude_backbones`` for Leave-One-Backbone-Out (LOBO) experiments
    without rebuilding ``.pt`` graph files.
  - Supports ``AgentRegistry`` dynamic injection during evaluation.
  - Supports ``router_arch="inductive"`` with automatic probe bank setup and
    anti-memorization ``agent_dropout`` during training.
  - Uses unified ``AnswerCacheStore`` and ``agentrouter_train.config``.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import threading
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from tqdm import tqdm

from agentrouter_train.config import (
    discover_vocab_from_agents,
    load_agents_override,
)
from agentrouter_train.inference.api_client import OpenAILLM
from agentrouter_train.inference.cache_store import AnswerCacheStore
from agentrouter_train.inference.prompts import qid_md5
from agentrouter_train.io_utils import find_json_by_question, load_pyg, read_json, subgraph_blocks, truncate
from agentrouter_train.models.inductive_router import InductiveRouterGNN
from agentrouter_train.models.router_gnn import RouterGNN
from agentrouter_train.onboarding.graph_ops import filter_graph_agents, inject_enrolled_agents
from agentrouter_train.onboarding.registry import AgentRegistry
from agentrouter_train.text_utils import canon_for_match, exact_match, f1_score


def infer_metadata(graphs: Sequence[HeteroData]) -> Tuple[List[str], List[Tuple[str, str, str]]]:
    node_types, edge_types = set(), set()
    for g in graphs:
        node_types.update(g.node_types)
        edge_types.update(g.edge_types)
    return sorted(list(node_types)), sorted(list(edge_types))


def aggregate_answers(agent_answers: Dict[str, str], probs: Dict[str, float]) -> str:
    """
    Probability-weighted voting over canonicalized agent answers.
    Returns the most frequent raw answer from the winning canonical bucket.
    """
    buckets: Dict[str, float] = defaultdict(float)
    raw_map: Dict[str, List[str]] = defaultdict(list)
    for ag, ans in agent_answers.items():
        if not isinstance(ans, str) or not ans.strip():
            continue
        key = canon_for_match(ans)
        buckets[key] += float(probs.get(ag, 0.0))
        raw_map[key].append(ans)

    if not buckets:
        return ""

    best_key = max(buckets.items(), key=lambda x: x[1])[0]
    counter = Counter(raw_map[best_key])
    return counter.most_common(1)[0][0]


def soft_targets_from_f1(
    per_agent_f1: Dict[str, float],
    tau: float = 0.25,
    eps: float = 1e-3,
) -> Tuple[List[str], torch.Tensor]:
    names = list(per_agent_f1.keys())
    vals = torch.tensor([per_agent_f1[n] for n in names], dtype=torch.float32)
    if torch.all(vals <= 0):
        p = torch.ones_like(vals) / max(len(vals), 1)
    else:
        p = torch.softmax(vals / max(float(tau), 1e-6), dim=0)
    p = (1.0 - eps) * p + eps / max(len(vals), 1)
    return names, p


class Trainer:
    def __init__(self, args, graphs: Optional[List[HeteroData]] = None):
        self.args = args
        self.device = self._resolve_device(getattr(args, "device", "auto"))
        print(f"[Router] Using device: {self.device}")

        # 1) Load agent overrides (prompts/roles.json or YAML)
        self.agents_override: Dict[str, Dict[str, Any]] = {}
        agents_cfg = getattr(args, "agents_cfg", "")
        if agents_cfg and os.path.exists(agents_cfg):
            self.agents_override = load_agents_override(agents_cfg)
            print(f"[Trainer] Loaded agents override from {agents_cfg}: {len(self.agents_override)} entries")

        # 2) Optional enrolled agent registry
        self.registry: Optional[AgentRegistry] = None
        reg_path = getattr(args, "enrolled_agents", "") or getattr(args, "registry", "")
        if reg_path and os.path.exists(reg_path):
            self.registry = AgentRegistry.load(reg_path)
            self.agents_override.update(self.registry.to_agents_override())
            print(f"[Trainer] Loaded AgentRegistry from {reg_path}: {len(self.registry)} enrolled agents")

        if self.device == "mps":
            torch.set_default_dtype(torch.float32)

        # 3) Load training graphs + optional LOBO backbone exclusion
        raw_graphs: List[HeteroData] = list(graphs) if graphs is not None else load_pyg(args.pt_path)
        if not raw_graphs:
            raise RuntimeError(f"No graphs loaded from {getattr(args, 'pt_path', '<memory>')}")

        self.exclude_backbones: List[str] = list(getattr(args, "exclude_backbones", None) or [])
        if self.exclude_backbones:
            self.graphs = [
                filter_graph_agents(g, exclude_backbones=self.exclude_backbones, clone=True)
                for g in raw_graphs
            ]
            print(f"[Trainer] Excluded backbones={self.exclude_backbones} -> active agents={len(self._agent_list(self.graphs[0]))}")
        else:
            self.graphs = raw_graphs

        # 4) Dynamic vocab discovery from active agents (no hardcoded 4x6 failure!)
        active_agent_ids = self._agent_list(self.graphs[0]) or list(self.agents_override.keys())
        self.bb_vocab, self.role_vocab = discover_vocab_from_agents(
            active_agent_ids,
            fallback_bb=RouterGNN.DEFAULT_BB_VOCAB,
            fallback_role=RouterGNN.DEFAULT_ROLE_VOCAB,
        )
        print(f"[Vocab] backbones={self.bb_vocab} (#{len(self.bb_vocab)}), roles={self.role_vocab} (#{len(self.role_vocab)})")

        # 5) Infer graph metadata & build model
        self.metadata = self._infer_metadata(self.graphs)
        self.in_dim = int(self.graphs[0]["question"].x.size(-1))
        self.router_arch = str(getattr(args, "router_arch", "router_gnn") or "router_gnn").lower()
        self.model = self.build_model(metadata=self.metadata).to(self.device)

        if hasattr(self.model, "_type_vocab_list"):
            print(f"[TypeVocab] {len(self.model._type_vocab_list)} classes: {self.model._type_vocab_list}")

        self.opt = torch.optim.AdamW(self.model.parameters(), lr=float(getattr(args, "lr", 1e-4)), weight_decay=1e-4)

        # 6) LLM client
        out_dir = getattr(args, "out_dir", "runs/default")
        os.makedirs(out_dir, exist_ok=True)
        self.llm = OpenAILLM(
            model=getattr(args, "llm_model", "meta-llama/Llama-3.1-8B-Instruct"),
            temperature=float(getattr(args, "llm_temp", 0.9)),
            max_tokens=int(getattr(args, "llm_max_tokens", 3000)),
            log_dir=os.path.join(out_dir, "llm_logs"),
            stream=False,
            max_workers=int(getattr(args, "llm_workers_train", 8)),
        )
        self.use_llm = bool(getattr(args, "use_llm", 0)) and self.llm.available()
        self.llm.set_agents(self.agents_override)

        # 7) Cache & log paths
        self.cache_path = getattr(args, "cache_path", "") or os.path.join(out_dir, "agent_answers_cache.jsonl")
        self.cache_store = AnswerCacheStore(self.cache_path, auto_load=True)
        self.cache: Dict[str, Dict[str, Any]] = self.cache_store.raw_map  # backward-compat alias
        self.cache_lock = threading.Lock()

        self.correct_log = os.path.join(out_dir, "correct_train.jsonl")
        self.incorrect_log = os.path.join(out_dir, "incorrect_train.jsonl")
        self.val_correct_log = os.path.join(out_dir, "correct_val.jsonl")
        self.val_incorrect_log = os.path.join(out_dir, "incorrect_val.jsonl")
        self.test_correct_log = os.path.join(out_dir, "correct_test.jsonl")
        self.test_incorrect_log = os.path.join(out_dir, "incorrect_test.jsonl")
        self.debug_log = os.path.join(out_dir, "debug_train.logl")

    @staticmethod
    def _resolve_device(req: str) -> str:
        req = (req or "auto").lower()
        if req == "cpu":
            return "cpu"
        if req == "cuda" and torch.cuda.is_available():
            return "cuda"
        if req == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        if req == "auto":
            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        return "cpu"

    def build_model(self, metadata=None) -> torch.nn.Module:
        meta = metadata if metadata is not None else self.metadata
        if self.router_arch == "inductive":
            return InductiveRouterGNN(
                in_dim=self.in_dim,
                hid_dim=int(getattr(self.args, "hid_dim", 128)),
                num_layers=int(getattr(self.args, "layers", 2)),
                metadata=meta,
                dropout=float(getattr(self.args, "dropout", 0.2)),
                role_vocab=self.role_vocab,
                dataset_name=getattr(self.args, "dataset", None),
                use_instance_norm=bool(getattr(self.args, "use_instance_norm", 1)),
                probe_dropout=float(getattr(self.args, "probe_dropout", 0.25)),
                score_noise_std=float(getattr(self.args, "score_noise_std", 0.03)),
            )
        return RouterGNN(
            in_dim=self.in_dim,
            hid_dim=int(getattr(self.args, "hid_dim", 128)),
            num_layers=int(getattr(self.args, "layers", 2)),
            metadata=meta,
            dropout=float(getattr(self.args, "dropout", 0.2)),
            num_backbones=len(self.bb_vocab),
            num_roles=len(self.role_vocab),
            bb_vocab=self.bb_vocab,
            role_vocab=self.role_vocab,
            type_label_smoothing=float(getattr(self.args, "type_label_smoothing", 0.05)),
            use_instance_norm=bool(getattr(self.args, "use_instance_norm", 1)),
            dataset_name=getattr(self.args, "dataset", None),
        )

    def attach_probe_bank(
        self,
        probe_graphs: Sequence[HeteroData],
        agent_ids: Optional[Sequence[str]] = None,
    ) -> None:
        """
        Populate an ``InductiveRouterGNN``'s probe bank from ``probe_graphs`` + ``self.cache_store``.
        """
        if not isinstance(self.model, InductiveRouterGNN):
            return
        if not probe_graphs:
            raise ValueError("probe_graphs must be non-empty for InductiveRouterGNN.")

        aids = list(agent_ids) if agent_ids is not None else self._agent_list(probe_graphs[0])
        q_embs = torch.stack([g["question"].x.detach().float().cpu().reshape(-1) for g in probe_graphs], dim=0)
        qids = [self._qid_md5(getattr(g, "question_text", "") or "") for g in probe_graphs]
        qtypes = [getattr(g, "question_type", None) for g in probe_graphs]

        scores_by_agent: Dict[str, List[float]] = {aid: [] for aid in aids}
        for g, qid in zip(probe_graphs, qids):
            gold = getattr(g, "answer_text", "") or ""
            for aid in aids:
                ans = self.cache_store.get(qid, aid, default="") or ""
                scores_by_agent[aid].append(float(f1_score(ans, gold)))

        self.model.set_probe_bank(
            probe_q_embs=q_embs,
            probe_qids=qids,
            probe_types=qtypes,
            agent_probe_scores=scores_by_agent,
        )

        # Also register any enrolled agents from registry directly (zero-gradient!)
        if self.registry is not None:
            for entry in self.registry.values():
                if len(entry.probe_f1_scores) == len(probe_graphs):
                    self.model.register_agent_scores(entry.agent_id, entry.probe_f1_scores)

    def _infer_metadata(self, graphs: List[HeteroData]):
        return infer_metadata(graphs)

    @staticmethod
    def _qid_md5(question_text: str) -> str:
        return qid_md5(question_text)

    def _get_graph_json(self, json_dir: str, q_text: str) -> Optional[Dict[str, Any]]:
        if not json_dir or not os.path.isdir(json_dir):
            return None
        path = find_json_by_question(json_dir, q_text)
        return read_json(path) if path else None

    @staticmethod
    def _write_jsonl(path: str, obj: Dict[str, Any]):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    @staticmethod
    def _agent_list(data: HeteroData) -> List[str]:
        return [str(x) for x in (getattr(data, "agent_names", []) or [])]

    def _aggregate_answers(self, agent_answers: Dict[str, str], probs: Dict[str, float]) -> str:
        return aggregate_answers(agent_answers, probs)

    def _soft_targets_from_f1(self, per_agent_f1: Dict[str, float], tau: float = 0.7, eps: float = 1e-3):
        return soft_targets_from_f1(per_agent_f1, tau=tau, eps=eps)

    def _entropy_over_backbones(self, probs: torch.Tensor, agent_names: List[str]) -> torch.Tensor:
        groups = defaultdict(list)
        for i, name in enumerate(agent_names):
            m = re.match(r"^BACKBONE::(.+?)::AGENT::", name or "")
            bb = m.group(1) if m else "<UNK_BB>"
            groups[bb].append(i)
        device = probs.device
        masses = [probs[idxs].sum() for idxs in groups.values()]
        if not masses:
            return torch.zeros((), dtype=probs.dtype, device=device)
        masses_t = torch.stack(masses)
        q = masses_t / (masses_t.sum() + 1e-9)
        return -(q * (q + 1e-9).log()).sum()

    def _entropy_tensor(self, p: torch.Tensor) -> float:
        q = p / (p.sum() + 1e-9)
        return float((-(q * (q + 1e-9).log()).sum()).detach().cpu())

    # =========================
    # LLM answering with asyncio
    # =========================
    def _prepare_agent_job(
        self,
        graph_json: Optional[Dict[str, Any]],
        agent_id: str,
        question: str,
    ) -> Optional[Dict[str, Any]]:
        if graph_json is None:
            return None
        ctx = truncate(graph_json.get("context", ""))
        if agent_id in self.agents_override:
            ov = self.agents_override[agent_id]
            role = ov.get("role", agent_id)
            prompt = ov.get("prompt", "")
        else:
            role, prompt = agent_id, ""
            for a in graph_json.get("agents", []):
                if a.get("id") == agent_id:
                    role = a.get("role", agent_id)
                    prompt = a.get("prompt", "")
                    break
        ent_block, rel_block = subgraph_blocks(graph_json, agent_id)
        return {
            "agent_id": agent_id,
            "agent_role": role,
            "agent_prompt": prompt,
            "question": question,
            "context": ctx,
            "entity_block": ent_block,
            "relation_block": rel_block,
            "max_answer_words": 20,
        }

    async def _answers_for_agents_async(
        self,
        graph_json: Optional[Dict[str, Any]],
        agent_names: List[str],
        question: str,
        q_md5: str,
        allow_new_llm: bool = True,
    ) -> Dict[str, str]:
        out: Dict[str, str] = {}
        to_query: List[str] = []
        for ag in agent_names:
            cached = self.cache_store.get(q_md5, ag)
            if cached is not None:
                out[ag] = cached
            else:
                to_query.append(ag)

        if (not allow_new_llm) or (not self.use_llm) or (not to_query):
            for ag in to_query:
                out[ag] = "unanswerable"
            return out

        jobs, job_agents = [], []
        for ag in to_query:
            job = self._prepare_agent_job(graph_json, ag, question)
            if job is not None:
                jobs.append(job)
                job_agents.append(ag)

        if jobs:
            answers = await self.llm.answer_batch_async(
                jobs,
                concurrency=int(getattr(self.args, "llm_workers_train", 8)),
            )
            batch_rows = []
            for ag, ans in zip(job_agents, answers):
                out[ag] = ans
                batch_rows.append((q_md5, ag, ans))
            self.cache_store.put_many(batch_rows, flush=True)

            delay = float(getattr(self.args, "llm_delay", 0.0))
            if delay > 0:
                await asyncio.sleep(delay)

        for ag in to_query:
            out.setdefault(ag, "unanswerable")
        return out

    def _answers_for_agents_parallel(
        self,
        graph_json: Optional[Dict[str, Any]],
        agent_names: List[str],
        question: str,
        q_md5: str,
        allow_new_llm: bool = True,
    ) -> Dict[str, str]:
        # Fast synchronous path for offline cache mode (avoids per-sample asyncio loop overhead)
        if (not allow_new_llm) or (not self.use_llm):
            return {
                ag: (ans if (ans := self.cache_store.get(q_md5, ag)) is not None else "unanswerable")
                for ag in agent_names
            }
        return asyncio.run(
            self._answers_for_agents_async(graph_json, agent_names, question, q_md5, allow_new_llm=allow_new_llm)
        )

    def _maybe_apply_agent_dropout(self, data: HeteroData) -> HeteroData:
        """
        Randomly subsample agents during training (primarily for ``InductiveRouterGNN``)
        to enforce permutation & agent-pool generalization.
        """
        drop_rate = float(getattr(self.args, "agent_dropout", 0.0))
        if drop_rate <= 0.0:
            return data
        agent_names = self._agent_list(data)
        if len(agent_names) <= 3:
            return data
        n_keep = max(2, int(round(len(agent_names) * (1.0 - drop_rate))))
        if n_keep >= len(agent_names):
            return data
        keep = random.sample(agent_names, k=n_keep)
        return filter_graph_agents(data, keep_agents=keep, clone=True)

    # -------- Train one pass (KL: main + type) --------
    def train(self, graphs: List[HeteroData], json_dir: str = "", disable_tqdm: bool = False):
        """
        Train one epoch with sum of KL divergences:
          ``KL(softmax(logits) || target) + KL(softmax(task_logits) || target)``
        Works cleanly offline (purely from cache) even if ``json_dir`` is empty.
        """
        self.model.train()
        total_loss = 0.0
        total_em, total_f1, n_eval = 0.0, 0.0, 0

        order = list(range(len(graphs)))
        if getattr(self.args, "shuffle", False):
            random.shuffle(order)

        pbar = tqdm(order, desc="Train", disable=disable_tqdm)
        for idx in pbar:
            g_item = self._maybe_apply_agent_dropout(graphs[idx])
            data = g_item.to(self.device)

            q_text = getattr(data, "question_text", None)
            gold = getattr(data, "answer_text", None)
            if not isinstance(q_text, str) or not isinstance(gold, str):
                continue
            q_md5 = self._qid_md5(q_text)

            gjson = self._get_graph_json(json_dir, q_text) if (json_dir and self.use_llm) else None
            if json_dir and os.path.isdir(json_dir) and gjson is None and self.use_llm:
                continue

            out = self.model(data)
            logits = out["logits"] if isinstance(out, dict) else out
            task_logits = out.get("task_logits", None) if isinstance(out, dict) else None
            probs_main = F.softmax(logits, dim=-1)

            agent_names = self._agent_list(data)
            assert len(agent_names) == int(logits.numel()), "Agent names mismatch with logits size."

            agent_answers = self._answers_for_agents_parallel(
                gjson, agent_names, q_text, q_md5, allow_new_llm=True
            )
            per_agent_f1 = {ag: f1_score(agent_answers.get(ag, ""), gold) for ag in agent_names}
            names, target = self._soft_targets_from_f1(
                per_agent_f1,
                tau=float(getattr(self.args, "target_tau", 0.25)),
                eps=float(getattr(self.args, "label_smooth", 1e-3)),
            )

            name2i = {n: i for i, n in enumerate(names)}
            tgt = torch.zeros_like(probs_main)
            for i, ag in enumerate(agent_names):
                tgt[i] = target[name2i[ag]] if ag in name2i else 0.0
            tgt = tgt / (tgt.sum() + 1e-9)

            loss_main = F.kl_div(torch.log(probs_main + 1e-9), tgt, reduction="batchmean")
            if isinstance(task_logits, torch.Tensor) and task_logits.shape == logits.shape:
                probs_type = F.softmax(task_logits, dim=-1)
                loss_type = F.kl_div(torch.log(probs_type + 1e-9), tgt, reduction="batchmean")
            else:
                loss_type = torch.tensor(0.0, device=logits.device)

            loss = loss_main + loss_type

            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()

            total_loss += float(loss.detach().cpu())

            probs_map = {ag: float(probs_main[i].detach().cpu()) for i, ag in enumerate(agent_names)}
            final_pred = self._aggregate_answers(agent_answers, probs_map)
            em = exact_match(final_pred, gold)
            f1 = f1_score(final_pred, gold)
            total_em += em
            total_f1 += f1
            n_eval += 1

            pbar.set_postfix(
                loss=f"{total_loss/max(n_eval,1):.4f}",
                EM=f"{total_em/max(n_eval,1):.3f}",
                F1=f"{total_f1/max(n_eval,1):.3f}",
            )

            record = {
                "qid_md5": q_md5,
                "question": q_text,
                "gold": gold,
                "final_pred": final_pred,
                "EM": em,
                "F1": f1,
                "agent_probs": probs_map,
                "per_agent_answers": agent_answers,
                "per_agent_f1": per_agent_f1,
            }
            self._write_jsonl(self.correct_log if em == 1 else self.incorrect_log, record)

        avg_loss = total_loss / max(n_eval, 1)
        avg_em = total_em / max(n_eval, 1)
        avg_f1 = total_f1 / max(n_eval, 1)
        print(f"[Train/Epoch Summary] loss={avg_loss:.4f} EM={avg_em:.3f} F1={avg_f1:.3f}")
        return avg_loss, avg_em, avg_f1

    # -------- Evaluation (val/test) — supports enrolled AgentRegistry --------
    @torch.no_grad()
    def evaluate(
        self,
        graphs: List[HeteroData],
        json_dir: str = "",
        split_name: str = "val",
        allow_new_llm: bool = True,
        registry: Optional[AgentRegistry] = None,
        edge_strategy: str = "inherit_role_or_heuristic",
        disable_tqdm: bool = False,
    ) -> Tuple[float, float]:
        """
        Evaluate router on ``graphs`` (optionally injecting newly enrolled agents from ``registry``).
        Returns ``(avg_em, avg_f1)``.
        """
        from agentrouter_train.evaluator import RouterEvaluator

        eff_reg = registry if registry is not None else self.registry
        evaluator = RouterEvaluator(
            model=self.model,
            cache_store=self.cache_store,
            device=self.device,
            registry=eff_reg,
            edge_strategy=edge_strategy,
            answer_fetcher=(
                (lambda gjson, ags, q, md, allow: self._answers_for_agents_parallel(gjson, ags, q, md, allow_new_llm=allow))
                if (allow_new_llm and self.use_llm)
                else None
            ),
            json_loader=(lambda q: self._get_graph_json(json_dir, q)) if (json_dir and allow_new_llm and self.use_llm) else None,
        )

        if split_name == "val":
            ok_log, bad_log = self.val_correct_log, self.val_incorrect_log
        elif split_name == "test":
            ok_log, bad_log = self.test_correct_log, self.test_incorrect_log
        else:
            out_dir = getattr(self.args, "out_dir", "runs/default")
            ok_log = os.path.join(out_dir, f"correct_{split_name}.jsonl")
            bad_log = os.path.join(out_dir, f"incorrect_{split_name}.jsonl")

        metrics = evaluator.evaluate_split(
            graphs=graphs,
            topk=getattr(self.args, "topk_eval", None),
            split_name=split_name,
            allow_new_llm=allow_new_llm,
            ok_log_path=ok_log,
            bad_log_path=bad_log,
            disable_tqdm=disable_tqdm,
        )
        print(
            f"[Eval/{split_name}] EM={metrics['EM']:.3f} F1={metrics['F1']:.3f} "
            f"topk={getattr(self.args, 'topk_eval', 0)}"
        )
        return float(metrics["EM"]), float(metrics["F1"])
