# -*- coding: utf-8 -*-
"""
Dedicated Evaluation Suite for AgentRouter (Base, Enrolled, and LOBO Benchmarks).

Supports:
  - Dynamic top-k sweeps over ``1..num_agents`` (no hardcoded 1..24)
  - On-the-fly evaluation with ``AgentRegistry`` across all 3 onboarding methods:
      1. ``frozen_inversion`` (inject calibrated ``node_embedding`` into ``HeteroData``)
      2. ``closed_form`` (append ridge-regressed raw logits to frozen base logits)
      3. ``inductive`` (zero-gradient forward pass in ``InductiveRouterGNN``)
  - Per-question-type EM/F1 breakdown & enrolled-agent routing analytics
  - Oracle upper bound & per-agent metrics computation
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from tqdm import tqdm

from agentrouter_train.inference.cache_store import AnswerCacheStore
from agentrouter_train.inference.prompts import qid_md5
from agentrouter_train.models.inductive_router import InductiveRouterGNN
from agentrouter_train.models.router_gnn import RouterGNN
from agentrouter_train.onboarding.graph_ops import inject_enrolled_agents
from agentrouter_train.onboarding.registry import AgentRegistry, EnrolledAgent
from agentrouter_train.text_utils import exact_match, f1_score
from agentrouter_train.trainer import aggregate_answers


class RouterEvaluator:
    """
    Stateless evaluator wrapping a router model, answer cache, and optional ``AgentRegistry``.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        cache_store: AnswerCacheStore,
        device: str = "cpu",
        registry: Optional[AgentRegistry] = None,
        edge_strategy: str = "inherit_role_or_heuristic",
        answer_fetcher: Optional[Callable] = None,
        json_loader: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    ):
        self.model = model
        self.cache_store = cache_store
        self.device = torch.device(device)
        self.registry = registry
        self.edge_strategy = edge_strategy
        self.answer_fetcher = answer_fetcher
        self.json_loader = json_loader

        # Automatically register probe scores on InductiveRouterGNN if registry is present
        if isinstance(self.model, InductiveRouterGNN) and self.registry is not None:
            m_bank = int(self.model._probe_q_embs.size(0))
            for entry in self.registry.values():
                if m_bank > 0 and len(entry.probe_f1_scores) == m_bank:
                    self.model.register_agent_scores(entry.agent_id, entry.probe_f1_scores)

    @torch.no_grad()
    def score_graph(self, data: HeteroData) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
        """
        Compute ``(agent_names, raw_logits, probs)`` for ``data``, transparently
        injecting any agents registered in ``self.registry``.
        """
        self.model.eval()
        entries: List[EnrolledAgent] = self.registry.values() if self.registry is not None else []

        if not entries:
            g_dev = data.to(self.device)
            out = self.model(g_dev)
            logits = out["logits"] if isinstance(out, dict) else out
            raw_logits = out.get("raw_logits", logits) if isinstance(out, dict) else logits
            probs = F.softmax(logits, dim=-1)
            agent_names = [str(a) for a in getattr(g_dev, "agent_names", [])]
            return agent_names, raw_logits, probs

        # Split enrolled entries into graph-injected (frozen_inversion / inductive) vs closed_form
        graph_entries = [e for e in entries if e.calibration_method != "closed_form"]
        cf_entries = [e for e in entries if e.calibration_method == "closed_form" and e.closed_form_weights is not None]

        g_work = data
        if graph_entries:
            g_work = inject_enrolled_agents(
                g_work,
                graph_entries,
                edge_strategy=self.edge_strategy,
                overwrite_existing=True,
                clone=True,
            )

        g_dev = g_work.to(self.device)
        agent_names = [str(a) for a in getattr(g_dev, "agent_names", [])]

        has_adapters = any(e.adapter_w is not None for e in graph_entries)
        if (cf_entries or has_adapters) and isinstance(self.model, RouterGNN):
            enc = self.model.encode_graph(g_dev)
            raw_logits = enc["raw_logits"].clone()
            qh = enc["qh"][0]  # [H]
            qh_norm = F.normalize(qh, p=2, dim=0)
            type_id = enc.get("type_id", None)

            # Apply lightweight per-agent residual adapters for graph-injected enrolled agents
            # Adapters are calibrated in standardized z-score units and scaled by the local
            # base-agent logit dispersion so they stay calibrated across arbitrary test graphs.
            if has_adapters:
                enrolled_set = {e.agent_id for e in graph_entries}
                base_idxs = [i for i, aid in enumerate(agent_names) if aid not in enrolled_set]
                if getattr(self.model, "use_instance_norm", False) and len(base_idxs) > 1:
                    local_scale = float(raw_logits[base_idxs].std(unbiased=False).item()) + 1e-6
                else:
                    local_scale = 1.0

                for e in graph_entries:
                    if e.adapter_w is None or e.agent_id not in agent_names:
                        continue
                    idx = agent_names.index(e.agent_id)
                    aw = e.adapter_w.to(self.device)
                    res = torch.dot(qh_norm, aw) + float(e.adapter_bias)
                    if (
                        e.adapter_type_bias is not None
                        and type_id is not None
                        and 0 <= int(type_id) < e.adapter_type_bias.numel()
                    ):
                        res = res + e.adapter_type_bias.to(self.device)[int(type_id)]
                    raw_logits[idx] = raw_logits[idx] + local_scale * res

            # Append closed-form ridge baselines if any
            if cf_entries:
                extra_logits: List[torch.Tensor] = []
                for e in cf_entries:
                    w = e.closed_form_weights.to(self.device)
                    pred = torch.dot(qh, w[:-1]) + w[-1]
                    if e.agent_id in agent_names:
                        raw_logits[agent_names.index(e.agent_id)] = pred
                    else:
                        extra_logits.append(pred)
                        agent_names.append(e.agent_id)
                if extra_logits:
                    raw_logits = torch.cat([raw_logits, torch.stack(extra_logits, dim=0)], dim=0)

            logits = raw_logits
            if getattr(self.model, "use_instance_norm", False) and logits.numel() > 1:
                logits = (logits - logits.mean()) / (logits.std(unbiased=False) + 1e-6)
            probs = F.softmax(logits, dim=-1)
            return agent_names, raw_logits, probs

        out = self.model(g_dev)
        logits = out["logits"] if isinstance(out, dict) else out
        raw_logits = out.get("raw_logits", logits) if isinstance(out, dict) else logits
        probs = F.softmax(logits, dim=-1)
        return agent_names, raw_logits, probs

    def _fetch_answers(
        self,
        agent_names: List[str],
        q_text: str,
        q_md5: str,
        allow_new_llm: bool,
    ) -> Dict[str, str]:
        if allow_new_llm and self.answer_fetcher is not None:
            gjson = self.json_loader(q_text) if self.json_loader is not None else None
            return self.answer_fetcher(gjson, agent_names, q_text, q_md5, allow_new_llm)

        out: Dict[str, str] = {}
        for ag in agent_names:
            ans = self.cache_store.get(q_md5, ag)
            out[ag] = ans if ans is not None else "unanswerable"
        return out

    @staticmethod
    def _write_jsonl(path: str, obj: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    @torch.no_grad()
    def evaluate_split(
        self,
        graphs: Sequence[HeteroData],
        topk: Optional[int] = 3,
        split_name: str = "test",
        allow_new_llm: bool = False,
        ok_log_path: Optional[str] = None,
        bad_log_path: Optional[str] = None,
        disable_tqdm: bool = False,
    ) -> Dict[str, Any]:
        """
        Evaluate on ``graphs`` and return rich metrics including EM, F1, per-type metrics,
        oracle upper bound, and enrolled-agent selection statistics.
        """
        self.model.eval()
        for p in (ok_log_path, bad_log_path):
            if p and os.path.exists(p):
                os.remove(p)

        enrolled_ids = set(self.registry.list_ids()) if self.registry is not None else set()

        total_em, total_f1 = 0.0, 0.0
        oracle_em_sum, oracle_f1_sum = 0.0, 0.0
        n_eval = 0

        type_em: Dict[str, List[float]] = defaultdict(list)
        type_f1: Dict[str, List[float]] = defaultdict(list)
        selected_counts: Counter = Counter()
        enrolled_selected_questions = 0
        enrolled_top1_questions = 0
        enrolled_prob_mass_sum = 0.0

        pbar = tqdm(range(len(graphs)), desc=f"Evaluate[{split_name}]", disable=disable_tqdm)
        for idx in pbar:
            data = graphs[idx]
            q_text = getattr(data, "question_text", None)
            gold = getattr(data, "answer_text", None)
            if not isinstance(q_text, str) or not isinstance(gold, str):
                continue
            q_md5 = qid_md5(q_text)

            agent_names, _, probs = self.score_graph(data)
            A = len(agent_names)
            assert A == int(probs.numel()), "Agent names mismatch with probs size."

            all_answers = self._fetch_answers(agent_names, q_text, q_md5, allow_new_llm=allow_new_llm)

            k = A if (topk is None or int(topk) <= 0 or int(topk) > A) else int(topk)
            order_idx = sorted(range(A), key=lambda i: (-float(probs[i]), i))
            sel_idx = order_idx[:k]
            sel_agents = [agent_names[i] for i in sel_idx]

            probs_all = {ag: float(probs[i].detach().cpu()) for i, ag in enumerate(agent_names)}
            probs_topk = {ag: probs_all[ag] for ag in sel_agents}
            answers_topk = {ag: all_answers.get(ag, "") for ag in sel_agents}

            final_pred = aggregate_answers(answers_topk, probs_topk)
            em = exact_match(final_pred, gold)
            f1 = f1_score(final_pred, gold)

            # Oracle over ALL available agents (base + enrolled)
            o_em = max((exact_match(all_answers.get(ag, ""), gold) for ag in agent_names), default=0)
            o_f1 = max((f1_score(all_answers.get(ag, ""), gold) for ag in agent_names), default=0.0)

            total_em += em
            total_f1 += f1
            oracle_em_sum += o_em
            oracle_f1_sum += o_f1
            n_eval += 1

            qt_raw = getattr(data, "question_type", None)
            qt = qt_raw.strip().lower() if isinstance(qt_raw, str) and qt_raw.strip() else "__unknown__"
            type_em[qt].append(float(em))
            type_f1[qt].append(float(f1))

            for ag in sel_agents:
                selected_counts[ag] += 1
            if enrolled_ids:
                if any(ag in enrolled_ids for ag in sel_agents):
                    enrolled_selected_questions += 1
                if sel_agents and sel_agents[0] in enrolled_ids:
                    enrolled_top1_questions += 1
                enrolled_prob_mass_sum += sum(probs_all.get(ag, 0.0) for ag in enrolled_ids)

            pbar.set_postfix(
                EM=f"{total_em/max(n_eval,1):.3f}",
                F1=f"{total_f1/max(n_eval,1):.3f}",
                topk=k,
            )

            record = {
                "qid_md5": q_md5,
                "question": q_text,
                "question_type": qt,
                "gold": gold,
                "final_pred": final_pred,
                "EM": em,
                "F1": f1,
                "topk": k,
                "selected_agents": sel_agents,
                "agent_probs_topk": probs_topk,
                "per_agent_answers_topk": answers_topk,
            }
            if em == 1 and ok_log_path:
                self._write_jsonl(ok_log_path, record)
            elif em == 0 and bad_log_path:
                self._write_jsonl(bad_log_path, record)

        denom = max(n_eval, 1)
        per_type_metrics = {
            qt: {
                "n": len(type_f1[qt]),
                "EM": round(sum(type_em[qt]) / max(len(type_em[qt]), 1), 6),
                "F1": round(sum(type_f1[qt]) / max(len(type_f1[qt]), 1), 6),
            }
            for qt in sorted(type_f1.keys())
        }

        return {
            "split": split_name,
            "n_eval": n_eval,
            "topk": topk,
            "EM": total_em / denom,
            "F1": total_f1 / denom,
            "oracle_EM": oracle_em_sum / denom,
            "oracle_F1": oracle_f1_sum / denom,
            "per_type": per_type_metrics,
            "enrolled_analytics": {
                "num_enrolled": len(enrolled_ids),
                "topk_selection_rate": enrolled_selected_questions / denom if enrolled_ids else 0.0,
                "top1_selection_rate": enrolled_top1_questions / denom if enrolled_ids else 0.0,
                "mean_prob_mass": enrolled_prob_mass_sum / denom if enrolled_ids else 0.0,
            },
            "top_selected_agents": selected_counts.most_common(10),
        }

    @torch.no_grad()
    def compute_per_agent_metrics(
        self,
        graphs: Sequence[HeteroData],
        allow_new_llm: bool = False,
        disable_tqdm: bool = False,
    ) -> List[Dict[str, Any]]:
        """Compute individual EM/F1 percentages (2 decimals) for every active agent."""
        sums_em: Counter = Counter()
        sums_f1: Counter = Counter()
        n_eval = 0
        agent_order: List[str] = []

        for idx in tqdm(range(len(graphs)), desc="Per-agent metrics", disable=disable_tqdm):
            data = graphs[idx]
            q_text = getattr(data, "question_text", None)
            gold = getattr(data, "answer_text", None)
            if not isinstance(q_text, str) or not isinstance(gold, str):
                continue
            q_md5 = qid_md5(q_text)

            agent_names, _, _ = self.score_graph(data)
            if not agent_order:
                agent_order = list(agent_names)

            all_answers = self._fetch_answers(agent_names, q_text, q_md5, allow_new_llm=allow_new_llm)
            for ag in agent_names:
                ans = all_answers.get(ag, "")
                sums_em[ag] += exact_match(ans, gold)
                sums_f1[ag] += f1_score(ans, gold)
            n_eval += 1

        denom = max(n_eval, 1)
        return [
            {
                "agent_id": ag,
                "EM": round(sums_em[ag] / denom * 100.0 + 1e-12, 2),
                "F1": round(sums_f1[ag] / denom * 100.0 + 1e-12, 2),
            }
            for ag in (agent_order or list(sums_em.keys()))
        ]

    @torch.no_grad()
    def run_topk_sweep(
        self,
        graphs: Sequence[HeteroData],
        split_name: str = "test",
        max_k: Optional[int] = None,
        allow_new_llm: bool = False,
        disable_tqdm: bool = True,
    ) -> List[Dict[str, Any]]:
        """Sweep top-1..top-K dynamically based on the actual active agent count."""
        if not graphs:
            return []
        agent_names, _, _ = self.score_graph(graphs[0])
        num_agents = len(agent_names)
        limit_k = min(num_agents, int(max_k)) if (max_k is not None and max_k > 0) else num_agents

        results: List[Dict[str, Any]] = []
        for k in range(1, limit_k + 1):
            m = self.evaluate_split(
                graphs=graphs,
                topk=k,
                split_name=split_name,
                allow_new_llm=allow_new_llm,
                disable_tqdm=disable_tqdm,
            )
            results.append({
                "split": split_name,
                "topk": k,
                "EM": m["EM"],
                "F1": m["F1"],
                "agents": [ag for ag, _ in m["top_selected_agents"][:k]],
                "enrolled_topk_rate": m["enrolled_analytics"]["topk_selection_rate"],
            })
        return results
