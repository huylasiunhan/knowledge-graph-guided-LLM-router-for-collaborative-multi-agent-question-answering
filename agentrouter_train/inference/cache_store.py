# -*- coding: utf-8 -*-
"""
Thread-safe JSONL answer cache store compatible with ``agent_answers_cache.jsonl``.
"""

from __future__ import annotations

import json
import os
import threading
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from agentrouter_train.config import extract_backbone_id
from agentrouter_train.inference.prompts import is_blank_or_unknown, qid_md5
from agentrouter_train.text_utils import exact_match, f1_score


class AnswerCacheStore:
    """
    Persistent key-value store for ``(qid_md5, agent_id) -> answer`` backed by JSONL.
    Preserves exact line format ``{"qid_md5": ..., "agent_id": ..., "answer": ...}``
    for 100% compatibility with existing caches.
    """

    def __init__(self, cache_path: Optional[str] = None, auto_load: bool = True):
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._data: Dict[str, Dict[str, Any]] = {}
        if auto_load and cache_path and os.path.exists(cache_path):
            self.load()

    @staticmethod
    def make_key(q_md5: str, agent_id: str) -> str:
        return f"{q_md5}::{agent_id}"

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: str) -> bool:
        return key in self._data

    @property
    def raw_map(self) -> Dict[str, Dict[str, Any]]:
        return self._data

    def load(self) -> int:
        """Load records from disk into memory (last entry wins on duplicate keys)."""
        if not self.cache_path or not os.path.exists(self.cache_path):
            return 0
        count = 0
        with self._lock:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                        key = self.make_key(rec["qid_md5"], rec["agent_id"])
                        self._data[key] = rec
                        count += 1
                    except Exception:
                        continue
        return count

    def has(self, q_md5: str, agent_id: str) -> bool:
        return self.make_key(q_md5, agent_id) in self._data

    def get(self, q_md5: str, agent_id: str, default: Optional[str] = None) -> Optional[str]:
        rec = self._data.get(self.make_key(q_md5, agent_id))
        if rec is None:
            return default
        return rec.get("answer", default)

    def put(self, q_md5: str, agent_id: str, answer: str, flush: bool = True) -> None:
        rec = {"qid_md5": q_md5, "agent_id": agent_id, "answer": answer}
        key = self.make_key(q_md5, agent_id)
        with self._lock:
            self._data[key] = rec
            if flush and self.cache_path:
                os.makedirs(os.path.dirname(os.path.abspath(self.cache_path)), exist_ok=True)
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def put_many(self, items: Iterable[Tuple[str, str, str]], flush: bool = True) -> int:
        records = [{"qid_md5": md, "agent_id": aid, "answer": ans} for md, aid, ans in items]
        if not records:
            return 0
        with self._lock:
            for rec in records:
                self._data[self.make_key(rec["qid_md5"], rec["agent_id"])] = rec
            if flush and self.cache_path:
                os.makedirs(os.path.dirname(os.path.abspath(self.cache_path)), exist_ok=True)
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    for rec in records:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return len(records)

    def purge_backbones(self, backbones: Sequence[str]) -> int:
        """Delete all entries belonging to any backbone in ``backbones`` (in memory + on disk)."""
        if not backbones:
            return 0
        prefixes = tuple(f"{bb}::AGENT::" for bb in backbones)
        return self._purge_predicate(lambda rec: str(rec.get("agent_id", "")).startswith(prefixes))

    def purge_agents(self, agent_ids: Sequence[str]) -> int:
        """Delete all entries belonging to exact ``agent_ids`` (in memory + on disk)."""
        target_set = set(agent_ids)
        if not target_set:
            return 0
        return self._purge_predicate(lambda rec: str(rec.get("agent_id", "")) in target_set)

    def _purge_predicate(self, should_remove) -> int:
        removed = 0
        with self._lock:
            # Update in-memory map
            to_del = [k for k, rec in self._data.items() if should_remove(rec)]
            for k in to_del:
                del self._data[k]

            # Rewrite file atomically if it exists
            if self.cache_path and os.path.exists(self.cache_path):
                kept_lines: List[str] = []
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        try:
                            rec = json.loads(line)
                            if should_remove(rec):
                                removed += 1
                                continue
                        except Exception:
                            pass
                        kept_lines.append(line)
                tmp_path = self.cache_path + ".tmp"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    f.writelines(kept_lines)
                os.replace(tmp_path, self.cache_path)
            else:
                removed = len(to_del)
        return removed

    def stats_by_backbone(self) -> Dict[str, Dict[str, Any]]:
        """Return entry count and blank/placeholder rate per backbone."""
        counts: Counter = Counter()
        bad: Counter = Counter()
        for rec in self._data.values():
            bb = extract_backbone_id(rec.get("agent_id", ""))
            counts[bb] += 1
            if is_blank_or_unknown(rec.get("answer", "")):
                bad[bb] += 1
        out: Dict[str, Dict[str, Any]] = {}
        for bb in sorted(counts):
            c = counts[bb]
            b = bad[bb]
            out[bb] = {"count": c, "no_answer": b, "no_answer_rate": b / max(c, 1)}
        return out

    def compute_f1_for_graphs(
        self,
        graphs: Sequence[Any],
        agent_ids: Sequence[str],
        default_answer: str = "",
    ) -> Tuple[List[str], List[List[float]], List[List[int]]]:
        """
        Compute ``(qids, f1_matrix[N][A], em_matrix[N][A])`` from cached answers.
        """
        qids: List[str] = []
        f1_mat: List[List[float]] = []
        em_mat: List[List[int]] = []
        for g in graphs:
            q_text = getattr(g, "question_text", "") or ""
            gold = getattr(g, "answer_text", "") or ""
            md = qid_md5(q_text)
            qids.append(md)
            row_f1: List[float] = []
            row_em: List[int] = []
            for aid in agent_ids:
                ans = self.get(md, aid, default=default_answer) or ""
                row_f1.append(float(f1_score(ans, gold)))
                row_em.append(int(exact_match(ans, gold)))
            f1_mat.append(row_f1)
            em_mat.append(row_em)
        return qids, f1_mat, em_mat
