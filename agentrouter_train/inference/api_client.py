# -*- coding: utf-8 -*-
"""
API LLM client wrapper (Together / OpenAI-compatible chat completions).

Uses shared prompt & answer-cleaning utilities from ``agentrouter_train.inference.prompts``
and backbone mappings from ``configs/backbones.yaml``.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterable, List

from agentrouter_train.config import get_together_model_map
from agentrouter_train.inference.prompts import (
    build_qa_messages,
    canon_text,
    is_blank_or_unknown,
    limit_words,
    unwrap_answer_text,
)


class OpenAILLM:
    """
    Together Chat wrapper (class name preserved for backward compatibility).
    Supports synchronous and asyncio-batched QA calls per agent.
    """

    BACKBONE_MODEL_MAP: Dict[str, str] = {
        "BACKBONE::mixtral_8x7b":     "mistralai/Mixtral-8x7B-Instruct-v0.1",
        "BACKBONE::llama3_8b_lite":   "meta-llama/Meta-Llama-3-8B-Instruct-Lite",
        "BACKBONE::qwen2p5_7b_turbo": "Qwen/Qwen2.5-7B-Instruct-Turbo",
        "BACKBONE::gpt_oss_20b":      "openai/gpt-oss-20b",
    }

    def __init__(
        self,
        model: str = "meta-llama/Llama-3.1-8B-Instruct",
        temperature: float = 0.9,
        max_tokens: int = 128,
        log_dir: str = "llm_logs",
        stream: bool = False,
        max_workers: int = 8,
    ):
        self.default_model = model
        self.temperature = float(temperature)
        self.max_tokens = max_tokens
        self.stream = bool(stream)

        # Merge YAML backbone map on top of defaults
        self.backbone_model_map = dict(self.BACKBONE_MODEL_MAP)
        self.backbone_model_map.update(get_together_model_map())

        try:
            from together import Together
            api_key = os.environ.get("TOGETHER_API_KEY")
            self._client = Together(api_key=api_key) if api_key else None
        except Exception:
            self._client = None

        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir

        self.agent_cfg: Dict[str, Dict[str, Any]] = {}
        self.agent_models: Dict[str, str] = {}
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)))

    def available(self) -> bool:
        return self._client is not None

    def set_agents(self, agents_cfg: Dict[str, Dict[str, Any]]):
        self.agent_cfg = agents_cfg or {}
        self.agent_models.clear()
        for aid, cfg in self.agent_cfg.items():
            explicit_model = str(cfg.get("model", "")).strip()
            if explicit_model:
                self.agent_models[aid] = explicit_model
                continue
            bb = str(cfg.get("backbone_id", "")).strip()
            if bb and bb in self.backbone_model_map:
                self.agent_models[aid] = self.backbone_model_map[bb]
            else:
                self.agent_models[aid] = self.default_model

    @staticmethod
    def _canon_text(s: str) -> str:
        return canon_text(s)

    @staticmethod
    def _limit_words(s: str, max_words: int) -> str:
        return limit_words(s, max_words)

    @staticmethod
    def _unwrap_answer_text(txt: str) -> str:
        return unwrap_answer_text(txt)

    @staticmethod
    def _is_blank_or_unknown(s) -> bool:
        return is_blank_or_unknown(s)

    def _log(self, payload: Dict[str, Any]):
        path = os.path.join(self.log_dir, "together_request_logs.jsonl")
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass

    @staticmethod
    def _json_schema_plain() -> Dict[str, Any]:
        return {
            "name": "AnswerSchema",
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        }

    def _force_plain_json(self, data: Dict[str, Any], max_answer_words: int) -> Dict[str, Any]:
        if isinstance(data, dict) and isinstance(data.get("answer", None), str):
            ans = data.get("answer", "")
        else:
            ans = canon_text(json.dumps(data, ensure_ascii=False))
        ans = canon_text(ans).strip().strip('"').strip("'").strip()
        ans = limit_words(ans, max_answer_words)
        if not ans:
            ans = "No answer"
        return {"answer": ans, "_raw_answer": data.get("answer", "") if isinstance(data, dict) else ""}

    def ask_json(self, model: str, system: str, user: str, max_answer_words: int = 20) -> Dict[str, Any]:
        if not self.available():
            raise RuntimeError("Together client not available (no key or import failure).")

        model_lc = (model or "").lower()
        is_oss = ("gpt-oss" in model_lc) or ("oss" in model_lc and "openai/" in model_lc)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        if is_oss:
            resp = self._client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=3000,
                top_p=1.0,
                stream=False,
            )
            raw_txt = (resp.choices[0].message.content or "").strip()
            unwrapped = unwrap_answer_text(raw_txt)
            out = {"answer": unwrapped}
            self._log({"phase": "raw_no_rf", "model": model, "raw": raw_txt, "unwrapped": unwrapped})
            return out

        for phase, extra_kwargs in [
            ("json_schema", {"max_tokens": 3000, "response_format": {"type": "json_schema", "json_schema": self._json_schema_plain()}}),
            ("json_object", {"max_tokens": self.max_tokens, "response_format": {"type": "json_object"}}),
        ]:
            try:
                resp = self._client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=self.temperature,
                    top_p=1.0,
                    stream=False,
                    **extra_kwargs,
                )
                txt = (resp.choices[0].message.content or "").strip()
                data = json.loads(txt) if txt else {}
                out = self._force_plain_json(data, max_answer_words)
                self._log({"phase": phase, "model": model, "raw": txt, "out": out})
                return out
            except Exception as err:
                self._log({"phase": phase, "model": model, "error": str(err)})

        try:
            resp = self._client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Output ONLY one JSON object with key 'answer'."},
                    {"role": "user", "content": user},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                top_p=1.0,
                stream=False,
            )
            txt = (resp.choices[0].message.content or "").strip()
            m = re.search(r"\{.*\}", txt, re.S)
            data = json.loads(m.group(0)) if m else {"answer": txt}
            out = self._force_plain_json(data, max_answer_words)
            self._log({"phase": "regex_fallback", "model": model, "raw": txt, "out": out})
            return out
        except Exception as err:
            out = self._force_plain_json({"answer": ""}, max_answer_words)
            self._log({"phase": "regex_fallback", "model": model, "error": str(err), "out": out})
            return out

    def answer(
        self,
        agent_id: str,
        agent_role: str,
        agent_prompt: str,
        question: str,
        context: str,
        entity_block: str = "",
        relation_block: str = "",
        max_answer_words: int = 12,
    ) -> str:
        if not self.available():
            raise RuntimeError("Together client not available (no key or import failure).")

        model = self.agent_models.get(agent_id, self.default_model)
        msgs = build_qa_messages(
            agent_role=agent_role,
            agent_prompt=agent_prompt,
            question=question,
            context=context,
            max_answer_words=max_answer_words,
            merge_system_into_user=False,
        )
        data = self.ask_json(model, msgs[0]["content"], msgs[1]["content"], max_answer_words=max_answer_words)
        ans = canon_text(data.get("answer", "")) if isinstance(data, dict) else ""
        if not is_blank_or_unknown(ans):
            self._log({"phase": "final_answer", "model": model, "agent_id": agent_id, "answer": ans})
            return ans
        return "No answer"

    async def ask_json_async(self, model: str, system: str, user: str, max_answer_words: int = 20) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.ask_json(model, system, user, max_answer_words),
        )

    async def answer_async(
        self,
        agent_id: str,
        agent_role: str,
        agent_prompt: str,
        question: str,
        context: str,
        entity_block: str = "",
        relation_block: str = "",
        max_answer_words: int = 12,
    ) -> str:
        if not self.available():
            raise RuntimeError("Together client not available (no key or import failure).")

        model = self.agent_models.get(agent_id, self.default_model)
        msgs = build_qa_messages(
            agent_role=agent_role,
            agent_prompt=agent_prompt,
            question=question,
            context=context,
            max_answer_words=max_answer_words,
            merge_system_into_user=False,
        )
        data = await self.ask_json_async(model, msgs[0]["content"], msgs[1]["content"], max_answer_words=max_answer_words)
        ans = canon_text(data.get("answer", "")) if isinstance(data, dict) else ""
        if not is_blank_or_unknown(ans):
            self._log({"phase": "final_answer_async", "model": model, "agent_id": agent_id, "answer": ans})
            return ans
        return "No answer"

    async def answer_batch_async(self, jobs: Iterable[Dict[str, Any]], concurrency: int = 8) -> List[str]:
        sem = asyncio.Semaphore(max(1, int(concurrency)))

        async def _one(job: Dict[str, Any]) -> str:
            async with sem:
                return await self.answer_async(**job)

        tasks = [asyncio.create_task(_one(j)) for j in jobs]
        return await asyncio.gather(*tasks, return_exceptions=False)
