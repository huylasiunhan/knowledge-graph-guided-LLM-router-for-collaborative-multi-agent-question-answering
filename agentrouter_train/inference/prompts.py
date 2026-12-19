# -*- coding: utf-8 -*-
"""
Shared QA prompt construction and answer post-processing utilities.

Used identically by API clients, offline vLLM cache generation, and few-shot
new-agent onboarding so that F1/EM comparisons between base and new agents are
strictly apples-to-apples.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Dict, List, Optional


INVALID_ANSWER_PLACEHOLDERS = {
    "no answer",
    "none",
    "null",
    "n/a",
    "unknown",
    "unanswerable",
    "<invalid_placeholder>",
}


def qid_md5(question_text: str) -> str:
    """Canonical 12-hex-char MD5 question identifier used across graphs and cache."""
    return hashlib.md5(str(question_text or "").encode("utf-8")).hexdigest()[:12]


def canon_text(s: str) -> str:
    """Collapse internal whitespace and trim."""
    return re.sub(r"\s+", " ", str(s or "").strip())


def limit_words(s: str, max_words: int) -> str:
    """Truncate string to at most ``max_words`` whitespace-separated tokens."""
    toks = s.split()
    if max_words > 0 and len(toks) > max_words:
        toks = toks[:max_words]
    return " ".join(toks)


def is_blank_or_unknown(s: Optional[str]) -> bool:
    """Return True if an answer is empty or a disallowed placeholder."""
    if s is None:
        return True
    t = str(s).strip().strip('"').strip("'").strip()
    if not t:
        return True
    return t.lower() in INVALID_ANSWER_PLACEHOLDERS


def unwrap_answer_text(txt: str, allow_raw_fallback: bool = True) -> str:
    """
    Extract ``{"answer": "..."}`` from raw LLM output.
    Handles reasoning tags (``<think>...</think>`` and ``assistantfinal`` channels).
    """
    s = (txt or "").strip()
    if not s:
        return s

    s_clean = re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()
    if "assistantfinal" in s_clean:
        s_clean = s_clean.split("assistantfinal")[-1].strip()
    target = s_clean or s

    # Prefer the last flat JSON object block containing "answer"
    matches = re.findall(r"\{[^{}]*\}", target, flags=re.S)
    for frag in reversed(matches):
        try:
            obj = json.loads(frag)
            if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
                return obj["answer"].strip()
        except Exception:
            continue

    m = re.search(r"\{.*\}", target, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
                return obj["answer"].strip()
        except Exception:
            pass

    try:
        maybe = json.loads(target)
        if isinstance(maybe, dict) and isinstance(maybe.get("answer"), str):
            return maybe["answer"].strip()
    except Exception:
        pass

    return target if allow_raw_fallback else ""


def clean_answer(
    raw_txt: str,
    max_answer_words: int = 20,
    finish_reason: Optional[str] = None,
    is_reasoning: bool = False,
) -> str:
    """
    Clean and length-cap an LLM answer string.
    Guards against reasoning-model truncation mid-thought before ``assistantfinal``.
    """
    truncated_mid_reasoning = (
        bool(is_reasoning)
        and (finish_reason == "length")
        and ("assistantfinal" not in (raw_txt or ""))
        and ("</think>" not in (raw_txt or ""))
    )
    ans = unwrap_answer_text(raw_txt, allow_raw_fallback=(not truncated_mid_reasoning))
    ans = canon_text(ans).strip().strip('"').strip("'").strip()
    ans = limit_words(ans, max_answer_words)
    return ans if ans else "No answer"


def build_qa_messages(
    agent_role: str,
    agent_prompt: str,
    question: str,
    context: str,
    max_answer_words: int = 20,
    merge_system_into_user: bool = False,
) -> List[Dict[str, str]]:
    """
    Construct the canonical system/user chat messages used by every QA agent.
    Set ``merge_system_into_user=True`` for chat templates without a ``system`` role (e.g., Mixtral-v0.1).
    """
    system_prompt = (
        "You are a QA agent."
        f"Your role is: {agent_role}."
        f"Your way of thinking and acting is as follows: {agent_prompt}."
        " Given a question and context, output ONLY one JSON object:\n"
        '{"answer": "<short factual answer>"}\n'
        "- The answer must be a short factual string (yes/no or a name/date/number from context).\n"
        "- NEVER explain. NEVER return empty. No sentences or verbs."
        f"- Keep the answer <= {max_answer_words} words.\n"
        "Here are the rules you must **STRICTLY** follow:"
        "1. Always return the answer as the SHORTEST exact entity only. The answer is always within 10 words, and usually within 5 words."
        "2. If the question is yes/no, respond strictly with yes or no only."
        "3. For year ranges, never use hyphens; instead, use \"from XXXX to YYYY\" or \"XXXX until YYYY\"."
        "4. Do not output sentences, explanations, or phrases with verbs; the answer must be a single entity expression only."
        "5. One way or another, you must return your best guess, and the final answer must be one JSON object {\"answer\": \"<short factual answer>\"}."
        "6. You MUST NOT output any of: unknown, N/A, none, null, or placeholders. If uncertain, choose the single best-supported entity from the context."
    )

    user_prompt = (
        "Please act as Role A and answer the question based on the context."
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "Return ONLY one JSON object with the key 'answer'."
        "You must output an answer no less than one word, never return empty, unknown, N/A, none, null or <invalid_placeholder>."
        "Do NOT output unknown/N/A/none/null or any placeholder; if uncertain, pick the best-supported entity from the context."
    )

    if merge_system_into_user:
        return [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
