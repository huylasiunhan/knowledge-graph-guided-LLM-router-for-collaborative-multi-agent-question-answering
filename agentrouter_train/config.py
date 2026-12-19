# -*- coding: utf-8 -*-
"""
Canonical configuration loaders and agent-ID helpers for AgentRouter.

Provides a single source of truth for:
  - Backbone definitions (configs/backbones.yaml)
  - Strategy/role templates (configs/strategies.yaml)
  - Agent list loading from JSON/YAML (including prompts/roles.json and enroll specs)
  - Dynamic backbone/role vocabulary discovery (no hardcoded 4x6 restriction)
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_BACKBONES_YAML = os.path.join(REPO_ROOT, "configs", "backbones.yaml")
DEFAULT_STRATEGIES_YAML = os.path.join(REPO_ROOT, "configs", "strategies.yaml")
DEFAULT_ROLES_JSON = os.path.join(REPO_ROOT, "prompts", "roles.json")


def normalize_name(s: str) -> str:
    """Lowercase and collapse whitespace/hyphens into underscores."""
    s = (s or "").strip().lower()
    return re.sub(r"[\s\-]+", "_", s)


def parse_agent_id(agent_id: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Parse ``BACKBONE::<bb>::AGENT::<role>`` (case-insensitive) into
    ``(normalized_backbone, normalized_role)``. Returns ``(None, None)`` if non-standard.
    """
    m = re.match(r"^backbone::(.+?)::agent::(.+)$", (agent_id or "").strip(), flags=re.IGNORECASE)
    if not m:
        return None, None
    return normalize_name(m.group(1)), normalize_name(m.group(2))


def extract_backbone_id(agent_id: str) -> str:
    """Return canonical ``BACKBONE::<name>`` prefix if present, else ``<UNK_BB>``."""
    m = re.match(r"^(BACKBONE::.+?)::AGENT::", str(agent_id or ""), flags=re.IGNORECASE)
    if m:
        return m.group(1)
    return "<UNK_BB>"


def extract_role_id(agent_id: str) -> str:
    """Return normalized role suffix from agent ID, or fallback normalized ID."""
    _, role = parse_agent_id(agent_id)
    if role is not None:
        return role
    return normalize_name(agent_id)


def discover_vocab_from_agents(
    agent_ids: Iterable[str],
    fallback_bb: Optional[List[str]] = None,
    fallback_role: Optional[List[str]] = None,
) -> Tuple[List[str], List[str]]:
    """
    Dynamically discover sorted unique normalized backbone and role vocabularies
    from an arbitrary list of agent IDs (works for any number of backbones/roles).
    """
    bbs, roles = set(), set()
    for aid in agent_ids:
        bb, role = parse_agent_id(str(aid))
        if bb:
            bbs.add(bb)
        if role:
            roles.add(role)
    bb_vocab = sorted(bbs) if bbs else list(fallback_bb or [])
    role_vocab = sorted(roles) if roles else list(fallback_role or [])
    return bb_vocab, role_vocab


def load_backbones_config(path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Load backbone metadata dictionary from ``configs/backbones.yaml``."""
    cfg_path = path or DEFAULT_BACKBONES_YAML
    if not os.path.isfile(cfg_path):
        return {}
    with open(cfg_path, "r", encoding="utf-8") as f:
        obj = yaml.safe_load(f) or {}
    if isinstance(obj, dict) and isinstance(obj.get("backbones"), dict):
        return dict(obj["backbones"])
    return dict(obj) if isinstance(obj, dict) else {}


def load_strategies_config(path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Load role/strategy templates from ``configs/strategies.yaml``."""
    cfg_path = path or DEFAULT_STRATEGIES_YAML
    if not os.path.isfile(cfg_path):
        return {}
    with open(cfg_path, "r", encoding="utf-8") as f:
        obj = yaml.safe_load(f) or {}
    if isinstance(obj, dict) and isinstance(obj.get("strategies"), dict):
        return dict(obj["strategies"])
    return dict(obj) if isinstance(obj, dict) else {}


def get_hf_model_map(backbones_cfg_path: Optional[str] = None) -> Dict[str, str]:
    """Return ``{backbone_id: hf_model}`` map from ``configs/backbones.yaml``."""
    bbs = load_backbones_config(backbones_cfg_path)
    out: Dict[str, str] = {}
    for bb_id, meta in bbs.items():
        if isinstance(meta, dict) and meta.get("hf_model"):
            out[bb_id] = str(meta["hf_model"])
    return out


def get_together_model_map(backbones_cfg_path: Optional[str] = None) -> Dict[str, str]:
    """Return ``{backbone_id: together_model}`` map from ``configs/backbones.yaml``."""
    bbs = load_backbones_config(backbones_cfg_path)
    out: Dict[str, str] = {}
    for bb_id, meta in bbs.items():
        if isinstance(meta, dict) and meta.get("together_model"):
            out[bb_id] = str(meta["together_model"])
    return out


def _read_yaml_or_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        if path.lower().endswith((".yaml", ".yml")):
            return yaml.safe_load(f)
        return json.load(f)


def resolve_agent_specs(
    raw_specs: Any,
    strategies_path: Optional[str] = None,
    backbones_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Normalize a list/dict of agent specifications into canonical agent dicts.

    Supports:
      - Standard list of agent dicts (``prompts/roles.json`` format)
      - YAML/JSON dict with ``{"agents": [...]}``
      - Optional shorthand entry with ``"roles": ["raw", "cot", ...]`` to auto-expand
        a new backbone across multiple strategies from ``configs/strategies.yaml``.
    """
    strategies = load_strategies_config(strategies_path)
    backbones = load_backbones_config(backbones_path)

    if isinstance(raw_specs, dict):
        items = raw_specs.get("agents", [])
    elif isinstance(raw_specs, list):
        items = raw_specs
    else:
        raise ValueError("Agent spec must be a list of dicts or a dict containing 'agents'.")

    resolved: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue

        # Shorthand expansion: one backbone spec with `roles: [...]`
        if "roles" in item and isinstance(item["roles"], list) and "id" not in item:
            bb_id = str(item.get("backbone_id", "")).strip()
            if not bb_id:
                raise ValueError("Shorthand agent spec with 'roles' must specify 'backbone_id'.")
            if not bb_id.upper().startswith("BACKBONE::"):
                bb_id = f"BACKBONE::{bb_id}"
            for r in item["roles"]:
                r_norm = normalize_name(str(r))
                sub = dict(item)
                sub.pop("roles", None)
                sub["id"] = f"{bb_id}::AGENT::{r_norm}"
                sub["backbone_id"] = bb_id
                sub["role"] = r_norm
                resolved.extend(resolve_agent_specs([sub], strategies_path, backbones_path))
            continue

        aid = str(item.get("id", "")).strip()
        if not aid:
            raise ValueError(f"Agent entry missing required 'id': {item}")

        bb_parsed, role_parsed = parse_agent_id(aid)
        bb_id = str(item.get("backbone_id") or (f"BACKBONE::{bb_parsed}" if bb_parsed else "")).strip()
        role = str(item.get("role") or role_parsed or aid).strip()
        role_norm = normalize_name(role)

        strat_tpl = strategies.get(role_norm, {})
        bb_meta = backbones.get(bb_id, {})

        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            prompt = str(strat_tpl.get("prompt", ""))

        top_k = int(item.get("top_k", strat_tpl.get("top_k", 30)))
        model = str(item.get("model") or bb_meta.get("hf_model") or bb_meta.get("together_model") or "").strip()

        entry: Dict[str, Any] = {
            "id": aid,
            "backbone_id": bb_id,
            "role": role,
            "top_k": top_k,
            "prompt": prompt,
            "model": model,
            "backend": str(item.get("backend", "cache")).strip().lower(),
            "is_reasoning": bool(item.get("is_reasoning", bb_meta.get("is_reasoning", "gpt-oss" in model.lower() or "deepseek-r1" in model.lower()))),
            "merge_system_into_user": bool(item.get("merge_system_into_user", bb_meta.get("merge_system_into_user", "mixtral" in model.lower()))),
            "max_tokens": int(item.get("max_tokens", bb_meta.get("max_tokens", 512))),
        }
        # Preserve any additional user-supplied keys
        for k, v in item.items():
            if k not in entry:
                entry[k] = v
        resolved.append(entry)

    return resolved


def load_agents_override(
    cfg_path: str,
    strategies_path: Optional[str] = None,
    backbones_path: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Load an agent configuration JSON/YAML as ``{agent_id: spec_dict}``."""
    raw = _read_yaml_or_json(cfg_path)
    specs = resolve_agent_specs(raw, strategies_path=strategies_path, backbones_path=backbones_path)
    return {s["id"]: s for s in specs}
