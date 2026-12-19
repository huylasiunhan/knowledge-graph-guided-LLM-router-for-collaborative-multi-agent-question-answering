# -*- coding: utf-8 -*-
"""
Persistent Agent Registry (``agent_registry.pt``) for newly onboarded agents.

Stores each enrolled agent's calibrated node embedding (Method 1), probe F1 profile
(Method 2), per-question-type metrics, and execution metadata (role, prompt, model).
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import torch

from agentrouter_train.config import extract_backbone_id, extract_role_id


@dataclass
class EnrolledAgent:
    """Self-contained record of a newly onboarded agent."""

    agent_id: str
    role: str
    backbone_id: str = ""
    prompt: str = ""
    model: str = ""
    top_k: int = 30
    node_embedding: Optional[torch.Tensor] = None       # [Din] calibrated embedding for RouterGNN
    adapter_w: Optional[torch.Tensor] = None            # optional [H] query-conditioned residual adapter
    adapter_type_bias: Optional[torch.Tensor] = None    # optional [T] per-question-type residual bias
    adapter_bias: float = 0.0                           # optional scalar residual offset
    closed_form_weights: Optional[torch.Tensor] = None  # optional [H+1] weights for ClosedFormCalibrator
    probe_qids: List[str] = field(default_factory=list)
    probe_f1_scores: List[float] = field(default_factory=list)
    per_type_f1: Dict[str, float] = field(default_factory=dict)
    calibration_method: str = "frozen_inversion"
    calibration_meta: Dict[str, Any] = field(default_factory=dict)
    enrolled_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    def __post_init__(self):
        if not self.backbone_id:
            self.backbone_id = extract_backbone_id(self.agent_id)
        if not self.role:
            self.role = extract_role_id(self.agent_id)
        if self.node_embedding is not None:
            self.node_embedding = self.node_embedding.detach().float().cpu().reshape(-1)
        if self.adapter_w is not None:
            self.adapter_w = self.adapter_w.detach().float().cpu().reshape(-1)
        if self.adapter_type_bias is not None:
            self.adapter_type_bias = self.adapter_type_bias.detach().float().cpu().reshape(-1)
        if self.closed_form_weights is not None:
            self.closed_form_weights = self.closed_form_weights.detach().float().cpu().reshape(-1)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, obj: Dict[str, Any]) -> "EnrolledAgent":
        return cls(**obj)

    def to_agent_override(self) -> Dict[str, Any]:
        """Convert to Trainer/OpenAILLM override dictionary format."""
        return {
            "id": self.agent_id,
            "role": self.role,
            "prompt": self.prompt,
            "backbone_id": self.backbone_id,
            "model": self.model,
            "top_k": self.top_k,
        }


class AgentRegistry:
    """
    File-backed registry managing dynamically enrolled agents.
    Allows sequentially enrolling 1, 2, or N new agents without touching ``router.ckpt.pt``.
    """

    SCHEMA_VERSION = 1

    def __init__(self, entries: Optional[Dict[str, EnrolledAgent]] = None):
        self._entries: Dict[str, EnrolledAgent] = dict(entries or {})

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, agent_id: str) -> bool:
        return agent_id in self._entries

    def add(self, agent: EnrolledAgent) -> None:
        self._entries[agent.agent_id] = agent

    def remove(self, agent_id: str) -> bool:
        return self._entries.pop(agent_id, None) is not None

    def get(self, agent_id: str) -> Optional[EnrolledAgent]:
        return self._entries.get(agent_id)

    def list_ids(self) -> List[str]:
        return list(self._entries.keys())

    def values(self) -> List[EnrolledAgent]:
        return list(self._entries.values())

    def to_agents_override(self) -> Dict[str, Dict[str, Any]]:
        return {aid: entry.to_agent_override() for aid, entry in self._entries.items()}

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "entries": {aid: entry.to_dict() for aid, entry in self._entries.items()},
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str) -> "AgentRegistry":
        if not os.path.exists(path):
            raise FileNotFoundError(f"AgentRegistry file not found: {path}")
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location="cpu")

        raw_entries = payload.get("entries", payload) if isinstance(payload, dict) else {}
        entries = {
            str(aid): (val if isinstance(val, EnrolledAgent) else EnrolledAgent.from_dict(val))
            for aid, val in raw_entries.items()
        }
        return cls(entries)

    @classmethod
    def load_or_create(cls, path: Optional[str]) -> "AgentRegistry":
        if path and os.path.exists(path):
            return cls.load(path)
        return cls()
