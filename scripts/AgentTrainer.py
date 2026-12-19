# -*- coding: utf-8 -*-
"""
Backward-compatible shim: ``Trainer`` now lives in ``agentrouter_train.trainer``.
Kept so any script or notebook importing ``from AgentTrainer import Trainer`` continues to work.
"""

from agentrouter_train.trainer import Trainer

__all__ = ["Trainer"]
