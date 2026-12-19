# -*- coding: utf-8 -*-
"""Backward-compatible shim: OpenAILLM now lives in agentrouter_train.inference.api_client."""

from agentrouter_train.inference.api_client import OpenAILLM

__all__ = ["OpenAILLM"]
