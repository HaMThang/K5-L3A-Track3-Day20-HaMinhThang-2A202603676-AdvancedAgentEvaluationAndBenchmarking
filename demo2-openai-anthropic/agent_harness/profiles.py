"""Behaviour profiles of the *simulated* LLM components used in Lab 20.

Lab 20 runs fully offline: the "LLMs" are stochastic policies whose error rates were
calibrated to mimic a small open model (team) vs. a frontier model (reference).
Students must NOT tune these numbers — treat them like a black-box API.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROMPT_DIR = Path(__file__).parent / "prompts"


@dataclass(frozen=True)
class HarnessProfile:
    name: str
    system_prompt_file: str
    tool_output_max_chars: int | None  # None = no truncation
    parallel_reads: bool               # can batch read-only tool calls in one message
    refetch_per_intent: bool           # forgets earlier tool results between intents
    prompt_caching: bool               # system prompt served from provider cache after turn 1
    policy_penalty_refund: float       # extra violation probability when R3 is missing from the prompt

    @property
    def system_prompt_path(self) -> Path:
        return PROMPT_DIR / self.system_prompt_file

    @property
    def system_prompt(self) -> str:
        return self.system_prompt_path.read_text(encoding="utf-8")


@dataclass(frozen=True)
class ModelProfile:
    name: str
    p_arg_error: float
    p_recover: float
    p_policy: float
    p_state_loss: float
    p_rate_limit: float        # per model call
    base_latency: float        # seconds per call
    sec_per_out_tok: float


@dataclass(frozen=True)
class SimProfile:
    name: str
    drift_rate: float
    base_latency: float
    sec_per_out_tok: float


HARNESSES = {
    "team": HarnessProfile("team", "system_prompt_team.md", tool_output_max_chars=545, parallel_reads=False,
                           refetch_per_intent=True, prompt_caching=False, policy_penalty_refund=0.35),
    "ref": HarnessProfile("ref", "system_prompt_ref.md", tool_output_max_chars=None, parallel_reads=True,
                          refetch_per_intent=False, prompt_caching=True, policy_penalty_refund=0.0),
}

MODELS = {
    "team": ModelProfile("team", p_arg_error=0.15, p_recover=0.35, p_policy=0.25, p_state_loss=0.45,
                         p_rate_limit=0.008, base_latency=0.7, sec_per_out_tok=0.012),
    "ref": ModelProfile("ref", p_arg_error=0.03, p_recover=0.90, p_policy=0.04, p_state_loss=0.06,
                        p_rate_limit=0.004, base_latency=1.4, sec_per_out_tok=0.020),
}

SIMULATORS = {
    "local": SimProfile("local", drift_rate=0.10, base_latency=0.5, sec_per_out_tok=0.010),
    "ref": SimProfile("ref", drift_rate=0.03, base_latency=0.9, sec_per_out_tok=0.015),
    "scripted": SimProfile("scripted", drift_rate=0.0, base_latency=0.0, sec_per_out_tok=0.0),
}

ENV_FLAKE = {"p_tool_timeout": 0.004}
