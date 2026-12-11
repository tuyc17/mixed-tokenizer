"""Operator-controlled resource policy for the existing mixed HTTP middleware.

Values are read at service startup. Requests cannot raise these limits.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields
from typing import ClassVar, Mapping

from .transport import MAX_INPUT_BYTES


@dataclass(frozen=True)
class MixedServicePolicy:
    """Positive integer resource limits; defaults preserve the local fixture."""

    max_completion_tokens: int = 512
    max_completion_prompts: int = 8
    max_completion_n: int = 8
    max_completion_sequences: int = 16
    max_completion_work_tokens: int = 4096
    max_request_body_bytes: int = 2 * MAX_INPUT_BYTES
    max_stop_strings: int = 4
    max_stop_bytes: int = 4096
    max_abort_request_ids: int = 16
    grammar_worker_max_processes: int = 16

    ENVIRONMENT: ClassVar[dict[str, str]] = {
        "max_completion_tokens": "MIXED_MAX_COMPLETION_TOKENS",
        "max_completion_prompts": "MIXED_MAX_COMPLETION_PROMPTS",
        "max_completion_n": "MIXED_MAX_COMPLETION_N",
        "max_completion_sequences": "MIXED_MAX_COMPLETION_SEQUENCES",
        "max_completion_work_tokens": "MIXED_MAX_COMPLETION_WORK_TOKENS",
        "max_request_body_bytes": "MIXED_MAX_REQUEST_BODY_BYTES",
        "max_stop_strings": "VLLM_MAX_STOP_STRINGS",
        "max_stop_bytes": "MIXED_MAX_STOP_BYTES",
        "max_abort_request_ids": "MIXED_MAX_ABORT_REQUEST_IDS",
        "grammar_worker_max_processes": "MIXED_GRAMMAR_WORKER_MAX_PROCESSES",
    }

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{item.name} must be a positive integer")

    @classmethod
    def from_env(cls, environment: Mapping[str, str] | None = None) -> "MixedServicePolicy":
        source = os.environ if environment is None else environment
        values = {}
        for name, variable in cls.ENVIRONMENT.items():
            if variable not in source:
                continue
            raw = source[variable]
            if not raw or not raw.isascii() or not raw.isdecimal():
                raise ValueError(f"{variable} must be a positive decimal integer")
            values[name] = int(raw, 10)
        return cls(**values)

    def as_dict(self) -> dict[str, int]:
        return asdict(self)