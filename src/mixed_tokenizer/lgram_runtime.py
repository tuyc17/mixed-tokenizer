"""Deployed Scheme-3 LLGuidance prepared-artifact runtime.

Only the mixed deployment artifact and exact stage-2 prepared bytes are read.
No source schema, native tokenizer, permutation, XGrammar profile, or native
LLTokenizer is available here. Mutable matchers are always request-local.
"""

# Prepared payload type errors are invalid protocol values, reported as 400s.
# ruff: noqa: TRY004

from __future__ import annotations

import hashlib
import hmac
import os
import stat
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .codec import (
    MAX_JSON_BYTES,
    parse_json,
    require_int,
    require_keys,
    require_sha256,
)
from .deployment import load_deployment
from .runtime import MixedTokenizer

LGRAM_PREFIX = "lgram_"
LGRAM_FORMAT = "llguidance-mixed-prepared-grammar-v1"
_PREPARED_KEYS = {"format", "compiler_abi", "binding", "grammar", "guidance", "payload_sha256"}
_BINDING_KEYS = {"profile_id", "artifact_sha256", "permutation_commitment"}
_REGISTRY_ATTRIBUTE = "_mixed_lgram_registry"
_DEBUG_ENV = "MIXED_GRAMMAR_DEBUG_VALIDATION"
_SNAPSHOT_LIMIT = 8
_REGISTRY_CREATION_LOCK = threading.Lock()


def _reset_registry_creation_lock() -> None:
    global _REGISTRY_CREATION_LOCK
    _REGISTRY_CREATION_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_registry_creation_lock)


def _mixed_tokenizer(tokenizer: Any) -> MixedTokenizer:
    mixed = getattr(tokenizer, "mixed", None)
    if not isinstance(mixed, MixedTokenizer):
        raise ValueError("serialized LLGuidance grammars require a mixed tokenizer")
    return mixed


def _debug_enabled() -> bool:
    value = os.environ.get(_DEBUG_ENV, "0")
    if value not in {"0", "1"}:
        raise ValueError(f"{_DEBUG_ENV} must be 0 or 1")
    return value == "1"


def _handle_checksum(handle: object) -> str:
    if not isinstance(handle, str) or not handle.startswith(LGRAM_PREFIX):
        raise ValueError("invalid serialized grammar handle")
    return require_sha256(handle[len(LGRAM_PREFIX) :], "serialized grammar handle")


def _grammar_root() -> Path:
    directory = os.environ.get("MIXED_GRAMMAR_DIRECTORY")
    if not directory:
        raise ValueError("MIXED_GRAMMAR_DIRECTORY is not configured")
    root = Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("mixed grammar directory must be a directory")
    return root


def _handle_path(root: Path, handle: object) -> tuple[Path, str]:
    checksum = _handle_checksum(handle)
    path = root / f"{handle}.json"
    if path.is_symlink() or path.resolve(strict=True).parent != root:
        raise ValueError("serialized grammar must be a regular file in its directory")
    if not path.is_file():
        raise ValueError("serialized grammar must be a regular file")
    return path, checksum


def _read_prepared(path: Path, checksum: str, mixed: MixedTokenizer) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("serialized grammar must be a regular file")
        raw = stream.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError("JSON artifact exceeds the size limit")
    if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), checksum):
        raise ValueError("prepared grammar content digest mismatch")
    document = require_keys(parse_json(raw), _PREPARED_KEYS, "prepared grammar")
    if document["format"] != LGRAM_FORMAT:
        raise ValueError("unsupported prepared grammar format")
    if not isinstance(document["compiler_abi"], str) or not document["compiler_abi"]:
        raise ValueError("invalid prepared grammar compiler ABI")
    require_sha256(document["payload_sha256"], "prepared grammar payload digest")
    if not isinstance(document["grammar"], dict):
        raise ValueError("invalid prepared grammar wire")
    binding = require_keys(document["binding"], _BINDING_KEYS, "prepared binding")
    if binding["profile_id"] != mixed.profile_id:
        raise ValueError("prepared grammar profile identity mismatch")
    artifact_sha256 = require_sha256(
        binding["artifact_sha256"], "prepared artifact binding"
    )
    if not hmac.compare_digest(artifact_sha256, mixed.artifact_digest):
        raise ValueError("prepared grammar artifact binding mismatch")
    commitment = require_sha256(
        binding["permutation_commitment"], "prepared permutation commitment"
    )
    if not hmac.compare_digest(commitment, mixed.permutation_commitment):
        raise ValueError("prepared grammar permutation commitment mismatch")
    return raw


@dataclass(frozen=True)
class _PreparedSnapshot:
    raw: bytes


class _LGramRegistry:
    """Process/directory-bound immutable prepared-byte snapshots."""

    def __init__(self, tokenizer: Any) -> None:
        self._pid = os.getpid()
        self._mixed = _mixed_tokenizer(tokenizer)
        self._root = _grammar_root()
        root_stat = self._root.stat()
        self._root_identity = (root_stat.st_dev, root_stat.st_ino)
        self._debug_environment = os.environ.get(_DEBUG_ENV, "0")
        self._debug = _debug_enabled()
        self._snapshots: OrderedDict[str, _PreparedSnapshot] = OrderedDict()
        self._lock = threading.RLock()

    def assert_binding(self, tokenizer: Any) -> None:
        if os.getpid() != self._pid:
            raise RuntimeError("lgram registry crossed a process boundary")
        mixed = _mixed_tokenizer(tokenizer)
        if mixed is not self._mixed:
            raise ValueError("lgram registry is bound to a different tokenizer")
        if os.environ.get(_DEBUG_ENV, "0") != self._debug_environment:
            raise ValueError("lgram debug validation setting changed after startup")
        root = _grammar_root()
        root_stat = root.stat()
        if (
            root != self._root
            or (root_stat.st_dev, root_stat.st_ino) != self._root_identity
        ):
            raise ValueError("mixed grammar directory changed after startup")
        self._debug = _debug_enabled()

    def snapshot(self, tokenizer: Any, handle: str) -> _PreparedSnapshot:
        self.assert_binding(tokenizer)
        checksum = _handle_checksum(handle)
        if not self._debug:
            with self._lock:
                snapshot = self._snapshots.get(checksum)
                if snapshot is not None:
                    self._snapshots.move_to_end(checksum)
                    return snapshot
        path, _ = _handle_path(self._root, handle)
        candidate = _PreparedSnapshot(_read_prepared(path, checksum, self._mixed))
        with self._lock:
            self.assert_binding(tokenizer)
            if not self._debug:
                existing = self._snapshots.get(checksum)
                if existing is not None:
                    self._snapshots.move_to_end(checksum)
                    return existing
            self._snapshots[checksum] = candidate
            self._snapshots.move_to_end(checksum)
            while len(self._snapshots) > _SNAPSHOT_LIMIT:
                self._snapshots.popitem(last=False)
            return candidate


def _registry(tokenizer: Any) -> _LGramRegistry:
    registry = getattr(tokenizer, _REGISTRY_ATTRIBUTE, None)
    if registry is None:
        with _REGISTRY_CREATION_LOCK:
            registry = getattr(tokenizer, _REGISTRY_ATTRIBUTE, None)
            if registry is None:
                registry = _LGramRegistry(tokenizer)
                setattr(tokenizer, _REGISTRY_ATTRIBUTE, registry)
    if not isinstance(registry, _LGramRegistry):
        raise ValueError("invalid tokenizer lgram registry")
    registry.assert_binding(tokenizer)
    return registry


def validate_lgram_handle(tokenizer: Any, handle: str) -> None:
    """Validate an immutable prepared snapshot without constructing a matcher."""
    _registry(tokenizer).snapshot(tokenizer, handle)


class MixedLLGuidanceCompiler:
    """Own one deployed environment; create a fresh matcher for every request."""

    def __init__(self, tokenizer: Any, vocab_size: int) -> None:
        self._pid = os.getpid()
        self._tokenizer = tokenizer
        self._mixed = _mixed_tokenizer(tokenizer)
        self._registry = _registry(tokenizer)
        require_int(vocab_size, "engine vocabulary width", 1 << 24)
        if vocab_size != self._mixed.model_vocab_size:
            raise ValueError("engine vocabulary width differs from mixed artifact")
        self.vocab_size = vocab_size
        directory = getattr(tokenizer, "deployment_directory", None)
        if not isinstance(directory, Path):
            raise ValueError("mixed deployment directory is unavailable")
        manifest, blobs = load_deployment(directory)
        if (
            manifest["profile_id"] != self._mixed.profile_id
            or manifest["artifact_sha256"] != self._mixed.artifact_digest
        ):
            raise ValueError(
                "mixed deployment identity changed after tokenizer loading"
            )
        bound = MixedTokenizer(
            parse_json(blobs["mixed_tokenizer.json"]),
            expected_digest=self._mixed.artifact_digest,
        )
        if bound.profile_id != self._mixed.profile_id:
            raise ValueError("mixed deployment profile mismatch")
        from llguidance import LLScheme3Env

        # Stock HF uses tokenizer.eos_token_id only. The reviewed native
        # TikToken adapter instead passes its complete generation-EOS union to
        # LLTokenizer; use the equivalent deployed terminal policy for that
        # artifact capability. Request stops remain exactly the same union.
        self._terminal_policy = (
            "canonical" if self._mixed.native_tiktoken else "stock-hf"
        )
        self._env = LLScheme3Env(
            blobs["mixed_tokenizer.json"], terminal_policy=self._terminal_policy
        )
        tokenizer_eos = frozenset(self._mixed.control_ids["tokenizer_eos"])
        if not tokenizer_eos:
            raise ValueError("Guidance terminal policy requires a tokenizer EOS token")
        self._request_stop_token_ids = tokenizer_eos | frozenset(
            self._mixed.control_ids["generation_eos"]
        )
        self._eos_token_ids = (
            self._request_stop_token_ids
            if self._terminal_policy == "canonical"
            else tokenizer_eos
        )

    @property
    def terminal_policy(self) -> str:
        return self._terminal_policy

    @property
    def eos_token_ids(self) -> frozenset[int]:
        return self._eos_token_ids

    @property
    def request_stop_token_ids(self) -> frozenset[int]:
        return self._request_stop_token_ids

    def create_matcher(self, handle: str):
        if os.getpid() != self._pid:
            raise RuntimeError("lgram compiler crossed a process boundary")
        snapshot = self._registry.snapshot(self._tokenizer, handle)
        matcher = self._env.create_matcher(snapshot.raw)
        if matcher.is_error():
            raise ValueError("prepared LLGuidance matcher entered an error state")
        return matcher
