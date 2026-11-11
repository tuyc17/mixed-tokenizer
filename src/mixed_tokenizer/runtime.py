"""Runtime-only mixed byte tokenizer, with no original vocabulary or permutation.

This is intentionally not an HF AutoTokenizer replacement. Unicode processing,
chat templates and added-token recognition belong to a trusted frontend. The
runtime accepts only bytes segments whose boundaries that frontend has fixed.
"""

from __future__ import annotations

import hmac
from pathlib import Path
from types import MappingProxyType
from uuid import UUID

from .bpe import ByteBPE, MergeRule
from .codec import decode_bytes, digest_json, load_json, require_int, require_keys, require_sha256

FORMAT = "mixed-byte-bpe-v1"
PAYLOAD_KEYS = {
    "format", "profile_id", "source", "model_vocab_size", "ordinary_vocab",
    "merges", "added_tokens", "control_ids", "input_contract", "permutation_commitment",
}
ADDED_FLAGS = {"special", "normalized", "single_word", "lstrip", "rstrip"}
CONTROL_ROLES = {"tokenizer_eos", "model_eos", "generation_eos", "generation_bos", "generation_pad"}


def validate_profile_id(value: object) -> str:
    """Require a random, opaque UUID4 identifier, independent of table contents."""
    if not isinstance(value, str):
        raise ValueError("invalid profile identifier")
    try:
        parsed = UUID(value)
    except ValueError:
        raise ValueError("invalid profile identifier") from None
    if parsed.version != 4 or str(parsed) != value:
        raise ValueError("profile identifier must be a canonical UUID4")
    return value


def _require_list(value: object, label: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    return value


class MixedTokenizer:
    """Validated snapshot of a mixed vocabulary and its original-ID BPE rules.

    There is deliberately no ``encode(str)`` or ``decode(...)->str`` API. Such an
    API could accidentally run original Unicode rules over permuted bytes or
    replace invalid UTF-8. ``token_bytes`` is raw lookup only; it does not apply
    stop/control logic and never drops an added token based on its HF flag.
    """

    @classmethod
    def from_file(cls, path: Path, *, expected_digest: str | None = None) -> MixedTokenizer:
        return cls(load_json(path), expected_digest=expected_digest)

    def __init__(self, envelope: object, *, expected_digest: str | None = None) -> None:
        envelope = require_keys(envelope, {"payload", "sha256"}, "artifact envelope")
        payload = require_keys(envelope["payload"], PAYLOAD_KEYS, "artifact payload")
        supplied_digest = require_sha256(envelope["sha256"], "artifact checksum")
        digest = digest_json(payload)
        if not hmac.compare_digest(supplied_digest, digest):
            raise ValueError("artifact checksum mismatch")
        if expected_digest is not None:
            require_sha256(expected_digest, "expected digest")
            if not hmac.compare_digest(expected_digest, digest):
                raise ValueError("artifact does not match the expected digest")
        if payload["format"] != FORMAT or payload["input_contract"] != "canonical-presegmented-bytes-v1":
            raise ValueError("unsupported artifact format or input contract")
        self._profile_id = validate_profile_id(payload["profile_id"])
        commitment = require_sha256(payload["permutation_commitment"], "permutation commitment")
        self._permutation_commitment = commitment
        source = require_keys(payload["source"], {"model_id", "revision", "files_sha256"}, "source binding")
        if not all(isinstance(source[key], str) and source[key] for key in ("model_id", "revision")):
            raise ValueError("invalid source identity")
        if not isinstance(source["files_sha256"], dict) or not source["files_sha256"]:
            raise ValueError("missing source file bindings")
        for filename, checksum in source["files_sha256"].items():
            if not isinstance(filename, str) or not isinstance(checksum, str) or len(checksum) != 64:
                raise ValueError("invalid source checksum binding")
            if any(char not in "0123456789abcdef" for char in checksum):
                raise ValueError("invalid source checksum binding")
        width = require_int(payload["model_vocab_size"], "model vocabulary width", 1 << 24)
        if width == 0:
            raise ValueError("model vocabulary must be nonempty")

        raw_by_id: dict[int, bytes] = {}
        ordinary_by_bytes: dict[bytes, int] = {}
        for row in _require_list(payload["ordinary_vocab"], "ordinary vocabulary"):
            if not isinstance(row, list) or len(row) != 2:
                raise ValueError("invalid ordinary vocabulary row")
            token_id = require_int(row[0], "ordinary token ID", width)
            token_bytes = decode_bytes(row[1])
            if not token_bytes or token_id in raw_by_id or token_bytes in ordinary_by_bytes:
                raise ValueError("empty or duplicate ordinary vocabulary entry")
            raw_by_id[token_id] = token_bytes
            ordinary_by_bytes[token_bytes] = token_id
        # A complete byte alphabet is essential. A multi-byte vocabulary entry
        # must not be used to hide a missing initial single-byte token.
        if any(bytes([byte]) not in ordinary_by_bytes for byte in range(256)):
            raise ValueError("ordinary vocabulary must contain all 256 initial bytes")

        rules: list[MergeRule] = []
        for index, row in enumerate(_require_list(payload["merges"], "merges")):
            if not isinstance(row, list) or len(row) != 4:
                raise ValueError("invalid merge row")
            left, right, result, rank = (require_int(value, "merge field") for value in row)
            if rank != index or any(value not in raw_by_id for value in (left, right, result)):
                raise ValueError("merge rank or ordinary-ID reference mismatch")
            rules.append(MergeRule(raw_by_id[left], raw_by_id[right], rank, result))
        self._bpe = ByteBPE(ordinary_by_bytes, rules)
        self._ordinary_count = len(raw_by_id)

        added_ids: set[int] = set()
        special_ids: set[int] = set()
        for row in _require_list(payload["added_tokens"], "added tokens"):
            row = require_keys(row, {"id", "bytes", "flags"}, "added token")
            token_id = require_int(row["id"], "added token ID", width)
            token_bytes = decode_bytes(row["bytes"])
            flags = require_keys(row["flags"], ADDED_FLAGS, "added token flags")
            if any(type(value) is not bool for value in flags.values()):
                raise ValueError("added token flags must be booleans")
            if token_id in raw_by_id or not token_bytes:
                raise ValueError("duplicate added ID or empty added token")
            # Added entries use their literal UTF-8 bytes, permuted offline.
            # Their bytes may equal an ordinary token's bytes: IDs/kinds remain
            # distinct, so never deduplicate the combined table by byte string.
            raw_by_id[token_id] = token_bytes
            added_ids.add(token_id)
            if flags["special"]:
                special_ids.add(token_id)

        roles = require_keys(payload["control_ids"], CONTROL_ROLES, "control roles")
        controls = {}
        for role, ids in roles.items():
            ids = _require_list(ids, "control IDs")
            for token_id in ids:
                require_int(token_id, "control ID", width)
                if token_id not in raw_by_id:
                    raise ValueError("control ID has no real vocabulary entry")
            if len(set(ids)) != len(ids):
                raise ValueError("duplicate control ID")
            controls[role] = tuple(ids)
        self._raw_by_id = MappingProxyType(raw_by_id)
        self._added_ids = frozenset(added_ids)
        self._special_ids = frozenset(special_ids)
        self._controls = MappingProxyType(controls)
        self._width = width
        self._digest = digest

    @property
    def profile_id(self) -> str:
        return self._profile_id

    @property
    def artifact_digest(self) -> str:
        return self._digest

    @property
    def permutation_commitment(self) -> str:
        return self._permutation_commitment

    @property
    def model_vocab_size(self) -> int:
        return self._width

    @property
    def real_token_count(self) -> int:
        return len(self._raw_by_id)

    @property
    def control_ids(self) -> MappingProxyType:
        """Numeric configuration roles; this is not an XGrammar classification."""
        return self._controls

    @property
    def vocab_bytes(self) -> MappingProxyType:
        """Read-only original-ID to mixed-bytes view for deployment adapters."""
        return self._raw_by_id

    @property
    def added_ids(self) -> frozenset[int]:
        return self._added_ids

    @property
    def special_ids(self) -> frozenset[int]:
        """HF special identity, deliberately distinct from EOS/stop roles."""
        return self._special_ids

    def encode_segment(self, mixed_bytes: bytes) -> list[int]:
        """Run BPE inside one canonical segment; never scan for added markers."""
        return self._bpe.encode_segment(mixed_bytes)

    def encode_segments(self, segments: list[bytes] | tuple[bytes, ...]) -> list[int]:
        """Keep trusted segment boundaries; joining them can change the IDs."""
        if not isinstance(segments, (list, tuple)):
            raise TypeError("segments must be a list or tuple of bytes")
        result = []
        for segment in segments:
            result.extend(self.encode_segment(segment))
        return result

    def accept_added_id(self, token_id: int) -> int:
        """Validate an explicit added-token event identified by the frontend.

        This does not infer EOS, apply templates, or recognize a marker spelling
        in an ordinary segment. Such text must stay on the ordinary BPE path.
        """
        require_int(token_id, "added token ID", self._width)
        if token_id not in self._added_ids:
            raise ValueError("ID is not an explicit added token")
        return token_id

    def token_bytes(self, token_id: int) -> bytes:
        """Return exact mixed bytes; padding or invalid IDs are rejected."""
        require_int(token_id, "output token ID", self._width)
        try:
            return self._raw_by_id[token_id]
        except KeyError:
            raise ValueError("output token ID has no byte representation") from None
