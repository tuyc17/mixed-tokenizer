"""Trusted offline artifact construction, isolated from runtime BPE imports."""

from __future__ import annotations

from dataclasses import dataclass
import hmac
from pathlib import Path
from uuid import uuid4

from .codec import canonical_json, decode_bytes, digest_json, encode_bytes, load_json, require_keys, require_sha256
from .permutation import BytePermutation
from .reference import MODEL_ID, REVISION, SOURCE_SHA256, load_reference
from .runtime import ADDED_FLAGS, FORMAT, MixedTokenizer, validate_profile_id


@dataclass(frozen=True)
class BuildResult:
    runtime_path: Path
    trusted_mapping_path: Path
    profile_id: str
    artifact_digest: str
    ordinary_count: int
    added_count: int
    merge_count: int
    model_vocab_size: int


def construct_payload(source_dir: Path, permutation: BytePermutation, profile_id: str) -> dict:
    """Transform byte strings, preserving every original ID and merge rank.

    Source vocabulary insertion order is not XGrammar's sorted layout. This
    artifact stores ID rows only; native TokenizerInfo σ/trie import belongs to
    subtask 3 and must not be reconstructed by sorting these mixed byte strings.
    """
    validate_profile_id(profile_id)
    reference = load_reference(source_dir)
    ordinary = [[token_id, encode_bytes(permutation.apply(raw))] for token_id, raw in sorted(reference.vocab.items())]
    added = []
    for entry in reference.tokenizer["added_tokens"]:
        added.append({
            "id": entry["id"],
            "bytes": encode_bytes(permutation.apply(entry["content"].encode("utf-8"))),
            "flags": {flag: entry[flag] for flag in sorted(ADDED_FLAGS)},
        })
    return {
        "format": FORMAT,
        "profile_id": profile_id,
        "permutation_commitment": permutation.commitment(profile_id),
        "source": {"model_id": MODEL_ID, "revision": REVISION, "files_sha256": dict(SOURCE_SHA256)},
        "model_vocab_size": reference.vocab_size,
        "ordinary_vocab": ordinary,
        # ID-based edges implicitly reference the already transformed operands
        # and output bytes. No plaintext merge spellings are copied to runtime.
        "merges": [list(row) for row in reference.merges],
        "added_tokens": added,
        "control_ids": reference.control_ids,
        "input_contract": "canonical-presegmented-bytes-v1",
    }


def build_bundle(source_dir: Path, output_dir: Path, *, permutation: BytePermutation | None = None) -> BuildResult:
    """Export a runtime-only artifact and a separate trusted permutation file.

    Refuse to overwrite any existing output directory, including a symlink.
    Profile identifiers are independently random. The private directory/file
    receive 0700/0600 permissions. Never send the entire export root to a worker;
    only ``runtime/mixed_tokenizer.json`` belongs on the runtime side.
    """
    permutation = permutation if permutation is not None else BytePermutation.random()
    profile_id = str(uuid4())
    payload = construct_payload(source_dir, permutation, profile_id)
    digest = digest_json(payload)
    envelope = {"payload": payload, "sha256": digest}
    # Validate the real runtime path before publishing any artifact. This checks
    # all merge references, ranks and concatenations, not a handful of samples.
    MixedTokenizer(envelope, expected_digest=digest)

    output_dir = Path(output_dir)
    output_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
    runtime_dir = output_dir / "runtime"
    trusted_dir = output_dir / "trusted"
    runtime_dir.mkdir(mode=0o700)
    trusted_dir.mkdir(mode=0o700)
    runtime_path = runtime_dir / "mixed_tokenizer.json"
    mapping_path = trusted_dir / "byte_permutation.json"
    mapping = {
        "format": "trusted-byte-permutation-v1",
        "profile_id": profile_id,
        "artifact_sha256": digest,
        "table_base64": encode_bytes(permutation.table),
    }
    # Files are created exclusively; a completed CLI prints only after both
    # writes succeed. A partial failed export is never returned as ready.
    for path, value in ((runtime_path, envelope), (mapping_path, mapping)):
        with path.open("xb") as stream:
            path.chmod(0o600)
            stream.write(canonical_json(value))
    return BuildResult(runtime_path, mapping_path, profile_id, digest,
                       len(payload["ordinary_vocab"]), len(payload["added_tokens"]),
                       len(payload["merges"]), payload["model_vocab_size"])


def load_trusted_mapping(path: Path, *, profile_id: str, artifact_digest: str,
                         permutation_commitment: str) -> BytePermutation:
    """Load the private table only on a trusted input/output endpoint."""
    value = require_keys(load_json(path), {"format", "profile_id", "artifact_sha256", "table_base64"}, "trusted mapping")
    if value["format"] != "trusted-byte-permutation-v1":
        raise ValueError("unsupported trusted mapping format")
    if value["profile_id"] != profile_id or value["artifact_sha256"] != artifact_digest:
        raise ValueError("trusted mapping/profile binding mismatch")
    permutation = BytePermutation(decode_bytes(value["table_base64"]))
    require_sha256(permutation_commitment, "permutation commitment")
    if not hmac.compare_digest(permutation.commitment(profile_id), permutation_commitment):
        raise ValueError("trusted table does not match the runtime commitment")
    return permutation
