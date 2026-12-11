"""Focused adversarial tests for the independent distribution authentication core."""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
import stat
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.distribution_auth import (
    MANIFEST_FORMAT,
    SHA256_ROLE,
    SIGNATURE_DOMAIN,
    TRUST_STORE_FORMAT,
    commit_release,
    load_state,
    public_key_id,
    sign_manifest,
    verify_release,
)

NOW = datetime(2026, 11, 24, 0, 0, 0, tzinfo=UTC)


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


class DistributionAuthTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="distribution-auth-")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.external = self.base / "external"
        self.external.mkdir()
        self.trust_path = self.external / "trusted-keys.json"
        self.state_path = self.external / "release-state.json"
        self.signing_key = self._generate_key("signing")
        self._write_trust(self.signing_key)

    def _generate_key(self, name: str) -> Ed25519PrivateKey:
        key = Ed25519PrivateKey.generate()
        path = self.external / f"{name}.pem"
        path.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
        path.chmod(0o600)
        return key

    def _key_path(self, name: str) -> Path:
        return self.external / f"{name}.pem"

    @staticmethod
    def _public_bytes(key: Ed25519PrivateKey) -> bytes:
        return key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )

    def _write_trust(self, *keys: Ed25519PrivateKey) -> None:
        document = {
            "format": TRUST_STORE_FORMAT,
            "keys": {
                public_key_id(key.public_key()): base64.b64encode(
                    self._public_bytes(key)
                ).decode("ascii")
                for key in keys
            },
        }
        self.trust_path.write_bytes(canonical_json(document) + b"\n")

    @staticmethod
    def _read_manifest(root: Path) -> dict:
        return json.loads((root / "manifest.json").read_bytes())

    @staticmethod
    def _write_manifest(root: Path, document: dict) -> None:
        (root / "manifest.json").write_bytes(canonical_json(document) + b"\n")

    def _unsigned_release(
        self,
        root: Path,
        key: Ed25519PrivateKey,
        *,
        version: int = 1,
        content: bytes = b'{"prepared":"trusted"}',
        issued: datetime = NOW - timedelta(days=1),
        expires: datetime = NOW + timedelta(days=30),
    ) -> dict:
        root.mkdir(parents=True)
        (root / "tokenizer").mkdir()
        (root / "grammars").mkdir()
        tokenizer = b'{"mixed":"deployment"}' + content
        (root / "tokenizer/mixed_tokenizer.json").write_bytes(tokenizer)
        (root / "CHANNEL-REQUIREMENTS.md").write_bytes(
            b"Verified HTTPS and a trusted signature are required.\n"
        )
        prepared_digest = hashlib.sha256(content).hexdigest()
        handle = f"lgram_{prepared_digest}"
        (root / "grammars" / f"{handle}.json").write_bytes(content)
        paths = [
            "CHANNEL-REQUIREMENTS.md",
            f"grammars/{handle}.json",
            "tokenizer/mixed_tokenizer.json",
        ]
        document = {
            "format": MANIFEST_FORMAT,
            "key_id": public_key_id(key.public_key()),
            "version": version,
            "issued_at": _iso(issued),
            "expires_at": _iso(expires),
            "sha256_role": SHA256_ROLE,
            "selected": {
                "lgram_number": {
                    "backend": "guidance",
                    "handle": handle,
                    "prepared_sha256": prepared_digest,
                    "prepared_bytes": len(content),
                }
            },
            "files": [
                {
                    "path": name,
                    "bytes": (root / name).stat().st_size,
                    "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest(),
                }
                for name in sorted(paths)
            ],
        }
        self._write_manifest(root, document)
        return document

    def _signed_release(
        self,
        root: Path,
        key: Ed25519PrivateKey | None = None,
        **kwargs,
    ) -> dict:
        key = self.signing_key if key is None else key
        self._unsigned_release(root, key, **kwargs)
        sign_manifest(root / "manifest.json", self._key_path_for(key))
        return self._read_manifest(root)

    def _key_path_for(self, key: Ed25519PrivateKey) -> Path:
        if key is self.signing_key:
            return self._key_path("signing")
        for candidate in self.external.glob("*.pem"):
            loaded = serialization.load_pem_private_key(
                candidate.read_bytes(), password=None
            )
            if self._public_bytes(loaded) == self._public_bytes(key):
                return candidate
        raise AssertionError("ephemeral private key path not found")

    @staticmethod
    def _unchecked_sign(document: dict, key: Ed25519PrivateKey) -> dict:
        payload = {
            name: value for name, value in document.items() if name != "authentication"
        }
        signed = dict(payload)
        signed["authentication"] = {
            "algorithm": "Ed25519",
            "signature": base64.b64encode(
                key.sign(SIGNATURE_DOMAIN + canonical_json(payload))
            ).decode("ascii"),
        }
        return signed

    def _verify(self, root: Path, *, now: datetime = NOW):
        return verify_release(
            root,
            trust_store=self.trust_path,
            state=self.state_path,
            now=now,
        )

    def _copy(self, source: Path, name: str) -> Path:
        destination = self.base / name
        shutil.copytree(source, destination)
        return destination

    def test_valid_sign_verify_commit_and_same_version_restart(self) -> None:
        root = self.base / "release-v1"
        unsigned = self._unsigned_release(root, self.signing_key)
        identifier = sign_manifest(root / "manifest.json", self._key_path("signing"))
        self.assertEqual(identifier, public_key_id(self.signing_key.public_key()))
        signed = self._read_manifest(root)
        self.assertEqual(signed["selected"], unsigned["selected"])
        self.assertEqual(signed["files"], unsigned["files"])

        verified = self._verify(root)
        committed = commit_release(verified, now=NOW)
        self.assertEqual(committed.version, 1)
        self.assertEqual(committed.manifest_sha256, verified.manifest_sha256)
        self.assertEqual(load_state(self.state_path), committed)
        self.assertEqual(stat.S_IMODE(self.state_path.stat().st_mode), 0o600)
        self.assertEqual(self._verify(root).manifest_sha256, committed.manifest_sha256)

    def test_unknown_key_wrong_key_and_signature_tamper_are_rejected(self) -> None:
        attacker = self._generate_key("attacker")
        unknown = self.base / "unknown-key"
        self._signed_release(unknown, attacker)
        with self.assertRaisesRegex(ValueError, "not trusted"):
            self._verify(unknown)

        wrong = self.base / "wrong-key"
        unsigned = self._unsigned_release(wrong, self.signing_key)
        self._write_manifest(wrong, self._unchecked_sign(unsigned, attacker))
        with self.assertRaisesRegex(ValueError, "signature verification failed"):
            self._verify(wrong)

        tampered = self._copy(wrong, "signature-tamper")
        # Use a valid trusted signature before corrupting exactly one signature byte.
        shutil.rmtree(tampered)
        shutil.copytree(self.base / "unknown-key", tampered)
        self._write_trust(self.signing_key, attacker)
        document = self._read_manifest(tampered)
        signature = bytearray(
            base64.b64decode(document["authentication"]["signature"], validate=True)
        )
        signature[0] ^= 1
        document["authentication"]["signature"] = base64.b64encode(signature).decode(
            "ascii"
        )
        self._write_manifest(tampered, document)
        with self.assertRaisesRegex(ValueError, "signature verification failed"):
            self._verify(tampered)

    def test_full_artifact_manifest_and_hash_replacement_without_key_fails(
        self,
    ) -> None:
        root = self.base / "full-replacement"
        self._signed_release(root)
        document = self._read_manifest(root)
        selected = document["selected"]["lgram_number"]
        old_path = f"grammars/{selected['handle']}.json"
        replacement = b'{"prepared":"attacker-controlled"}'
        replacement_digest = hashlib.sha256(replacement).hexdigest()
        replacement_handle = f"lgram_{replacement_digest}"
        (root / old_path).unlink()
        new_path = f"grammars/{replacement_handle}.json"
        (root / new_path).write_bytes(replacement)
        selected.update(
            handle=replacement_handle,
            prepared_sha256=replacement_digest,
            prepared_bytes=len(replacement),
        )
        for entry in document["files"]:
            if entry["path"] == old_path:
                entry.update(
                    path=new_path,
                    bytes=len(replacement),
                    sha256=replacement_digest,
                )
        document["files"].sort(key=lambda entry: entry["path"])
        # The original authentication block is retained: no private key is used.
        self._write_manifest(root, document)

        actual = {
            path.relative_to(root).as_posix(): (
                path.stat().st_size,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            for path in root.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        }
        expected = {
            entry["path"]: (entry["bytes"], entry["sha256"])
            for entry in document["files"]
        }
        self.assertEqual(actual, expected, "attacker must rehash consistently")
        with self.assertRaisesRegex(ValueError, "signature verification failed"):
            self._verify(root)

    def test_expiry_not_yet_valid_and_strict_timestamps(self) -> None:
        root = self.base / "expiry"
        issued = NOW - timedelta(days=1)
        expires = NOW + timedelta(days=1)
        self._signed_release(root, issued=issued, expires=expires)
        self._verify(root, now=expires - timedelta(seconds=1))
        with self.assertRaisesRegex(ValueError, "expired"):
            self._verify(root, now=expires)
        with self.assertRaisesRegex(ValueError, "expired"):
            self._verify(root, now=expires + timedelta(seconds=1))
        with self.assertRaisesRegex(ValueError, "not yet valid"):
            self._verify(root, now=issued - timedelta(seconds=1))
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            self._verify(root, now=datetime(2026, 11, 24))

        for name, field, value in (
            ("offset-time", "issued_at", NOW.isoformat()),
            ("non-string-time", "issued_at", 1),
            ("expiry-not-after-issue", "expires_at", _iso(issued)),
        ):
            with self.subTest(case=name):
                candidate = self.base / name
                document = self._unsigned_release(candidate, self.signing_key)
                document[field] = value
                self._write_manifest(candidate, document)
                with self.assertRaises(ValueError):
                    sign_manifest(
                        candidate / "manifest.json", self._key_path("signing")
                    )

    def test_rollback_replay_and_same_version_substitution(self) -> None:
        v1 = self.base / "v1"
        self._signed_release(v1, version=1, content=b'{"release":1}')
        commit_release(self._verify(v1), now=NOW)
        v1_digest = load_state(self.state_path).manifest_sha256

        v2 = self.base / "v2"
        self._signed_release(v2, version=2, content=b'{"release":2}')
        v2_verified = self._verify(v2)
        commit_release(v2_verified, now=NOW)
        v2_digest = load_state(self.state_path).manifest_sha256
        self.assertNotEqual(v1_digest, v2_digest)
        with self.assertRaisesRegex(ValueError, "rollback"):
            self._verify(v1)
        self.assertEqual(self._verify(v2).manifest_sha256, v2_digest)

        substitute = self.base / "v2-substitute"
        self._signed_release(
            substitute, version=2, content=b'{"release":"same-version-substitute"}'
        )
        with self.assertRaisesRegex(ValueError, "same-version"):
            self._verify(substitute)
        uncommitted = verify_release(
            substitute, trust_store=self.trust_path, state=None, now=NOW
        )
        with self.assertRaisesRegex(ValueError, "same-version"):
            commit_release(uncommitted, self.state_path, now=NOW)
        self.assertEqual(load_state(self.state_path).manifest_sha256, v2_digest)

    def test_valid_key_rotation_and_old_key_removal(self) -> None:
        old_release = self.base / "old-key-release"
        self._signed_release(old_release, version=1)
        commit_release(self._verify(old_release), now=NOW)

        new_key = self._generate_key("rotated")
        self._write_trust(self.signing_key, new_key)
        rotated = self.base / "rotated-release"
        self._signed_release(rotated, new_key, version=2)
        verified = self._verify(rotated)
        self.assertEqual(verified.key_id, public_key_id(new_key.public_key()))
        commit_release(verified, now=NOW)

        self._write_trust(new_key)
        self.assertEqual(
            self._verify(rotated).key_id, public_key_id(new_key.public_key())
        )
        with self.assertRaisesRegex(ValueError, "not trusted"):
            self._verify(old_release)

    def test_private_key_material_is_not_published(self) -> None:
        root = self.base / "private-key-check"
        self._signed_release(root)
        verified = self._verify(root)
        commit_release(verified, now=NOW)
        pem = self._key_path("signing").read_bytes()
        raw = self.signing_key.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        )
        for path in root.rglob("*"):
            if path.is_file():
                data = path.read_bytes()
                self.assertNotIn(pem, data)
                self.assertNotIn(raw, data)
                self.assertNotIn(b"PRIVATE KEY", data)
        self.assertFalse(self._key_path("signing").is_relative_to(root))
        self.assertFalse(self.trust_path.is_relative_to(root))
        self.assertFalse(self.state_path.is_relative_to(root))

        rejected = self.base / "private-key-inside-release"
        self._unsigned_release(rejected, self.signing_key)
        inside = rejected / "signing-key.pem"
        shutil.copyfile(self._key_path("signing"), inside)
        with self.assertRaisesRegex(ValueError, "outside the release"):
            sign_manifest(rejected / "manifest.json", inside)

    def test_extra_missing_and_symlinked_files_are_rejected(self) -> None:
        original = self.base / "coverage-original"
        self._signed_release(original)
        for name in ("tokenizer/manifest.json", "results.json"):
            with self.subTest(extra=name):
                root = self._copy(original, f"extra-{name.replace('/', '-')}")
                (root / name).write_bytes(b"unsigned-extra")
                with self.assertRaisesRegex(ValueError, "coverage mismatch"):
                    self._verify(root)

        missing = self._copy(original, "missing-file")
        handle = self._read_manifest(missing)["selected"]["lgram_number"]["handle"]
        (missing / "grammars" / f"{handle}.json").unlink()
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            self._verify(missing)

        linked = self._copy(original, "symlink-file")
        target = self.external / "symlink-target.json"
        target.write_bytes(b"external")
        handle = self._read_manifest(linked)["selected"]["lgram_number"]["handle"]
        prepared = linked / "grammars" / f"{handle}.json"
        prepared.unlink()
        prepared.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "symlink"):
            self._verify(linked)

    def test_unsafe_duplicate_and_noncanonical_manifest_entries(self) -> None:
        original = self.base / "manifest-validation-original"
        self._signed_release(original)
        for index, path in enumerate(
            (
                "../escape",
                "/absolute",
                "tokenizer\\mixed_tokenizer.json",
                "manifest.json",
            )
        ):
            with self.subTest(path=path):
                root = self._copy(original, f"unsafe-path-{index}")
                document = self._read_manifest(root)
                del document["authentication"]
                document["files"][0]["path"] = path
                self._write_manifest(
                    root, self._unchecked_sign(document, self.signing_key)
                )
                with self.assertRaisesRegex(ValueError, "path"):
                    self._verify(root)

        duplicate = self._copy(original, "duplicate-path")
        document = self._read_manifest(duplicate)
        del document["authentication"]
        document["files"].append(dict(document["files"][0]))
        self._write_manifest(
            duplicate, self._unchecked_sign(document, self.signing_key)
        )
        with self.assertRaisesRegex(ValueError, "duplicate signed file path"):
            self._verify(duplicate)

        duplicate_json = self._copy(original, "duplicate-json-key")
        manifest_path = duplicate_json / "manifest.json"
        raw = manifest_path.read_bytes()
        manifest_path.write_bytes(
            raw.replace(b'"version":1', b'"version":1,"version":1', 1)
        )
        with self.assertRaisesRegex(ValueError, "duplicate JSON object key"):
            self._verify(duplicate_json)

    def test_commit_reverification_failure_leaves_state_absent(self) -> None:
        root = self.base / "commit-race"
        self._signed_release(root)
        verified = self._verify(root)
        (root / "tokenizer/mixed_tokenizer.json").write_bytes(b"changed-after-verify")
        with self.assertRaisesRegex(ValueError, "signed artifact mismatch"):
            commit_release(verified, now=NOW)
        self.assertFalse(self.state_path.exists())
        self.assertEqual(load_state(self.state_path).version, 0)

    def test_external_trust_and_state_are_enforced(self) -> None:
        root = self.base / "external-locations"
        self._signed_release(root)
        internal_trust = root / "trusted-keys.json"
        shutil.copyfile(self.trust_path, internal_trust)
        with self.assertRaisesRegex(ValueError, "outside the release"):
            verify_release(
                root, trust_store=internal_trust, state=self.state_path, now=NOW
            )
        with self.assertRaisesRegex(ValueError, "outside the release"):
            verify_release(
                root,
                trust_store=self.trust_path,
                state=root / "state.json",
                now=NOW,
            )


if __name__ == "__main__":
    unittest.main()
