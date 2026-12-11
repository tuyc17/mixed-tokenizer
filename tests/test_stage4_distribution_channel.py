"""Hermetic signing and real-loopback-HTTPS distribution channel tests."""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import shutil
import ssl
import tempfile
import threading
import unittest
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.rsa import generate_private_key
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from deploy_stage4_distribution import (
    ChannelError,
    FetchLimits,
    fetch_release_https,
)
from sign_stage4_distribution import (
    V1_AUTHENTICATION,
    V1_MANIFEST_FORMAT,
    sign_stage4_distribution,
)

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.distribution_auth import (
    MANIFEST_FORMAT,
    SHA256_ROLE,
    TRUST_STORE_FORMAT,
    load_state,
    public_key_id,
    sign_manifest,
    verify_release,
)

NOW = datetime(2026, 11, 24, 0, 0, 0, tzinfo=UTC)


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def _public_bytes(key: Ed25519PrivateKey) -> bytes:
    return key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )


def _write_signing_key(path: Path, key: Ed25519PrivateKey) -> None:
    path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    path.chmod(0o600)


def _write_trust(path: Path, *keys: Ed25519PrivateKey) -> None:
    document = {
        "format": TRUST_STORE_FORMAT,
        "keys": {
            public_key_id(key.public_key()): base64.b64encode(
                _public_bytes(key)
            ).decode("ascii")
            for key in keys
        },
    }
    path.write_bytes(canonical_json(document) + b"\n")


def _release_files(root: Path, content: bytes) -> tuple[dict, list[dict]]:
    root.mkdir(parents=True)
    (root / "tokenizer").mkdir()
    (root / "grammars").mkdir()
    (root / "CHANNEL-REQUIREMENTS.md").write_bytes(
        b"Verified HTTPS and a trusted signature are required.\n"
    )
    (root / "tokenizer/mixed_tokenizer.json").write_bytes(
        b'{"mixed":"deployment"}' + content
    )
    digest = hashlib.sha256(content).hexdigest()
    handle = f"lgram_{digest}"
    (root / "grammars" / f"{handle}.json").write_bytes(content)
    selected = {
        "lgram_number": {
            "backend": "guidance",
            "handle": handle,
            "prepared_sha256": digest,
            "prepared_bytes": len(content),
        }
    }
    paths = [
        "CHANNEL-REQUIREMENTS.md",
        f"grammars/{handle}.json",
        "tokenizer/mixed_tokenizer.json",
    ]
    files = [
        {
            "path": name,
            "bytes": (root / name).stat().st_size,
            "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest(),
        }
        for name in sorted(paths)
    ]
    return selected, files


def _v1_release(root: Path, content: bytes = b'{"release":1}') -> dict:
    selected, files = _release_files(root, content)
    document = {
        "format": V1_MANIFEST_FORMAT,
        "authentication": V1_AUTHENTICATION,
        "sha256_role": SHA256_ROLE,
        "selected": selected,
        "files": files,
    }
    (root / "manifest.json").write_bytes(canonical_json(document) + b"\n")
    return document


def _v2_release(
    root: Path,
    key: Ed25519PrivateKey,
    key_path: Path,
    *,
    version: int = 1,
    content: bytes = b'{"release":1}',
) -> dict:
    selected, files = _release_files(root, content)
    document = {
        "format": MANIFEST_FORMAT,
        "key_id": public_key_id(key.public_key()),
        "version": version,
        "issued_at": _iso(NOW - timedelta(days=1)),
        "expires_at": _iso(NOW + timedelta(days=30)),
        "sha256_role": SHA256_ROLE,
        "selected": selected,
        "files": files,
        "functional_source_sha256": hashlib.sha256(b"functional-pass").hexdigest(),
    }
    (root / "manifest.json").write_bytes(canonical_json(document) + b"\n")
    sign_manifest(root / "manifest.json", key_path)
    return json.loads((root / "manifest.json").read_bytes())


def _functional_document() -> dict:
    return {
        "task": "SCHEME3_STAGE4_REAL_HTTP",
        "status": "PASS",
        "validation_scope": "all",
        "matrix_scope": "non-destructive-functional",
        "complete_non_destructive_matrix": True,
        "destructive_enginecore_included": False,
        "resource_cleanup_gate_open": False,
    }


def _unsigned_evidence(base: Path) -> tuple[Path, Path, dict, dict]:
    base.mkdir(parents=True, exist_ok=True)
    functional = base / "functional.json"
    functional_document = _functional_document()
    functional_raw = canonical_json(functional_document) + b"\n"
    functional.write_bytes(functional_raw)
    unsigned = base / "unsigned"
    unsigned.mkdir()
    v1 = _v1_release(unsigned / "release")
    results = {
        "task": "SCHEME3_STAGE4_DISTRIBUTION",
        "status": "PASS",
        "functional_source": str(functional),
        "functional_source_sha256": hashlib.sha256(functional_raw).hexdigest(),
        "release": str(unsigned / "release"),
        "production_rollout_approval": False,
    }
    (unsigned / "results.json").write_bytes(canonical_json(results) + b"\n")
    return functional, unsigned / "results.json", v1, results


class Stage4SigningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="stage4-signing-test-")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.external = self.base / "external"
        self.external.mkdir()
        self.key = Ed25519PrivateKey.generate()
        self.key_path = self.external / "signing-key.pem"
        _write_signing_key(self.key_path, self.key)
        self.trust_path = self.external / "trusted-keys.json"
        _write_trust(self.trust_path, self.key)

    def _sign(self, functional: Path, unsigned: Path, output: Path) -> dict:
        return sign_stage4_distribution(
            functional_results=functional,
            unsigned_results=unsigned,
            output=output,
            private_key=self.key_path,
            trust_store=self.trust_path,
            version=7,
            issued_at=_iso(NOW - timedelta(hours=1)),
            expires_at=_iso(NOW + timedelta(days=7)),
            now=NOW,
        )

    def test_signing_transforms_v1_without_disclosing_external_inputs(self) -> None:
        functional, unsigned, v1, _ = _unsigned_evidence(self.base)
        output = self.base / "signed"
        report = self._sign(functional, unsigned, output)
        release = output / "release"
        document = json.loads((release / "manifest.json").read_bytes())
        self.assertEqual(document["format"], MANIFEST_FORMAT)
        self.assertEqual(document["version"], 7)
        self.assertEqual(document["selected"], v1["selected"])
        self.assertEqual(document["files"], v1["files"])
        self.assertEqual(document["authentication"]["algorithm"], "Ed25519")
        self.assertNotEqual(document["authentication"], V1_AUTHENTICATION)
        self.assertEqual(report["status"], "SIGNED")
        self.assertFalse(report["authenticated_channel_established_by_test"])
        self.assertFalse(report["production_activation"])
        self.assertFalse(report["production_rollout_approval"])
        verify_release(release, trust_store=self.trust_path, state=None, now=NOW)
        self.assertEqual(
            json.loads((unsigned.parent / "release/manifest.json").read_bytes())[
                "format"
            ],
            V1_MANIFEST_FORMAT,
        )

        private_pem = self.key_path.read_bytes()
        trust_raw = self.trust_path.read_bytes()
        for path in release.rglob("*"):
            if path.is_file():
                raw = path.read_bytes()
                self.assertNotIn(private_pem, raw)
                self.assertNotIn(trust_raw, raw)
                self.assertNotIn(b"PRIVATE KEY", raw)
        self.assertFalse((output / "release/results.json").exists())

    def test_signing_requires_clean_functional_gate_and_matching_evidence(self) -> None:
        functional, unsigned, _, _ = _unsigned_evidence(self.base)
        functional_document = _functional_document()
        functional_document["resource_cleanup_gate_open"] = True
        functional.write_bytes(canonical_json(functional_document) + b"\n")
        with self.assertRaisesRegex(ValueError, "clean resource cleanup"):
            self._sign(functional, unsigned, self.base / "open-gate-output")
        self.assertFalse((self.base / "open-gate-output").exists())

        functional_document["resource_cleanup_gate_open"] = False
        functional_document["different_evidence"] = True
        functional.write_bytes(canonical_json(functional_document) + b"\n")
        with self.assertRaisesRegex(ValueError, "different functional evidence"):
            self._sign(functional, unsigned, self.base / "wrong-hash-output")
        self.assertFalse((self.base / "wrong-hash-output").exists())

    def test_signing_rejects_v1_tamper_and_private_key_files(self) -> None:
        functional, unsigned, _, _ = _unsigned_evidence(self.base)
        release = unsigned.parent / "release"
        (release / "tokenizer/mixed_tokenizer.json").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "v1 distribution manifest mismatch"):
            self._sign(functional, unsigned, self.base / "tampered-output")
        self.assertFalse((self.base / "tampered-output").exists())

        functional, unsigned, _, _ = _unsigned_evidence(self.base / "second")
        second_release = unsigned.parent / "release"
        shutil.copyfile(self.key_path, second_release / self.key_path.name)
        with self.assertRaisesRegex(ValueError, "must not enter a release"):
            self._sign(functional, unsigned, self.base / "private-output")
        self.assertFalse((self.base / "private-output").exists())


def _ca_certificate(name: str, path: Path):
    key = generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    instant = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(instant - timedelta(days=1))
        .not_valid_after(instant + timedelta(days=7))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    return key, certificate


def _server_certificate(ca_key, ca_certificate, directory: Path) -> tuple[Path, Path]:
    key = generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    instant = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(ca_certificate.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(instant - timedelta(days=1))
        .not_valid_after(instant + timedelta(days=7))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.DNSName("localhost"),
                    x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                ]
            ),
            critical=False,
        )
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
        )
        .sign(ca_key, hashes.SHA256())
    )
    certificate_path = directory / "server-cert.pem"
    key_path = directory / "server-key.pem"
    certificate_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return certificate_path, key_path


class Stage4HttpsDeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.tls_temporary = tempfile.TemporaryDirectory(prefix="stage4-test-tls-")
        tls = Path(cls.tls_temporary.name)
        cls.ca_key, cls.ca_certificate = _ca_certificate(
            "Stage-4 test CA", tls / "ca.pem"
        )
        _ca_certificate("Stage-4 wrong test CA", tls / "wrong-ca.pem")
        cls.server_certificate, cls.server_key = _server_certificate(
            cls.ca_key, cls.ca_certificate, tls
        )
        cls.ca_path = tls / "ca.pem"
        cls.wrong_ca_path = tls / "wrong-ca.pem"
        cls.tls_key_path = cls.server_key

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tls_temporary.cleanup()
        super().tearDownClass()

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="stage4-https-test-")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.external = self.base / "external"
        self.external.mkdir()
        self.key = Ed25519PrivateKey.generate()
        self.key_path = self.external / "signing-key.pem"
        _write_signing_key(self.key_path, self.key)
        self.trust_path = self.external / "trusted-keys.json"
        _write_trust(self.trust_path, self.key)
        self.state_path = self.external / "release-state.json"
        self.routes: dict[str, bytes] = {}
        self.redirects: dict[str, str] = {}
        self.requests: list[str] = []
        tests = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                tests.requests.append(self.path)
                if self.path in tests.redirects:
                    self.send_response(302)
                    self.send_header("Location", tests.redirects[self.path])
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                raw = tests.routes.get(self.path)
                if raw is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(self.server_certificate, self.server_key)
        self.server.socket = context.wrap_socket(self.server.socket, server_side=True)
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_server)
        self.url = f"https://127.0.0.1:{self.server.server_port}/release/"

    def _serve(self) -> None:
        self.server.serve_forever(poll_interval=0.01)

    def _stop_server(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _serve_release(self, root: Path) -> None:
        self.routes = {
            f"/release/{path.relative_to(root).as_posix()}": path.read_bytes()
            for path in root.rglob("*")
            if path.is_file()
        }
        self.redirects = {}
        self.requests = []

    def _fetch(self, output: Path, **kwargs):
        return fetch_release_https(
            self.url,
            ca_file=kwargs.pop("ca_file", self.ca_path),
            trust_store=self.trust_path,
            state_path=self.state_path,
            output=output,
            now=NOW,
            **kwargs,
        )

    def test_successful_bounded_fetch_commit_and_external_privacy(self) -> None:
        source = self.base / "source-v1"
        signed = _v2_release(source, self.key, self.key_path)
        self._serve_release(source)
        output = self.base / "staged-v1"
        verified = self._fetch(
            output,
            limits=FetchLimits(
                manifest_bytes=65536,
                file_bytes=1_000_000,
                total_bytes=2_000_000,
                files=16,
            ),
        )
        self.assertEqual(verified.root, output)
        self.assertEqual(load_state(self.state_path).version, 1)
        self.assertEqual(
            load_state(self.state_path).manifest_sha256, verified.manifest_sha256
        )
        for entry in signed["files"]:
            self.assertEqual(
                (output / entry["path"]).read_bytes(),
                (source / entry["path"]).read_bytes(),
            )
        self.assertNotIn(
            self.trust_path.name, {path.name for path in output.rglob("*")}
        )
        self.assertNotIn(self.ca_path.name, {path.name for path in output.rglob("*")})
        self.assertNotIn(
            self.state_path.name, {path.name for path in output.rglob("*")}
        )
        for path in output.rglob("*"):
            if path.is_file():
                raw = path.read_bytes()
                self.assertNotIn(self.key_path.read_bytes(), raw)
                self.assertNotIn(self.tls_key_path.read_bytes(), raw)
                self.assertNotIn(b"PRIVATE KEY", raw)

    def test_wrong_ca_fails_without_output_or_state(self) -> None:
        source = self.base / "source"
        _v2_release(source, self.key, self.key_path)
        self._serve_release(source)
        output = self.base / "wrong-ca-output"
        with self.assertRaises(ChannelError):
            self._fetch(output, ca_file=self.wrong_ca_path)
        self.assertFalse(output.exists())
        self.assertEqual(load_state(self.state_path).version, 0)

    def test_artifact_and_manifest_tamper_are_rejected(self) -> None:
        source = self.base / "source"
        _v2_release(source, self.key, self.key_path)
        self._serve_release(source)
        artifact_url = next(
            path
            for path in self.routes
            if path.endswith(".json") and "/grammars/" in path
        )
        tampered = bytearray(self.routes[artifact_url])
        tampered[0] ^= 1
        self.routes[artifact_url] = bytes(tampered)
        with self.assertRaisesRegex(ValueError, "signed artifact mismatch"):
            self._fetch(self.base / "artifact-tamper")
        self.assertFalse((self.base / "artifact-tamper").exists())
        self.assertEqual(load_state(self.state_path).version, 0)

        self._serve_release(source)
        document = json.loads(self.routes["/release/manifest.json"])
        document["version"] = 2
        self.routes["/release/manifest.json"] = canonical_json(document) + b"\n"
        with self.assertRaisesRegex(ValueError, "signature verification failed"):
            self._fetch(self.base / "manifest-tamper")
        self.assertFalse((self.base / "manifest-tamper").exists())
        self.assertEqual(load_state(self.state_path).version, 0)

    def test_nested_extra_manifest_file_is_fetched_but_never_accepted(self) -> None:
        source = self.base / "source"
        _v2_release(source, self.key, self.key_path)
        self._serve_release(source)
        document = json.loads(self.routes["/release/manifest.json"])
        extra = b"unsigned nested extra"
        document["files"].append(
            {
                "path": "tokenizer/manifest.json",
                "bytes": len(extra),
                "sha256": hashlib.sha256(extra).hexdigest(),
            }
        )
        self.routes["/release/manifest.json"] = canonical_json(document) + b"\n"
        self.routes["/release/tokenizer/manifest.json"] = extra
        with self.assertRaisesRegex(ValueError, "signature verification failed"):
            self._fetch(self.base / "nested-extra-output")
        self.assertIn("/release/tokenizer/manifest.json", self.requests)
        self.assertFalse((self.base / "nested-extra-output").exists())
        self.assertEqual(load_state(self.state_path).version, 0)

    def test_redirect_and_plaintext_are_refused(self) -> None:
        self.redirects["/release/manifest.json"] = "http://127.0.0.1/manifest.json"
        with self.assertRaisesRegex(ChannelError, "redirects are refused"):
            self._fetch(self.base / "redirect-output")
        self.assertEqual(self.requests, ["/release/manifest.json"])
        self.assertFalse((self.base / "redirect-output").exists())
        with self.assertRaisesRegex(ChannelError, "normalized HTTPS"):
            fetch_release_https(
                "http://127.0.0.1/release/",
                ca_file=self.ca_path,
                trust_store=self.trust_path,
                state_path=self.state_path,
                output=self.base / "http-output",
                now=NOW,
            )
        self.assertEqual(load_state(self.state_path).version, 0)

    def test_rollback_and_same_version_replay_leave_state_unchanged(self) -> None:
        v1 = self.base / "source-v1"
        _v2_release(v1, self.key, self.key_path, version=1, content=b'{"release":1}')
        self._serve_release(v1)
        self._fetch(self.base / "staged-v1")

        v2 = self.base / "source-v2"
        _v2_release(v2, self.key, self.key_path, version=2, content=b'{"release":2}')
        self._serve_release(v2)
        committed = self._fetch(self.base / "staged-v2")
        state_before = self.state_path.read_bytes()

        self._serve_release(v1)
        with self.assertRaisesRegex(ValueError, "rollback"):
            self._fetch(self.base / "replayed-v1")
        self.assertEqual(self.state_path.read_bytes(), state_before)
        self.assertFalse((self.base / "replayed-v1").exists())

        substitute = self.base / "source-v2-substitute"
        _v2_release(
            substitute,
            self.key,
            self.key_path,
            version=2,
            content=b'{"release":"substitute"}',
        )
        self._serve_release(substitute)
        with self.assertRaisesRegex(ValueError, "same-version"):
            self._fetch(self.base / "replayed-substitute")
        self.assertEqual(self.state_path.read_bytes(), state_before)
        self.assertEqual(
            load_state(self.state_path).manifest_sha256, committed.manifest_sha256
        )
        self.assertFalse((self.base / "replayed-substitute").exists())

    def test_fetch_bounds_and_symlink_ca_input_are_enforced(self) -> None:
        source = self.base / "source"
        _v2_release(source, self.key, self.key_path)
        self._serve_release(source)
        with self.assertRaisesRegex(ChannelError, "byte bound"):
            self._fetch(
                self.base / "small-file-limit",
                limits=FetchLimits(file_bytes=8, total_bytes=2_000_000),
            )
        self.assertFalse((self.base / "small-file-limit").exists())
        with self.assertRaisesRegex(ChannelError, "total byte bound"):
            self._fetch(
                self.base / "small-total-limit",
                limits=FetchLimits(total_bytes=16),
            )
        self.assertFalse((self.base / "small-total-limit").exists())

        linked_ca = self.external / "linked-ca.pem"
        linked_ca.symlink_to(self.ca_path)
        with self.assertRaisesRegex(ValueError, "must not be a symlink"):
            self._fetch(self.base / "symlink-ca", ca_file=linked_ca)
        self.assertFalse((self.base / "symlink-ca").exists())
        self.assertEqual(load_state(self.state_path).version, 0)


if __name__ == "__main__":
    unittest.main()
