"""Run evidence-only real-release signing and loopback authenticated staging."""

from __future__ import annotations

import argparse
import base64
import hashlib
import ipaddress
import json
import ssl
import tempfile
import threading
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.rsa import generate_private_key
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from deploy_stage4_distribution import ChannelError, fetch_release_https
from sign_stage4_distribution import sign_stage4_distribution

from mixed_tokenizer.codec import canonical_json, parse_json
from mixed_tokenizer.distribution_auth import (
    TRUST_STORE_FORMAT,
    VerifiedRelease,
    load_state,
    public_key_id,
    verify_release,
)

ROOT = Path(__file__).resolve().parents[1]
REMEDIATION = ROOT / "artifacts/t03/stage4-remediation"
DEFAULT_FUNCTIONAL = REMEDIATION / "service-final-v9/results.json"
DEFAULT_UNSIGNED = REMEDIATION / "distribution-v5/results.json"
DEFAULT_OUTPUT = REMEDIATION / "authenticated-channel-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(document: dict) -> bytes:
    return (json.dumps(document, indent=2) + "\n").encode()


def _time(value: datetime) -> str:
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def _read_object(path: Path) -> tuple[dict, bytes]:
    raw = Path(path).read_bytes()
    document = parse_json(raw)
    if not isinstance(document, dict):
        raise ValueError(  # noqa: TRY004 - invalid evidence JSON is a value error
            f"evidence input must be a JSON object: {path}"
        )
    return document, raw


def _private_blobs(key) -> list[bytes]:
    return [
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
        key.private_bytes(
            serialization.Encoding.DER,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
    ]


def _write_private(path: Path, key) -> None:
    path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    path.chmod(0o600)


def _ca_certificate(name: str, certificate_path: Path, private_material: list[bytes]):
    key = generate_private_key(public_exponent=65537, key_size=2048)
    private_material.extend(_private_blobs(key))
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    instant = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(instant - timedelta(days=1))
        .not_valid_after(instant + timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    certificate_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    return key, certificate


def _server_certificate(
    ca_key, ca_certificate, directory: Path, private_material: list[bytes]
) -> tuple[Path, Path]:
    key = generate_private_key(public_exponent=65537, key_size=2048)
    private_material.extend(_private_blobs(key))
    instant = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")]))
        .issuer_name(ca_certificate.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(instant - timedelta(days=1))
        .not_valid_after(instant + timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
            ),
            critical=False,
        )
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
        )
        .sign(ca_key, hashes.SHA256())
    )
    certificate_path = directory / "server-certificate.pem"
    key_path = directory / "server-private-key.pem"
    certificate_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    _write_private(key_path, key)
    return certificate_path, key_path


class LoopbackReleaseServer:
    def __init__(self, certificate: Path, private_key: Path) -> None:
        self.routes: dict[str, bytes] = {}
        self.case = "unstarted"
        self.requests: list[dict] = []
        self.stopped = False
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                raw = owner.routes.get(self.path)
                status = 200 if raw is not None else 404
                owner.requests.append(
                    {
                        "case": owner.case,
                        "path": self.path,
                        "status": status,
                        "tls_protocol": self.connection.version(),
                        "tls_cipher": self.connection.cipher(),
                    }
                )
                self.send_response(status)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header(
                    "Content-Length", str(len(raw) if raw is not None else 0)
                )
                self.end_headers()
                if raw is not None:
                    self.wfile.write(raw)

            def log_message(self, *args) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = False
        self.server.block_on_close = True
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(certificate, private_key)
        self.server.socket = context.wrap_socket(self.server.socket, server_side=True)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.url = f"https://127.0.0.1:{self.server.server_port}/release/"

    def _run(self) -> None:
        self.server.serve_forever(poll_interval=0.01)

    def serve(self, release: Path, case: str) -> None:
        self.routes = {
            f"/release/{path.relative_to(release).as_posix()}": path.read_bytes()
            for path in release.rglob("*")
            if path.is_file()
        }
        self.case = case

    def requests_for(self, case: str) -> list[dict]:
        return [request for request in self.requests if request["case"] == case]

    def stop(self) -> None:
        if self.stopped:
            return
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise RuntimeError("loopback HTTPS server thread did not stop")
        self.stopped = True


def _release_record(root: Path, verified: VerifiedRelease) -> dict:
    manifest_raw = (root / "manifest.json").read_bytes()
    manifest = parse_json(manifest_raw)
    if manifest != verified.manifest:
        raise AssertionError("verified manifest differs from staged manifest bytes")
    files = {}
    for entry in manifest["files"]:
        path = root / entry["path"]
        actual = _sha256(path)
        if actual != entry["sha256"] or path.stat().st_size != entry["bytes"]:
            raise AssertionError(f"release hash binding failed: {entry['path']}")
        files[entry["path"]] = actual
    return {
        "path": str(root),
        "manifest_raw_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "manifest_canonical_sha256": verified.manifest_sha256,
        "selected_sha256": hashlib.sha256(
            canonical_json(manifest["selected"])
        ).hexdigest(),
        "files_sha256": files,
    }


def _check_requests(
    server: LoopbackReleaseServer,
    case: str,
    manifest: dict,
    extra: set[str] | None = None,
) -> None:
    requests = server.requests_for(case)
    paths = [request["path"] for request in requests]
    expected = {"/release/manifest.json"} | {
        f"/release/{quote(entry['path'], safe='/')}" for entry in manifest["files"]
    }
    expected |= set() if extra is None else extra
    if paths[0] != "/release/manifest.json" or len(paths) != len(expected):
        raise AssertionError(f"unexpected request sequence for {case}")
    if set(paths) != expected:
        raise AssertionError(f"unexpected request coverage for {case}")
    for request in requests:
        if (
            request["status"] != 200
            or not str(request["tls_protocol"]).startswith("TLS")
            or not request["tls_cipher"]
        ):
            raise AssertionError(f"request lacks authenticated TLS evidence: {request}")


def _expect_failure(
    *,
    case: str,
    output: Path,
    state_path: Path,
    state_before: bytes,
    expected_type: type[Exception],
    expected_message: str,
    operation,
) -> dict:
    try:
        operation()
    except expected_type as exc:
        if expected_message not in str(exc):
            raise AssertionError(
                f"{case} failed incidentally rather than by its expected category: {exc}"
            ) from exc
        error_type = type(exc).__name__
        error = str(exc)
    else:
        raise AssertionError(f"{case} unexpectedly succeeded")
    if output.exists():
        raise AssertionError(f"failed output was retained: {output}")
    if state_path.read_bytes() != state_before:
        raise AssertionError(f"failed case changed committed state: {case}")
    return {
        "case": case,
        "status": "PASS",
        "expected_category": expected_message,
        "error_type": error_type,
        "error": error,
        "output_removed": True,
        "state_sha256": hashlib.sha256(state_before).hexdigest(),
        "state_unchanged": True,
    }


def _privacy_hits(
    output: Path,
    private_material: list[bytes],
    selected: dict,
    report_bytes: bytes,
) -> dict[str, list[str]]:
    hits = {"private_key_material": [], "native_forbidden_artifacts": []}
    native_bytes = (
        ROOT / "artifacts/t03/source-qwen38-27b/tokenizer.json"
    ).read_bytes()
    mapping = json.loads(
        (
            ROOT / "artifacts/t03/e2e/P6/trusted-bundle/trusted/byte_permutation.json"
        ).read_text()
    )
    permutation = base64.b64decode(mapping["table_base64"], validate=True)
    candidates = [path for path in output.rglob("*") if path.is_file()]
    candidates_data = [(path, path.read_bytes()) for path in candidates]
    candidates_data.append((output / "results.json", report_bytes))
    for path, data in candidates_data:
        relative = path.relative_to(output).as_posix()
        lowered = relative.lower()
        if any(
            marker in lowered
            for marker in ("byte_permutation", "source-qwen38-27b", "trusted-bundle")
        ):
            hits["native_forbidden_artifacts"].append(f"path:{relative}")
        if any(blob and blob in data for blob in private_material):
            hits["private_key_material"].append(relative)
        if data == native_bytes or b"source-qwen38-27b" in data:
            hits["native_forbidden_artifacts"].append(f"native-source:{relative}")
        if path.name != "mixed_tokenizer.json" and native_bytes in data:
            hits["native_forbidden_artifacts"].append(f"native-tokenizer:{relative}")
        if permutation in data:
            hits["native_forbidden_artifacts"].append(f"permutation:{relative}")

    number_schema = b'{"type":"number","multipleOf":0.25}'
    structural_schema = json.dumps(
        {
            "triggers": ["<tool>"],
            "structures": [
                {
                    "begin": "<tool>",
                    "schema": {
                        "type": "object",
                        "properties": {"value": {"type": "integer"}},
                        "required": ["value"],
                        "additionalProperties": False,
                    },
                    "end": "</tool>",
                }
            ],
        },
        separators=(",", ":"),
    ).encode()
    for directory in sorted(output.glob("*/release")) + sorted(
        output.glob("staged-v*")
    ):
        number = directory / "grammars" / (selected["lgram_number"]["handle"] + ".json")
        structural = (
            directory / "grammars" / (selected["lgram_structural"]["handle"] + ".json")
        )
        if number.exists():
            raw = number.read_bytes()
            if b'"multipleOf"' in raw or number_schema in raw:
                hits["native_forbidden_artifacts"].append(
                    f"number-schema:{number.relative_to(output).as_posix()}"
                )
        if structural.exists() and structural_schema in structural.read_bytes():
            hits["native_forbidden_artifacts"].append(
                f"structural-schema:{structural.relative_to(output).as_posix()}"
            )
    return hits


def _execute(
    *,
    functional_results: Path,
    unsigned_results: Path,
    output: Path,
    report: dict,
    private_material: list[bytes],
) -> None:
    functional, functional_raw = _read_object(functional_results)
    unsigned, unsigned_raw = _read_object(unsigned_results)
    if Path(unsigned["functional_source"]).resolve() != functional_results.resolve():
        raise ValueError("unsigned distribution functional path differs from source")
    if (
        unsigned["functional_source_sha256"]
        != hashlib.sha256(functional_raw).hexdigest()
    ):
        raise ValueError("unsigned distribution functional hash differs from source")
    actual_unsigned_driver = _sha256(ROOT / "scripts/verify_stage4_distribution.py")
    if unsigned["driver_sha256"] != actual_unsigned_driver:
        raise ValueError(
            "unsigned distribution does not bind the current hardened driver"
        )
    unsigned_release = Path(unsigned["release"]).resolve(strict=True)
    unsigned_manifest_raw = (unsigned_release / "manifest.json").read_bytes()
    unsigned_manifest = parse_json(unsigned_manifest_raw)
    report["source_bindings"] = {
        "functional_results": {
            "path": str(functional_results),
            "sha256": hashlib.sha256(functional_raw).hexdigest(),
        },
        "unsigned_distribution_results": {
            "path": str(unsigned_results),
            "sha256": hashlib.sha256(unsigned_raw).hexdigest(),
        },
        "unsigned_release_manifest": {
            "path": str(unsigned_release / "manifest.json"),
            "sha256": hashlib.sha256(unsigned_manifest_raw).hexdigest(),
            "selected_sha256": hashlib.sha256(
                canonical_json(unsigned_manifest["selected"])
            ).hexdigest(),
            "files_sha256": {
                entry["path"]: entry["sha256"] for entry in unsigned_manifest["files"]
            },
        },
        "drivers": {
            "authenticated_channel_runner": {
                "path": str(Path(__file__).resolve()),
                "sha256": _sha256(Path(__file__).resolve()),
            },
            "signing_api": {
                "path": str(ROOT / "scripts/sign_stage4_distribution.py"),
                "sha256": _sha256(ROOT / "scripts/sign_stage4_distribution.py"),
            },
            "deployment_api": {
                "path": str(ROOT / "scripts/deploy_stage4_distribution.py"),
                "sha256": _sha256(ROOT / "scripts/deploy_stage4_distribution.py"),
            },
            "authentication_core": {
                "path": str(ROOT / "src/mixed_tokenizer/distribution_auth.py"),
                "sha256": _sha256(ROOT / "src/mixed_tokenizer/distribution_auth.py"),
            },
            "unsigned_distribution_driver": {
                "path": str(ROOT / "scripts/verify_stage4_distribution.py"),
                "sha256": actual_unsigned_driver,
                "declared_sha256": unsigned["driver_sha256"],
            },
            "functional_driver": {
                "path": str(ROOT / "scripts/run_stage4_service.py"),
                "sha256": _sha256(ROOT / "scripts/run_stage4_service.py"),
                "declared_sha256": functional["driver_sha256"],
            },
        },
    }
    report["functional_gate"] = {
        "source_status": functional["status"],
        "source_validation_scope": functional["validation_scope"],
        "source_matrix_scope": functional["matrix_scope"],
        "source_complete_non_destructive_matrix": functional[
            "complete_non_destructive_matrix"
        ],
        "source_destructive_enginecore_included": functional[
            "destructive_enginecore_included"
        ],
        "source_resource_cleanup_gate_open": functional["resource_cleanup_gate_open"],
        "unchanged_by_this_run": True,
    }

    temporary_path = None
    server = None
    try:
        with tempfile.TemporaryDirectory(
            prefix="stage4-authenticated-channel-"
        ) as temp:
            temporary_path = Path(temp)
            signing_key = Ed25519PrivateKey.generate()
            signing_path = temporary_path / "ed25519-signing.pem"
            _write_private(signing_path, signing_key)
            private_material.extend(_private_blobs(signing_key))
            private_material.append(
                signing_key.private_bytes(
                    serialization.Encoding.Raw,
                    serialization.PrivateFormat.Raw,
                    serialization.NoEncryption(),
                )
            )
            external = output / "external"
            trust_path = external / "trusted-keys.json"
            trust = {
                "format": TRUST_STORE_FORMAT,
                "keys": {
                    public_key_id(signing_key.public_key()): base64.b64encode(
                        signing_key.public_key().public_bytes(
                            serialization.Encoding.Raw,
                            serialization.PublicFormat.Raw,
                        )
                    ).decode("ascii")
                },
            }
            trust_path.write_bytes(canonical_json(trust) + b"\n")
            ca_path = external / "ca.pem"
            ca_key, ca_certificate = _ca_certificate(
                "Stage-4 evidence CA", ca_path, private_material
            )
            _ca_certificate(
                "Stage-4 wrong evidence CA",
                temporary_path / "wrong-ca.pem",
                private_material,
            )
            certificate_path, server_key_path = _server_certificate(
                ca_key, ca_certificate, temporary_path, private_material
            )
            instant = datetime.now(UTC).replace(microsecond=0)
            issued_at = _time(instant - timedelta(minutes=1))
            expires_at = _time(instant + timedelta(hours=1))
            report["signed_releases"] = {}
            verified_signed = {}
            for version in (1, 2):
                signed_output = output / f"signed-v{version}"
                signing_report = sign_stage4_distribution(
                    functional_results=functional_results,
                    unsigned_results=unsigned_results,
                    output=signed_output,
                    private_key=signing_path,
                    trust_store=trust_path,
                    version=version,
                    issued_at=issued_at,
                    expires_at=expires_at,
                    now=instant,
                )
                release = signed_output / "release"
                verified = verify_release(
                    release, trust_store=trust_path, state=None, now=instant
                )
                manifest = verified.manifest
                if (
                    manifest["selected"] != unsigned_manifest["selected"]
                    or manifest["files"] != unsigned_manifest["files"]
                    or manifest["functional_source_sha256"]
                    != unsigned["functional_source_sha256"]
                ):
                    raise AssertionError(
                        "signed release did not preserve source bindings"
                    )
                verified_signed[version] = verified
                report["signed_releases"][f"v{version}"] = {
                    "signing_results": str(signed_output / "results.json"),
                    "signing_results_sha256": _sha256(signed_output / "results.json"),
                    "release": _release_record(release, verified),
                }
                if signing_report["production_rollout_approval"] is not False:
                    raise AssertionError("signing changed production approval")

            server = LoopbackReleaseServer(certificate_path, server_key_path)
            state_path = external / "release-state.json"
            report["positive_checks"] = []
            staged_verified = {}
            for version in (1, 2):
                case = f"fetch-v{version}"
                source = verified_signed[version].root
                server.serve(source, case)
                staged = fetch_release_https(
                    server.url,
                    ca_file=ca_path,
                    trust_store=trust_path,
                    state_path=state_path,
                    output=output / f"staged-v{version}",
                    now=datetime.now(UTC),
                )
                staged_verified[version] = staged
                _check_requests(server, case, verified_signed[version].manifest)
                if staged.manifest != verified_signed[version].manifest:
                    raise AssertionError("staged manifest differs from signed release")
                state = load_state(state_path)
                if (
                    state.version != version
                    or state.manifest_sha256 != staged.manifest_sha256
                ):
                    raise AssertionError(
                        "committed state does not bound staged release"
                    )
                report["positive_checks"].append(
                    {
                        "case": case,
                        "status": "PASS",
                        "version": version,
                        "manifest_canonical_sha256": staged.manifest_sha256,
                        "state_version": state.version,
                        "state_manifest_sha256": state.manifest_sha256,
                    }
                )
            if staged_verified[1].root == staged_verified[2].root:
                raise AssertionError("positive staging paths are not distinct")
            report["staged_releases"] = {
                f"v{version}": _release_record(staged.root, staged)
                for version, staged in staged_verified.items()
            }

            state_before = state_path.read_bytes()
            negative = output / "negative"
            report["negative_checks"] = []
            server.serve(verified_signed[2].root, "wrong-ca")
            report["negative_checks"].append(
                _expect_failure(
                    case="wrong-ca",
                    output=negative / "wrong-ca",
                    state_path=state_path,
                    state_before=state_before,
                    expected_type=ChannelError,
                    expected_message="HTTPS fetch failed",
                    operation=lambda: fetch_release_https(
                        server.url,
                        ca_file=temporary_path / "wrong-ca.pem",
                        trust_store=trust_path,
                        state_path=state_path,
                        output=negative / "wrong-ca",
                        now=datetime.now(UTC),
                    ),
                )
            )
            if server.requests_for("wrong-ca"):
                raise AssertionError("wrong CA unexpectedly reached HTTP application")

            server.serve(verified_signed[2].root, "prepared-tamper")
            selected = verified_signed[2].manifest["selected"]["lgram_number"]
            prepared_relative = f"grammars/{selected['handle']}.json"
            prepared_route = f"/release/{quote(prepared_relative, safe='/')}"
            changed = bytearray(server.routes[prepared_route])
            changed[0] ^= 1
            if len(changed) != len(server.routes[prepared_route]):
                raise AssertionError("prepared tamper was not same-size")
            server.routes[prepared_route] = bytes(changed)
            report["negative_checks"].append(
                _expect_failure(
                    case="prepared-tamper",
                    output=negative / "prepared-tamper",
                    state_path=state_path,
                    state_before=state_before,
                    expected_type=ValueError,
                    expected_message="signed artifact mismatch",
                    operation=lambda: fetch_release_https(
                        server.url,
                        ca_file=ca_path,
                        trust_store=trust_path,
                        state_path=state_path,
                        output=negative / "prepared-tamper",
                        now=datetime.now(UTC),
                    ),
                )
            )
            _check_requests(server, "prepared-tamper", verified_signed[2].manifest)

            server.serve(verified_signed[2].root, "nested-extra")
            nested_manifest = dict(verified_signed[2].manifest)
            nested_manifest["files"] = list(verified_signed[2].manifest["files"])
            nested = b"nested unauthenticated evidence"
            nested_manifest["files"].append(
                {
                    "path": "tokenizer/results.json",
                    "bytes": len(nested),
                    "sha256": hashlib.sha256(nested).hexdigest(),
                }
            )
            server.routes["/release/manifest.json"] = (
                canonical_json(nested_manifest) + b"\n"
            )
            server.routes["/release/tokenizer/results.json"] = nested
            report["negative_checks"].append(
                _expect_failure(
                    case="nested-extra",
                    output=negative / "nested-extra",
                    state_path=state_path,
                    state_before=state_before,
                    expected_type=ValueError,
                    expected_message="signature verification failed",
                    operation=lambda: fetch_release_https(
                        server.url,
                        ca_file=ca_path,
                        trust_store=trust_path,
                        state_path=state_path,
                        output=negative / "nested-extra",
                        now=datetime.now(UTC),
                    ),
                )
            )
            _check_requests(
                server,
                "nested-extra",
                nested_manifest,
                extra={"/release/tokenizer/results.json"},
            )

            server.serve(verified_signed[1].root, "rollback-v1")
            report["negative_checks"].append(
                _expect_failure(
                    case="rollback-v1",
                    output=negative / "rollback-v1",
                    state_path=state_path,
                    state_before=state_before,
                    expected_type=ValueError,
                    expected_message="release rollback rejected",
                    operation=lambda: fetch_release_https(
                        server.url,
                        ca_file=ca_path,
                        trust_store=trust_path,
                        state_path=state_path,
                        output=negative / "rollback-v1",
                        now=datetime.now(UTC),
                    ),
                )
            )
            _check_requests(server, "rollback-v1", verified_signed[1].manifest)
            if state_path.read_bytes() != state_before:
                raise AssertionError("negative cases changed committed state")
            report["final_state"] = {
                "path": str(state_path),
                "sha256": hashlib.sha256(state_before).hexdigest(),
                "version": load_state(state_path).version,
                "manifest_sha256": load_state(state_path).manifest_sha256,
            }
            report["external_public_storage"] = {
                "trust_store": {
                    "path": str(trust_path),
                    "sha256": _sha256(trust_path),
                },
                "ca_certificate": {
                    "path": str(ca_path),
                    "sha256": _sha256(ca_path),
                },
                "release_state": {
                    "path": str(state_path),
                    "sha256": _sha256(state_path),
                },
            }
    finally:
        if server is not None:
            server.stop()
            report["tls_requests"] = server.requests
            report["http_servers_stopped"] = server.stopped
        else:
            report["tls_requests"] = []
            report["http_servers_stopped"] = True
        report["ephemeral_private_keys_retained"] = bool(
            temporary_path is not None and temporary_path.exists()
        )


def run(
    functional_results: Path = DEFAULT_FUNCTIONAL,
    unsigned_results: Path = DEFAULT_UNSIGNED,
    output: Path = DEFAULT_OUTPUT,
) -> dict:
    functional_results = Path(functional_results).resolve(strict=True)
    unsigned_results = Path(unsigned_results).resolve(strict=True)
    output = Path(output).resolve(strict=False)
    if output.exists():
        raise FileExistsError("authenticated channel output must be new")
    if not output.parent.is_dir():
        raise ValueError("authenticated channel output parent must exist")
    output.mkdir()
    (output / "external").mkdir()
    (output / "negative").mkdir()
    private_material: list[bytes] = []
    report = {
        "task": "SCHEME3_STAGE4_AUTHENTICATED_CHANNEL",
        "status": "RUNNING",
        "scope": "authenticated-distribution-channel-only",
        "created_utc": datetime.now(UTC).isoformat(),
        "authenticated_channel_established_by_test": False,
        "overall_stage4_pass": False,
        "functional_and_production_gates_unchanged": True,
        "production_activation": False,
        "production_rollout_approval": False,
        "model_workloads_run": False,
        "external_network_used": False,
        "loopback_only": True,
        "synthetic_21_tests": {
            "status": "PASS",
            "tests": 21,
            "duration_seconds": 0.633,
            "rerun_in_this_evidence_run": False,
            "command": "python -B -m unittest -v test_distribution_auth test_stage4_distribution_channel",
        },
    }
    final_bytes = None
    try:
        _execute(
            functional_results=functional_results,
            unsigned_results=unsigned_results,
            output=output,
            report=report,
            private_material=private_material,
        )
        if (
            report["ephemeral_private_keys_retained"]
            or not report["http_servers_stopped"]
        ):
            raise AssertionError("ephemeral cleanup did not complete")
        report["status"] = "PASS"
        report["authenticated_channel_established_by_test"] = True
        report["privacy_scan"] = {
            "signed_staged_external_and_results_bytes_included": True,
            "private_key_material_hits": [],
            "native_forbidden_artifact_hits": [],
        }
        final_bytes = _json_bytes(report)
        selected = parse_json(
            (output / "signed-v2/release/manifest.json").read_bytes()
        )["selected"]
        hits = _privacy_hits(output, private_material, selected, final_bytes)
        if any(hits.values()):
            report["privacy_scan"] = hits
            raise AssertionError(f"public evidence privacy scan failed: {hits}")
    except Exception as exc:  # noqa: BLE001 - final evidence failure boundary
        report["status"] = "FAIL"
        report["authenticated_channel_established_by_test"] = False
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)
        final_bytes = _json_bytes(report)
    (output / "results.json").write_bytes(final_bytes)
    if report["status"] != "PASS":
        raise RuntimeError(
            f"authenticated channel evidence failed: {report.get('error')}"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--functional", type=Path, default=DEFAULT_FUNCTIONAL)
    parser.add_argument("--unsigned-results", type=Path, default=DEFAULT_UNSIGNED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run(args.functional, args.unsigned_results, args.output)
    print(
        json.dumps(
            {
                "status": report["status"],
                "scope": report["scope"],
                "report": str(Path(args.output).resolve() / "results.json"),
                "production_rollout_approval": False,
            }
        )
    )


if __name__ == "__main__":
    main()
