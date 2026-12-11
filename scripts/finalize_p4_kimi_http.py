from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path('/home/administrator/Constrained-Decoding2/mixed-tokenizer')
BASE = ROOT.parent
VLLM = BASE / 'vllm'
ARTIFACTS = ROOT / 'artifacts/p4-kimi-http'
OUT = Path('/mnt/d/Constrained-Decoding/scheme3-outputs/p4-kimi')
REPORT = ROOT / 'verification/reports/nine-model-p4/kimi-http-v1.json'
NATIVE = ROOT / 'verification/reports/nine-model-p4/kimi-fixtures-v7.json'
REVIEW = ROOT / 'verification/reports/nine-model-p4/kimi-native-code-review-v2.json'
EXPECTED_NATIVE = 'e73aef34a10ccd90e74d9f9a794cf21e7529c7474ccb7190420e202c5de2ea30'
EXPECTED_REVIEW = '8b1388e6769692bf11bbedb1a8df9d0a9172db19763aedb176660ea2e8a287f7'
PYTHON = ROOT / '.venv-t03/bin/python'
FINALIZER = ROOT / 'scripts/finalize_p4_kimi_http.py'
BEFORE_AUDIT = OUT / 'shared-source-freeze-before-k3-guidance.json'
AFTER_AUDIT = OUT / 'shared-source-freeze-after-all-kimi-cells.json'
EXPECTED_CELLS = {
    ('kimi-k26', 'xgrammar'): ('kimi26/runs/xgrammar-attempt2/report.json', '4b96274b4b82972f46c04115c9be7a8fbb57209b1488ba33255310d5d934c054'),
    ('kimi-k26', 'guidance'): ('kimi26/runs/guidance-attempt1/report.json', '17848b975c021555a30d1b03a389fd95718112550ad7aa844584e7d67d330582'),
    ('kimi-k3', 'xgrammar'): ('kimi3/runs/xgrammar-attempt1/report.json', '4c78d69e75db41dda43e87029b1e69b6ec594979f1fd50e3c6e366c530b149fd'),
    ('kimi-k3', 'guidance'): ('kimi3/runs/guidance-attempt1/report.json', '35b0bf3f05163d785f4641af4b584d673aae245676f7590c5a5f8c973ac3cdaa'),
}
EXPECTED_BUILDS = {
    'kimi26': ('fe16c119127c3b442af0e46375bc5b4396c4f33b058e875c457455d75d8b600d', '20d1661df6326750404963c1e98f8aceca360e0c64051036320c564a93fe9344'),
    'kimi3': ('6abfba5e5fb1488e0035ec71b20a9d424fbc47cf6fbf54272ec7b2aa8354b2f9', 'd8103b44dffdb3d8d298aa70f241640fa9c09682b959ce4c30f8bbedcfeedb3a'),
}
EXPECTED_SHARED = {
    'vllm/v1/structured_output/backend_xgrammar.py': '98025e9bbaa1addc6161e4df5b8299ad6fee80fca6985f3aeda2575382f3ccbc',
    'vllm/v1/structured_output/backend_guidance.py': '5162ce4d633b7d93d5f6cdd07c2afd17a535c4099e26db882b68ec35bfee3696',
}
EXPECTED_WORKERS = {
    'vllm/platforms/cpu.py': 'b3ce5ff3342fd552ceaed98550d3dc0965a3f06d613314a59ab50187b2166655',
    'vllm/v1/worker/cpu_model_runner.py': 'd10af2ee9602c60f0c9fc3504e3c7b3d30d72888388f469e6256fedc0d99ec68',
    'vllm/v1/worker/gpu_model_runner.py': '6b51560718d40c9722514da3ceef02e67d8b1c1034b783c24f901ab84ce76fd0',
}
EXPECTED_INVENTORIES = {
    'kimi3-pre-kda-transform-fix-inventory.json': '67962030d4cbe2d390a1dde9c7c9a8bc0101adea0f72fba39b0c45920c469850',
    'kimi26-attention-input-basis-quarantine-inventory.json': 'b64175fb45abee7487019d79b745ff337f3b86ba6a3122e2e72ac6d64ad4d0d8',
    'kimi3-attention-input-basis-quarantine-inventory.json': '486084bcc6c9cddf3a4dea96d0f3a6c97c71d68589aa92c3b4cdf7eeb3e88763',
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def record(path: Path) -> dict:
    path = path.resolve(strict=True)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def run(name: str, args: list[str]) -> dict:
    log = ARTIFACTS / f'{name}.log'
    if log.exists():
        raise FileExistsError(f'final log is immutable: {log}')
    env = dict(os.environ)
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               VLLM_TARGET_DEVICE='cpu', VLLM_NO_USAGE_STATS='1',
               P4_KIMI_LARGE_OUTPUT_ROOT=str(OUT))
    completed = subprocess.run(args, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=900, check=False)
    log.write_bytes(completed.stdout)
    text = completed.stdout.decode('utf-8', errors='replace')
    match = re.search(r'Ran (\d+) tests?', text)
    return {'name': name, 'argv': args, 'cwd': str(ROOT), 'returncode': completed.returncode,
            'ok': completed.returncode == 0, 'tests_run': int(match.group(1)) if match else 0,
            'skipped': [int(x) for x in re.findall(r'OK \(skipped=(\d+)\)', text)],
            'log': str(log), 'log_sha256': sha(log)}


def native_audit() -> dict:
    review = json.loads(REVIEW.read_text())
    expected_sources = review['source_and_artifact_verification']['source_sha256']
    sources = []
    for relative, expected in sorted(expected_sources.items()):
        item = record(BASE / relative)
        assert item['sha256'] == expected, (relative, item['sha256'], expected)
        sources.append(item)
    artifacts = []
    for tag, files in sorted(review['source_and_artifact_verification']['artifact_sha256'].items()):
        for name, expected in sorted(files.items()):
            item = record(ROOT / 'artifacts/p4-tiny' / tag / name)
            assert item['sha256'] == expected, (tag, name, item['sha256'], expected)
            artifacts.append({'profile': tag, 'name': name, **item})
    return {
        'native_report_sha256': EXPECTED_NATIVE, 'native_review_sha256': EXPECTED_REVIEW,
        'all_reviewed_source_hashes_match': True, 'all_native_artifact_hashes_match': True,
        'source_files': sources, 'artifact_files': artifacts,
    }


def shared_audit() -> dict:
    before = json.loads(BEFORE_AUDIT.read_text())
    after = json.loads(AFTER_AUDIT.read_text())
    assert after['all_before_source_bytes_unchanged'] is True
    current = []
    for item in after['sources']:
        actual = record(Path(item['path']))
        assert actual == item, (actual, item)
        current.append(actual)
    shared = []
    for relative, expected in sorted(EXPECTED_SHARED.items()):
        item = record(VLLM / relative)
        assert item['sha256'] == expected
        shared.append(item)
    workers = []
    for relative, expected in sorted(EXPECTED_WORKERS.items()):
        item = record(VLLM / relative)
        assert item['sha256'] == expected
        workers.append(item)
    return {
        'before_audit': record(BEFORE_AUDIT), 'after_audit': record(AFTER_AUDIT),
        'all_before_and_after_source_bytes_unchanged': True,
        'sources': current, 'shared_structured_output_sources': shared,
        'frozen_worker_sources': workers,
    }


def _tree_record(directory: Path) -> dict:
    rows = []
    for path in sorted(directory.rglob('*')):
        assert not path.is_symlink(), path
        if path.is_file():
            item = record(path)
            rows.append((path.relative_to(directory).as_posix(), item['bytes'], item['sha256']))
    digest = hashlib.sha256()
    for relative, size, file_sha in rows:
        digest.update(relative.encode() + b'\0' + str(size).encode() + b'\0' + file_sha.encode() + b'\n')
    return {
        'path': str(directory), 'file_count': len(rows), 'total_bytes': sum(x[1] for x in rows),
        'tree_sha256': digest.hexdigest(),
    }


def quarantine_audit() -> dict:
    inventories = []
    for name, expected in sorted(EXPECTED_INVENTORIES.items()):
        path = ARTIFACTS / name
        assert sha(path) == expected
        inventory = json.loads(path.read_text())
        root = Path(inventory.get('quarantine_path') or inventory['quarantined_path'])
        count = 0
        total = 0
        for item in inventory['files']:
            relative = item.get('relative_path') or item['path']
            target = Path(item.get('quarantined_path') or str(root / relative))
            actual = record(target)
            assert actual['bytes'] == item['bytes'] and actual['sha256'] == item['sha256']
            count += 1
            total += actual['bytes']
        inventories.append({
            **record(path), 'quarantine_directory': str(root),
            'all_inventory_file_hashes_match': True, 'verified_file_count': count,
            'verified_bytes': total,
        })
    trees = [_tree_record(path) for path in sorted(ARTIFACTS.glob('*.build-failed-*')) if path.is_dir()]
    return {'inventories': inventories, 'failed_build_trees': trees,
            'all_preserved_failed_build_trees_hashed': True}


def exact_cell_audit() -> list[dict]:
    cells = []
    for (profile, backend), (relative, expected) in sorted(EXPECTED_CELLS.items()):
        path = OUT / relative
        assert sha(path) == expected
        body = json.loads(path.read_text())
        assert body['status'] == 'PASS' and len(body['comparisons']) == 4
        assert body['native']['status'] == 'PASS' and body['mixed']['status'] == 'PASS'
        cells.append({'profile': profile, 'backend': backend, **record(path)})
    for tag, (manifest_sha, mixed_sha) in sorted(EXPECTED_BUILDS.items()):
        manifest = ARTIFACTS / tag / 'build-manifest.json'
        assert sha(manifest) == manifest_sha
        body = json.loads(manifest.read_text())
        assert body['weight_transform']['mixed_model_sha256'] == mixed_sha
        direct = OUT / tag / 'direct/attempt3/report.json'
        direct_body = json.loads(direct.read_text())
        assert direct_body['status'] == 'PASS'
        assert direct_body['build_manifest_sha256'] == manifest_sha
    return cells


def execution_sources() -> list[dict]:
    relatives = [
        'vllm/entrypoints/openai/api_server.py',
        'vllm/model_executor/models/kimi_k25.py',
        'vllm/model_executor/models/kimi_k25_cpu_mla.py',
        'vllm/models/kimi_k3/__init__.py',
        'vllm/models/kimi_k3/nvidia/model.py',
        'vllm/models/kimi_k3/nvidia/kda.py',
        'vllm/models/kimi_k3/nvidia/mla.py',
        'vllm/model_executor/layers/fused_moe/experts/cpu_moe.py',
    ]
    return [record(VLLM / relative) for relative in relatives]


assert not REPORT.exists(), 'final report already exists; refusing to rewrite it'
assert sha(NATIVE) == EXPECTED_NATIVE
assert sha(REVIEW) == EXPECTED_REVIEW
cells = exact_cell_audit()
native_before = native_audit()
shared_before = shared_audit()
quarantine_before = quarantine_audit()
commands = [
    run('final-py-compile', [str(PYTHON), '-m', 'py_compile',
        'scripts/run_p4_kimi_http.py', 'scripts/p4_kimi_http_runtime.py',
        'scripts/verify_p4_kimi_http_weights.py', 'scripts/finalize_p4_kimi_http.py',
        'tests/test_p4_kimi_http.py']),
    run('final-unit-tests', [str(PYTHON), '-m', 'unittest', 'tests.test_p4_kimi_http', '-v']),
]
status = 'PASS' if all(item['ok'] for item in commands) and commands[-1]['tests_run'] == 23 else 'FAIL'
sources = {name: sha(ROOT / name) for name in (
    'scripts/run_p4_kimi_http.py', 'scripts/p4_kimi_http_runtime.py',
    'scripts/verify_p4_kimi_http_weights.py', 'scripts/finalize_p4_kimi_http.py',
    'tests/test_p4_kimi_http.py', 'scripts/build_p4_kimi_fixtures.py',
    'tests/test_p4_kimi_fixtures.py',
)}
verification = {
    'format': 'p4-kimi-http-verification-v1', 'status': status, 'commands': commands,
    'source_files_sha256': sources, 'native_report_sha256': EXPECTED_NATIVE,
    'native_review_sha256': EXPECTED_REVIEW, 'python': sys.version,
    'package_versions': {name: importlib.metadata.version(name) for name in (
        'torch', 'transformers', 'vllm', 'xgrammar', 'llguidance')},
    'exact_cell_reports': cells, 'native_audit': native_before,
    'shared_source_audit': shared_before, 'quarantine_audit': quarantine_before,
    'large_output_root': str(OUT), 'post_report_audit_is_separate': True,
}
status_path = ARTIFACTS / 'verification-status.json'
if status_path.exists():
    raise FileExistsError(status_path)
status_path.write_bytes(canonical(verification))
print(f'verification={status_path} status={status}', flush=True)
if status != 'PASS':
    raise SystemExit(1)
report_command = run('final-report-command', [str(PYTHON), 'scripts/run_p4_kimi_http.py',
                                               'report', '--profile', 'all'])
if not report_command['ok'] or not REPORT.exists():
    print(json.dumps(report_command, indent=2), flush=True)
    raise SystemExit(1)
report = json.loads(REPORT.read_text())
assert report['status'] == 'PASS'
assert report['summary'] == {
    'profiles_with_latest_pass': 2, 'backend_pairs_with_latest_pass': 4,
    'native_mixed_comparison_pairs': 16, 'matrix_requests_native_and_mixed': 32,
    'cache_repeat_requests': 8, 'fail_closed_rejections': 12,
    'latest_http_requests_total': 52, 'focused_tests_run': 23,
}
report['finalization'] = {
    'finalizer': record(FINALIZER), 'report_command': report_command,
    'exact_cell_reports': cells, 'native_audit': native_before,
    'shared_source_audit': shared_before, 'quarantine_audit': quarantine_before,
    'execution_entrypoint_and_model_sources': execution_sources(),
    'post_report_audit_command': [str(PYTHON), '-m', 'unittest', 'tests.test_p4_kimi_http', '-v'],
    'post_report_audit_is_sidecar_not_self_referential': True,
}
report['constraints']['shared_structured_output_sources_modified_by_kimi'] = False
report['limitations'].append(
    'Final shared xgrammar/guidance backend bytes are the P5-frozen source hashes recorded in the before/after audits; Kimi did not modify them.'
)
REPORT.write_bytes(canonical(report))
REPORT.with_suffix('.sha256').write_text(f'{sha(REPORT)}  {REPORT.name}\n', encoding='utf-8')
post = run('final-post-report-audit', [str(PYTHON), '-m', 'unittest', 'tests.test_p4_kimi_http', '-v'])
report = json.loads(REPORT.read_text())
native_after = native_audit()
shared_after = shared_audit()
quarantine_after = quarantine_audit()
sidecar = REPORT.with_suffix('.sha256').read_text().split()[0]
all_unchanged = native_after == native_before and shared_after == shared_before and quarantine_after == quarantine_before
audit = {
    'format': 'p4-kimi-http-post-report-audit-v1',
    'status': 'PASS' if (
        post['ok'] and post['tests_run'] == 23 and not post['skipped']
        and report['status'] == 'PASS' and all_unchanged and sidecar == sha(REPORT)
    ) else 'FAIL',
    'report': str(REPORT), 'report_sha256': sha(REPORT),
    'report_sidecar_sha256': sha(REPORT.with_suffix('.sha256')),
    'verification_status': str(status_path), 'verification_status_sha256': sha(status_path),
    'post_report_command': post, 'source_files_sha256': sources,
    'native_report_sha256': EXPECTED_NATIVE, 'native_review_sha256': EXPECTED_REVIEW,
    'all_native_shared_worker_and_quarantine_bytes_unchanged': all_unchanged,
    'native_audit': native_after, 'shared_source_audit': shared_after,
    'quarantine_audit': quarantine_after, 'exact_cell_reports': cells,
    'finalizer': record(FINALIZER),
}
audit_path = ARTIFACTS / 'final-audit.json'
if audit_path.exists():
    raise FileExistsError(audit_path)
audit_path.write_bytes(canonical(audit))
print(json.dumps({'status': audit['status'], 'summary': report.get('summary'),
                  'report': str(REPORT), 'report_sha256': audit['report_sha256'],
                  'post_report_tests': post['tests_run'], 'post_report_skipped': post['skipped'],
                  'audit': str(audit_path), 'audit_sha256': sha(audit_path)},
                 indent=2), flush=True)
raise SystemExit(0 if audit['status'] == 'PASS' else 1)
