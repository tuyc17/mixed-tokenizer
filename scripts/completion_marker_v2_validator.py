"""Shared v4 terminal-marker schema + semantic validation.

Public interface:
    load_and_validate_completion_marker(marker_path, schema_path) -> dict

The returned dict contains the raw marker, verified aggregate/cell documents and
hash/path bindings. It never converts FAILED/ERROR into PASS. The publisher must
validate a temporary serialized marker through this same function before atomic
rename; P4 calls it again on the published marker.
"""
from __future__ import annotations
import collections
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import jsonschema

REPOSITORY = Path(__file__).resolve().parent
# Isolated development imports the frozen read-only repository explicitly. The
# promoted shared copy lives in <repository>/scripts and resolves identically.
for candidate in (REPOSITORY.parent, REPOSITORY, Path('/home/administrator/Constrained-Decoding2/mixed-tokenizer')):
    if (candidate / 'scripts/run_p5_text_matrix.py').is_file():
        REPOSITORY = candidate
        break
else:
    raise RuntimeError('cannot locate frozen mixed-tokenizer repository')
sys.path.insert(0, str(REPOSITORY / 'scripts'))
import run_p5_text_matrix as matrix  # noqa: E402

MARKER_SCHEMA = 'scheme3-p5-complete144-terminal-marker-v2'
CELL_SCHEMA = 'scheme3-nine-model-p5-text-cell-v1'
COMMAND_SCHEMA = 'scheme3-p5-immutable-command-v1'
MARKER_FILENAME = 'completion-marker-v2.json'
BASE_FILES = {'command.json', 'driver.log'}
MONITOR_FILES = {'resource-monitor.jsonl', 'resource-summary.json'}
REPORT_FILE = 'work/report.json'
PREEXEC = 'not_run_preexecution_na'
EXECUTED = 'executed_monitor_and_summary'


def sha256_file(path: os.PathLike[str] | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def _no_symlink(path: Path) -> None:
    path = Path(path).absolute()
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise ValueError(f'symlink path component rejected: {current}')


def verified_file(binding: dict[str, Any], *, regular: bool = True) -> tuple[Path, str]:
    if not isinstance(binding, dict) or set(binding) != {'path', 'sha256'}:
        raise ValueError('file binding must contain exactly path/sha256')
    path = Path(binding['path'])
    if not path.is_absolute():
        raise ValueError(f'non-absolute binding path: {path}')
    _no_symlink(path)
    if regular and not path.is_file():
        raise ValueError(f'bound file is absent or not regular: {path}')
    if not regular and not path.exists():
        raise ValueError(f'bound path is absent: {path}')
    digest = sha256_file(path)
    if digest != binding['sha256']:
        raise ValueError(f'file binding hash mismatch: {path}')
    return path, digest


def strict_load(path: os.PathLike[str] | str) -> Any:
    path = Path(path)
    _no_symlink(path)
    if not path.is_file():
        raise ValueError(f'not a regular JSON file: {path}')
    text = path.read_text(encoding='utf-8')
    def reject_constant(value: str) -> None:
        raise ValueError(f'non-finite JSON number: {value}')
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=reject_constant)


def _binding_for(path: Path) -> dict[str, str]:
    return {'path': str(path), 'sha256': sha256_file(path)}


def _key(value: Any) -> tuple[str, str, str]:
    if not isinstance(value, list) or len(value) != 3 or not all(isinstance(item, str) for item in value):
        raise ValueError(f'invalid matrix key: {value!r}')
    return tuple(value)  # type: ignore[return-value]


def _require_exact_mapping(actual: dict[str, Any], expected: dict[str, Any], label: str) -> None:
    if actual != expected:
        raise ValueError(f'{label} mismatch: actual={actual!r} expected={expected!r}')


def _validate_report_identity(report: Any, cell: dict[str, Any]) -> bool:
    return bool(
        isinstance(report, dict)
        and report.get('status') == 'PASS'
        and report.get('profile') == cell.get('canonical_profile')
        and report.get('p5_feature') == cell.get('feature')
        and report.get('grammar_backend') == cell.get('backend')
    )


def _validate_cell_files(entry: dict[str, Any], cell: dict[str, Any], attempt: Path) -> dict[str, Any]:
    declared = entry['files_sha256']
    if not isinstance(declared, dict):
        raise ValueError('files_sha256 must be an object')
    for relative, expected in declared.items():
        target = Path(relative)
        if target.is_absolute() or '..' in target.parts or str(target) != relative:
            raise ValueError(f'unsafe cell evidence path: {relative}')
        path, digest = verified_file({'path': str(attempt / target), 'sha256': expected})
        if path.resolve() != (attempt / target).resolve():
            raise AssertionError('resolved evidence path mismatch')
    report_path = attempt / REPORT_FILE
    report_binding = entry.get('report')
    reasons = set(cell['failure_reasons'])
    preexec = entry['resource_sampling'] == PREEXEC
    if preexec:
        if set(declared) != BASE_FILES:
            raise ValueError('pre-execution NOT_RUN cells require exactly command.json+driver.log')
        if not (
            cell['status'] == 'FAILED' and cell['outcome'] == 'ERROR'
            and cell['execution_status'] == 'NOT_RUN' and cell['returncode'] is None
            and cell['report_status'] == 'MISSING' and report_binding is None
            and reasons == {'EXECUTION_ERROR', 'MISSING_REPORT'}
            and cell['resource_aborted'] is False and cell['resource_abort'] is None
            and cell['timed_out'] is False and cell['owned_service_cleanup'] == []
        ):
            raise ValueError('invalid pre-execution NOT_RUN semantic variant')
        for relative in (*sorted(MONITOR_FILES), REPORT_FILE):
            _no_symlink(attempt / relative)
            if os.path.lexists(attempt / relative):
                raise ValueError(f'pre-execution evidence padding/leftover rejected: {relative}')
        return {'variant': 'preexecution_not_run', 'report': None}

    if entry['resource_sampling'] != EXECUTED:
        raise ValueError('unknown resource_sampling variant')
    if not MONITOR_FILES.issubset(declared):
        raise ValueError('executed cells require declared resource monitor and summary')
    resource_summary = strict_load(attempt / 'resource-summary.json')
    if not (
        isinstance(resource_summary, dict)
        and resource_summary.get('schema') == 'scheme3-p5-cell-resource-summary-v1'
        and type(resource_summary.get('sample_count')) is int and resource_summary['sample_count'] >= 1
        and resource_summary.get('resource_aborted') is cell['resource_aborted']
        and resource_summary.get('owned_cell_groups_only') is True
        and resource_summary.get('matrix_wide_kill') is False
    ):
        raise ValueError('executed resource summary semantics/sample_count mismatch')
    monitor_path = attempt / 'resource-monitor.jsonl'
    if not monitor_path.is_file() or monitor_path.stat().st_size <= 0:
        raise ValueError('executed resource monitor must be a nonempty regular file')
    def reject_monitor_constant(value: str) -> None:
        raise ValueError(f'non-finite monitor JSON number: {value}')
    monitor_lines = monitor_path.read_text(encoding='utf-8').splitlines()
    if not monitor_lines or any(not line.strip() for line in monitor_lines):
        raise ValueError('resource monitor contains no samples or blank JSONL records')
    monitor_samples = [json.loads(line, object_pairs_hook=_pairs, parse_constant=reject_monitor_constant) for line in monitor_lines]
    if len(monitor_samples) != resource_summary['sample_count']:
        raise ValueError('resource summary sample_count differs from actual monitor JSONL records')
    for sample in monitor_samples:
        if not (
            isinstance(sample, dict) and isinstance(sample.get('timestamp_utc'), str)
            and type(sample.get('mem_available_kib')) is int and sample['mem_available_kib'] >= 0
            and type(sample.get('swap_free_kib')) is int and sample['swap_free_kib'] >= 0
            and type(sample.get('owned_cell_rss_kib')) is int and sample['owned_cell_rss_kib'] >= 0
            and isinstance(sample.get('owned_cell_members'), list)
        ):
            raise ValueError('invalid actual resource monitor sample')
    if cell['execution_status'] not in {'FAIL', 'PASS'} or cell['returncode'] is None:
        raise ValueError('executed cells require execution_status=FAIL/PASS and non-null returncode')
    if cell['status'] == 'PASS':
        if not (
            cell['outcome'] == 'PASS' and cell['execution_status'] == 'PASS'
            and cell['returncode'] == 0 and reasons == set()
            and cell['report_status'] == 'PASS' and report_binding is not None
            and set(declared) == BASE_FILES | MONITOR_FILES | {REPORT_FILE}
            and cell['resource_aborted'] is False and cell['resource_abort'] is None
            and cell['timed_out'] is False
        ):
            raise ValueError('PASS requires executed returncode=0, valid report and exactly five evidence files')
        report = strict_load(report_path)
        if report.get('status') != 'PASS' or not _validate_report_identity(report, cell):
            raise ValueError('PASS report identity/status mismatch')
        bound_report, digest = verified_file(report_binding)
        if bound_report != report_path.absolute() or declared[REPORT_FILE] != digest:
            raise ValueError('PASS report binding mismatch')
        return {'variant': 'executed_pass', 'report': report}

    if cell['status'] != 'FAILED' or cell['outcome'] not in {'FAIL', 'ERROR'}:
        raise ValueError('executed terminal cell status/outcome mismatch')
    if cell['outcome'] == 'FAIL' and 'EXECUTION_FAIL' not in reasons:
        raise ValueError('outcome FAIL requires EXECUTION_FAIL')
    if cell['outcome'] == 'ERROR' and not reasons & {'RESOURCE_ABORT', 'EXECUTION_ERROR', 'INVALID_REPORT'}:
        raise ValueError('outcome ERROR lacks an actual error cause')
    if bool(cell['resource_aborted']) != (cell['resource_abort'] is not None):
        raise ValueError('resource_abort flag/body mismatch')
    if cell['outcome'] != 'ERROR' and (cell['resource_aborted'] or 'RESOURCE_ABORT' in reasons):
        raise ValueError('resource abort must remain outcome ERROR')
    if set(declared) not in (BASE_FILES | MONITOR_FILES, BASE_FILES | MONITOR_FILES | {REPORT_FILE}):
        raise ValueError('executed FAILED/ERROR requires exactly four or five declared evidence files')
    has_declared_report = REPORT_FILE in declared
    if not has_declared_report:
        if report_binding is not None or not reasons & {'MISSING_REPORT', 'INVALID_REPORT'}:
            raise ValueError('four-file executed cell requires MISSING_REPORT or INVALID_REPORT and null report binding')
        if 'MISSING_REPORT' in reasons:
            if cell['report_status'] != 'MISSING' or os.path.lexists(report_path):
                raise ValueError('MISSING_REPORT requires report_status=MISSING and absent report path')
        else:
            if cell['report_status'] != 'ERROR':
                raise ValueError('four-file INVALID_REPORT requires report_status=ERROR')
            _no_symlink(report_path)
            if report_path.is_file():
                raise ValueError('regular INVALID_REPORT file must be hash-bound as fifth evidence file')
        return {'variant': 'executed_error_four_file', 'report': None}

    if 'MISSING_REPORT' in reasons or report_binding is None:
        raise ValueError('five-file executed cell cannot claim MISSING_REPORT/null report')
    bound_report, digest = verified_file(report_binding)
    if bound_report != report_path.absolute() or declared[REPORT_FILE] != digest:
        raise ValueError('executed report binding mismatch')
    if 'INVALID_REPORT' in reasons:
        if cell['outcome'] != 'ERROR' or cell['report_status'] != 'ERROR':
            raise ValueError('raw INVALID_REPORT must remain outcome ERROR/report_status ERROR')
        try:
            candidate = strict_load(report_path)
        except Exception:
            candidate = None
        if _validate_report_identity(candidate, cell):
            raise ValueError('valid matching PASS report cannot be labelled INVALID_REPORT')
        return {'variant': 'executed_invalid_raw_report', 'report': None, 'raw_report_binding': report_binding}
    report = strict_load(report_path)
    if not isinstance(report, dict) or report.get('status') != 'FAILED' or cell['report_status'] != 'FAILED':
        raise ValueError('valid executed FAILED/ERROR report must have status FAILED')
    if not (
        report.get('profile') == cell['canonical_profile']
        and report.get('p5_feature') == cell['feature']
        and report.get('grammar_backend') == cell['backend']
    ):
        if 'REPORT_IDENTITY_MISMATCH' not in reasons:
            raise ValueError('report identity mismatch lacks explicit failure reason')
    return {'variant': 'executed_failed_or_error_with_report', 'report': report}


def load_and_validate_completion_marker(marker_path: os.PathLike[str] | str, schema_path: os.PathLike[str] | str) -> dict[str, Any]:
    """Validate pinned Draft202012 schema and all 144 terminal cell variants.

    Shared validator responsibility: internal authorization/audit/candidate/root
    consistency, exact on-disk inventory and hashes, source62 equality, aggregate
    consistency, and cell resource/report variants. P4 remains responsible for
    comparing authorization/audit/candidate/freeze/reference hashes against its
    external allowlist and for running F9; internal consistency is not approval.
    """
    marker_path = Path(marker_path).absolute()
    schema_path = Path(schema_path).absolute()
    schema = strict_load(schema_path)
    jsonschema.Draft202012Validator.check_schema(schema)
    marker = strict_load(marker_path)
    jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()).validate(marker)
    current62 = matrix.source_hashes()
    if marker['source62_sha256'] != current62:
        raise ValueError('marker source62 differs from current frozen source inventory')
    p5_root = Path(marker['formal_p5_output_root']).absolute()
    expected_marker = p5_root / MARKER_FILENAME
    if marker_path not in {expected_marker, Path(str(expected_marker) + '.tmp')}:
        raise ValueError(f'unexpected marker path: {marker_path}; expected {expected_marker}')
    authorization_path, _ = verified_file(marker['launch_authorization'])
    authorization = strict_load(authorization_path)
    if not (
        authorization.get('schema') == 'scheme3-nine-model-launch-authorization-v1'
        and authorization.get('launch_authorized') is True
        and authorization.get('independent_final_audit_complete') is True
        and authorization.get('candidate', {}).get('id') == marker['candidate_id']
        and Path(authorization.get('formal_p5_output_root', '')).absolute() == p5_root
    ):
        raise ValueError('marker launch authorization/root/candidate consistency failed')
    if marker['audit_report'] != authorization.get('audit_report'):
        raise ValueError('marker audit binding differs from launch authorization')
    audit_path, _ = verified_file(marker['audit_report'])
    audit = strict_load(audit_path)
    if audit.get('audit_passed') is not True or audit.get('candidate_id') != marker['candidate_id'] or audit.get('material_failure_count') != 0 or audit.get('errors'):
        raise ValueError('bound independent audit is not PASS for this candidate')

    aggregate_path, _ = verified_file(marker['aggregate'])
    if aggregate_path != (p5_root / 'aggregates/aggregate-0001.json').absolute():
        raise ValueError('aggregate path is not canonical aggregate-0001.json')
    aggregate = strict_load(aggregate_path)
    if aggregate.get('source_sha256') != current62 or aggregate.get('source_sha256_after') != current62:
        raise ValueError('aggregate source62 mismatch')
    if not (
        aggregate.get('complete_inventory') is True and aggregate.get('serial_execution') is True
        and aggregate.get('continue_on_cell_failure') is True
        and aggregate.get('attempt0001_exactly_once_per_cell') is True
        and aggregate.get('source_unchanged') is True and aggregate.get('resume_or_retry_used') is False
        and aggregate.get('cell_assertions_relaxed') is False and aggregate.get('matrix_wide_resource_kill') is False
    ):
        raise ValueError('aggregate inventory/no-retry/no-relaxation invariants failed')
    manifest = matrix.load_p5_text_manifest(matrix.DEFAULT_MANIFEST)
    expected = set(matrix.matrix_keys(manifest))
    entries = marker['cells']
    observed_keys = [_key(entry['key']) for entry in entries]
    if len(set(observed_keys)) != 144 or set(observed_keys) != expected:
        raise ValueError('marker keys are not exactly the complete 144-cell inventory')
    actual_paths = sorted((p5_root / 'cells').glob('*/*/*/attempts/*/cell.json'))
    expected_paths = [p5_root / 'cells' / a / b / f / 'attempts/0001/cell.json' for a, b, f in sorted(expected)]
    if actual_paths != expected_paths:
        raise ValueError('on-disk cell inventory/attempt0001 exclusivity mismatch')
    cells: dict[str, Any] = {}
    cell_bindings: dict[str, Any] = {}
    resource_counts = collections.Counter()
    for entry in entries:
        key = _key(entry['key'])
        alias, backend, feature = key
        attempt = p5_root / 'cells' / alias / backend / feature / 'attempts/0001'
        if [path.name for path in (attempt.parent).iterdir() if path.is_dir()] != ['0001']:
            raise ValueError(f'attempt directory mismatch: {key}')
        cell_path, _ = verified_file(entry['cell'])
        if cell_path != (attempt / 'cell.json').absolute():
            raise ValueError(f'noncanonical cell binding path: {key}')
        cell = strict_load(cell_path)
        if not (
            cell.get('schema') == CELL_SCHEMA and cell.get('profile_alias') == alias
            and cell.get('backend') == backend and cell.get('feature') == feature
            and cell.get('attempt') == 1 and cell.get('status') == entry['status']
            and cell.get('outcome') == entry['outcome']
        ):
            raise ValueError(f'cell identity/status mismatch: {key}')
        command = strict_load(attempt / 'command.json')
        if not (
            command.get('schema') == COMMAND_SCHEMA and command.get('canonical_profile') == cell['canonical_profile']
            and command.get('profile_alias') == alias and command.get('backend') == backend
            and command.get('feature') == feature and command.get('source_sha256') == current62
            and command.get('argv') == cell.get('argv')
        ):
            raise ValueError(f'immutable command/source62 mismatch: {key}')
        file_result = _validate_cell_files(entry, cell, attempt)
        resource_counts[entry['resource_sampling']] += 1
        cells['/'.join(key)] = cell
        cell_bindings['/'.join(key)] = {'entry': entry, 'cell_path': str(cell_path), **file_result}
    pass_cells = sorted('/'.join(_key(entry['key'])) for entry in entries if entry['status'] == 'PASS')
    failed_cells = sorted('/'.join(_key(entry['key'])) for entry in entries if entry['status'] == 'FAILED')
    error_cells = sorted('/'.join(_key(entry['key'])) for entry in entries if entry['outcome'] == 'ERROR')
    execution_failed = sorted('/'.join(_key(entry['key'])) for entry in entries if 'EXECUTION_FAIL' in cells['/'.join(_key(entry['key']))]['failure_reasons'])
    missing_report = sorted('/'.join(_key(entry['key'])) for entry in entries if 'MISSING_REPORT' in cells['/'.join(_key(entry['key']))]['failure_reasons'])
    expected_counts = {
        'expected_cells': 144, 'observed_cells': 144, 'pass_cells': len(pass_cells),
        'failed_cells': len(failed_cells), 'error_cells': len(error_cells),
        'incomplete_cells': 0, 'missing_cells': 0,
    }
    if marker['counts'] != expected_counts:
        raise ValueError('marker counts mismatch')
    actual_status = 'PASS' if not failed_cells else 'FAILED'
    if marker['status'] != actual_status or aggregate.get('status') != actual_status:
        raise ValueError('terminal marker/aggregate status mismatch')
    if not (
        aggregate.get('expected_cells') == 144 and aggregate.get('observed_cells') == 144
        and aggregate.get('inventory_complete') is True and aggregate.get('missing_cells') == []
        and aggregate.get('selected_pass') is (actual_status == 'PASS')
    ):
        raise ValueError('aggregate complete144 inventory/count invariants mismatch')
    if [item.split('/') for item in failed_cells] != marker['failed_cells'] or [item.split('/') for item in error_cells] != marker['error_cells']:
        raise ValueError('marker failed/error lists mismatch')
    if aggregate.get('passed_cells') != len(pass_cells):
        raise ValueError('aggregate passed_cells mismatch')
    for field, actual in {
        'failed_cells': failed_cells, 'error_cells': error_cells,
        'execution_failed_cells': execution_failed, 'missing_report_cells': missing_report,
    }.items():
        if aggregate.get(field) != [item.split('/') for item in actual]:
            raise ValueError(f'aggregate {field} mismatch')
    if resource_counts[PREEXEC] + resource_counts[EXECUTED] != 144:
        raise ValueError('resource sampling coverage mismatch')
    return {
        'marker': marker, 'marker_path': str(marker_path), 'marker_sha256': sha256_file(marker_path),
        'aggregate': aggregate, 'aggregate_path': str(aggregate_path), 'aggregate_sha256': sha256_file(aggregate_path),
        'cells': cells, 'cell_bindings': cell_bindings,
        'counts': expected_counts, 'resource_sampling_counts': dict(sorted(resource_counts.items())),
        'legacy_aggregate_resource_sampling_per_cell': aggregate.get('resource_sampling_per_cell'),
        'authorization_path': str(authorization_path), 'audit_path': str(audit_path),
        'authorization_sha256': sha256_file(authorization_path), 'audit_sha256': sha256_file(audit_path),
        'external_allowlist_authorization_verified': False,
        'final_acceptance': False, 'full_support_claimed': False,
    }


__all__ = [
    'EXECUTED', 'MARKER_FILENAME', 'MARKER_SCHEMA', 'PREEXEC',
    'load_and_validate_completion_marker', 'sha256_file', 'strict_load', 'verified_file',
]
