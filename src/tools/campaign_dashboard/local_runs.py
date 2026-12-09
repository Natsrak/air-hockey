# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Read saved local run evidence without opening model binaries or archived source."""

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re

from .model import is_metric, suite_identity, training_runtime


ARCHIVE_DIRS = {'source', 'checkpoints', '__pycache__', '.git', '.pytest_cache', '.venv',
                'downloaded', 'downloaded_models', 'downloaded_interception', 'downloaded_sweeps'}
MAX_ARTIFACT_BYTES = 32_000_000
IDENTITY_NAMES = {'report.json', 'summary.json', 'result.json', 'comparison.json', 'evaluation.json',
                  'test_report.json', 'ranking.json', 'collected.json', 'pilot_report.json',
                  'selection.json', 'manifest.json', 'baseline.json', 'jobs.tsv'}
EVIDENCE_NAME = re.compile(
    r'(^|[-_])(benchmarks?|comparison|diagnos\w*|evaluations?|findings|metrics|playback|qualification|'
    r'ranked|replays?|reports?|results?|smoke|summary|tests?|timing|validation|verification)([-_.]|$)', re.I)
EVIDENCE_KEY = re.compile(
    r'(^|_)(conceded|scored|saves?|timeouts?|episodes|rallies|success_rate|goal_rate|goals|'
    r'held_out|tests|trial_count|qualified|qualification|outcomes|rejection_rate|seconds|'
    r'passed|failed|matches|contacts|counts|results)(_|$)')
SETUP_NAMES = {'config.json', 'campaign.json', 'tasks.json', 'metadata.json', 'manifest.json',
               'submission_manifest.json', 'launch_manifest.json', 'seed_reservations.json',
               'comparison_contract.json', 'preset.json', 'experiment.json', 'production_recipe.json',
               'workflow_submissions.json', 'dashboard_registration.json', 'controller_state.json',
               'launch_status.json', 'launch_record.json', 'inventory.json', 'implementation_status.json',
               'recovery_manifest.json', 'upload_manifest.json'}


def document_id(document):
    """Hash a JSON document's canonical form, so copies match regardless of formatting."""
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def cluster_index(bundle):
    """Index cluster runs, result documents and ledgers so local duplicates are skipped."""
    runs, documents, source_files, ledgers = set(), set(), [], {}
    # Record identities of everything already collected from the cluster
    for name, text in bundle.get('files', {}).items():
        path = Path(name)
        if path.name == 'metrics.csv':  # a training run, keyed by its directory
            runs.add(path.parent.name)
        if path.name in IDENTITY_NAMES:  # result files used to spot local duplicates
            source_files.append(name)
            # Ledgers match by content; JSON results by canonical hash
            if path.name == 'jobs.tsv':
                ledgers[text.strip()] = str(path.parent)
            else:
                try:
                    documents.add(document_id(json.loads(text)))
                except ValueError:
                    continue
    return dict(runs=sorted(runs), documents=sorted(documents), files=source_files, ledgers=ledgers)


def has_results(document, depth=0):
    """Tell whether a JSON document holds result-like keys within four levels."""
    if depth >= 4:  # don't search deeper
        return False
    if isinstance(document, list):  # sample the first few entries
        return any(has_results(value, depth + 1) for value in document[:4])
    if not isinstance(document, dict):  # scalars hold no keys
        return False
    return any(EVIDENCE_KEY.search(key) and value not in (None, {}, [])
               or has_results(value, depth + 1) for key, value in document.items())


def read_document(path):
    """Parse a JSON file, or return None if unreadable or over the size cap."""
    try:
        if path.stat().st_size <= MAX_ARTIFACT_BYTES:  # skip oversized files
            return json.loads(path.read_text())
    except (OSError, UnicodeError, ValueError):
        pass
    return None


def evaluation_rows(document, label=''):
    """Extract numeric results while leaving episode traces in the source files."""
    if not isinstance(document, dict):  # only objects carry named metrics
        return
    metrics = {key: value for key, value in document.items()
               if type(value) in (int, float) and math.isfinite(value) and (is_metric(key) or key in (
                   'episodes', 'rallies', 'goals_scored', 'goals_conceded', 'goal_differential',
                   'goal_difference', 'fast_bank_concession_rate', 'rejection_rate'))}
    if 'goal_difference' in metrics and 'goal_differential' not in metrics:  # normalize the name
        metrics['goal_differential'] = metrics.pop('goal_difference')
    if metrics:  # emit this level's metrics
        yield label, metrics
    # Recurse into nested result sections
    for key in ('metrics', 'validation', 'test', 'evaluation', 'summary', 'suite'):
        nested = document.get(key)
        if isinstance(nested, dict):
            yield from evaluation_rows(nested, f'{label} · {key}' if label else key)
    # Recurse into each entry of ranked or candidate lists
    for key in ('candidates', 'ranking', 'ranked', 'results', 'held_out'):
        value = document.get(key)
        if isinstance(value, list):
            for index, entry in enumerate(value, start=1):
                yield from evaluation_rows(entry, f'{label} {key} {index}'.strip())


def training_curve(path, base):
    """Load a run's metrics.csv as a learning curve (at most about 1200 points)."""
    config = read_document(path.parent / 'config.json') or {}
    metadata = read_document(path.parent / 'metadata.json') or {}
    summary = read_document(path.parent / 'summary.json') or {}
    rows = []
    try:
        with path.open(newline='') as handle:
            # Keep numeric rows that have a step count
            for raw in csv.DictReader(handle):
                try:
                    row = {key: float(value) for key, value in raw.items() if key and value not in (None, '')}
                except ValueError:
                    continue
                if 'environment_steps' in row and math.isfinite(row['environment_steps']):
                    rows.append({key: value for key, value in row.items() if math.isfinite(value)
                                 and (is_metric(key) or key in ('environment_steps', 'elapsed_seconds'))})
    except (OSError, UnicodeError):
        return None
    if not rows:  # empty log
        return None
    stride = max(1, len(rows) // 1200)
    sampled = rows[::stride]
    if sampled[-1] != rows[-1]:  # always keep the final point
        sampled.append(rows[-1])
    revision = metadata.get('revision')
    directory = path.parent
    stage = config.get('environment') or 'local training'
    return dict(id=directory.relative_to(base).as_posix(), name=directory.name, stage=stage,
                seed=config.get('seed'), revision=revision, rows=sampled, config=config,
                architecture=config.get('network', {}).get('hidden_sizes', []),
                training_seconds=training_runtime(rows, summary),
                suite_id=suite_identity(config, revision=revision), evaluation_note='Saved local trainer CSV')


def walk_evidence(root):
    """Yield text result files under root, skipping archives, hidden dirs and symlinks."""
    for directory, dirs, files in os.walk(root):
        location = Path(directory)
        if '.git' in dirs or '.git' in files:
            # An isolated source checkout can contain its own run archive.
            dirs.clear()
            nested = location / 'decision_making' / 'runs'
            if nested.is_dir() and not nested.is_symlink():
                yield from walk_evidence(nested)
            continue
        dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ARCHIVE_DIRS
                   and not (location / d).is_symlink()]
        # Only text-like result and log files
        for name in sorted(files):
            path = location / name
            if not path.is_symlink() and path.suffix in ('.json', '.jsonl', '.csv', '.md', '.txt', '.log'):
                yield path


def scan_local_runs(root, indexed=None):
    """Build a dashboard campaign per local run folder, skipping what the cluster already has."""
    indexed = indexed or {}
    known_runs = set(indexed.get('runs', ()))
    known_documents = set(indexed.get('documents', ()))
    known_files = set(indexed.get('files', ()))
    ledgers = indexed.get('ledgers', {})
    campaigns = []
    if not root.is_dir():  # no local runs directory
        return dict(campaigns=[], warnings=[], collected_at=None)
    warnings = []
    # Each top-level folder becomes one local campaign
    for folder in sorted(root.iterdir()):
        # Skip files, links, hidden and archive folders
        if (not folder.is_dir() or folder.is_symlink() or folder.name.startswith('.')
                or folder.name in ARCHIVE_DIRS):
            continue
        cid = hashlib.sha256(str(folder).encode()).hexdigest()[:16]
        files = list(walk_evidence(folder))
        try:
            ledger = folder / 'jobs.tsv'
            remote_root = ledgers.get(ledger.read_text().strip()) if ledger.is_file() and not ledger.is_symlink() else None
        except (OSError, UnicodeError):
            remote_root = None
        runs, evidence, scores = [], [], []
        # Classify each file as a training curve, result evidence, or skip it
        for path in files:
            relative = path.relative_to(folder).as_posix()
            if remote_root and f'{remote_root}/{relative}' in known_files:  # downloaded copy of a cluster file
                continue
            # Training curves, unless the cluster already has this run
            if path.name == 'metrics.csv':
                if path.parent.name in known_runs:
                    continue
                run = training_curve(path, folder)
                if run is not None:  # record the curve, or note an empty log
                    runs.append(run)
                    evidence.append(dict(path=relative, kind='Training curve'))
                else:
                    evidence.append(dict(path=relative, kind='Training log · no recorded samples'))
                continue
            # Skip cluster-known run summaries and setup or export files
            if path.parent.name in known_runs and path.name in ('summary.json', 'initial_evaluation.json'):
                continue
            if path.name.lower() in SETUP_NAMES or path.name.endswith('.export.json'):
                continue
            named = bool(EVIDENCE_NAME.search(path.name))
            document = read_document(path) if path.suffix == '.json' else None
            if path.suffix == '.json' and document is None and named:  # looks like results but won't parse
                warnings.append(f'Local saved evidence could not be read: {folder.name}/{relative}')
            # Keep files named like results or containing result keys, minus training configs and cluster duplicates
            if not (named or document is not None and has_results(document)):
                continue
            if isinstance(document, dict) and {'environment', 'network', 'training'} <= document.keys():
                continue
            if document is not None and document_id(document) in known_documents:
                continue
            evidence.append(dict(path=relative, kind='Saved results' if path.suffix in ('.json', '.csv')
                                 else 'Saved notes or log'))
            suite = (document.get('suite_sha256') or document.get('evaluation_suite_id')
                     if isinstance(document, dict) else None)
            # One score row per metrics block found in the document
            for detail, metrics in evaluation_rows(document):
                scores.append(dict(policy=relative, stage=detail or 'saved test', split='recorded',
                                   phase='Saved local evidence', suite_id=suite or f'{cid}:{relative}',
                                   metrics=metrics))
        if not (runs or evidence):  # nothing new in this folder
            continue
        times = [r['training_seconds'] for r in runs if r['training_seconds'] is not None]
        architectures = sorted({'×'.join(map(str, r['architecture'])) for r in runs if r['architecture']})
        campaigns.append(dict(id=cid, name=folder.name, owner='Local archive', status='local evidence',
                              family='Local tests and runs', revision='see run records', architectures=architectures,
                              stages=[], studies=[], jobs=[], scores=scores, runs=runs, models=[],
                              scheduler_known=False, source_format='local', evidence=evidence, config={},
                              recorded_run_count=len(runs), timed_run_count=len(times),
                              training_seconds=sum(times) if times else None))
    return dict(campaigns=campaigns, warnings=warnings, collected_at=datetime.now(timezone.utc).isoformat())
