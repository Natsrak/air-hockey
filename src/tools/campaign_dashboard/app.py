# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Local dashboard. Run: python -m tools.campaign_dashboard.app"""
import argparse
from datetime import datetime
from functools import lru_cache
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import shlex
import subprocess
import threading
from urllib.parse import urlparse

from decision_making.cluster.cluster_account import NETID_ERROR, default_cache, resolve_target, target_key
from .local_runs import cluster_index, scan_local_runs
from .model import normalize

HERE = Path(__file__).resolve().parent
LOCAL_RUNS = HERE.parents[1] / 'decision_making' / 'runs'


def atomic(path, value):
    """Write compact JSON via a temp file and rename, so readers never see a partial file."""
    temp = path.with_suffix('.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, allow_nan=False, separators=(',', ':'))
    temp.replace(path)


def collection_time_ns(bundle):
    """Return when a bundle was collected, in ns since the epoch (0 if unknown)."""
    if bundle.get('collected_at'):  # older bundles have no timestamp
        collected = datetime.fromisoformat(bundle['collected_at'])
        return int(collected.timestamp() * 1_000_000_000)
    return 0


def artifact_index(bundle):
    """Summarize cached files and fingerprints so the collector sends only changes."""
    fingerprints = bundle.get('fingerprints', {})
    return dict(files={path: fingerprints.get(path) for path in bundle.get('files', {})},
                legacy_before_ns=bundle.get('legacy_before_ns', collection_time_ns(bundle)))


def merge_artifacts(previous, delta):
    """Merge a collector delta into the cached artifact bundle."""
    files = {**previous.get('files', {}), **delta['files']}
    sampling = {path: info for path, info in previous.get('curve_sampling', {}).items()
                if path not in delta['files']}
    sampling.update(delta.get('curve_sampling', {}))
    training = {root: dict(runs) for root, runs in previous.get('training', {}).items()}
    # Merge per-run training records under each root
    for root, runs in delta.get('training', {}).items():
        existing = training.setdefault(root, {})
        for key, run in runs.items():
            # Don't overwrite a timed record with an untimed one
            if run.get('seconds') is not None or key not in existing:
                existing[key] = run
    return dict(delta, files=files, roots=sorted(set(previous.get('roots', ())) | set(delta['roots'])),
                curve_sampling=sampling, training=training,
                fingerprints={**previous.get('fingerprints', {}), **delta.get('fingerprints', {})},
                legacy_before_ns=previous.get('legacy_before_ns', collection_time_ns(previous)))


def export_data(snapshot):
    """Remove machine paths from all strings/keys, including nested configs and figures."""
    import re
    def scrub(x):
        """Recursively drop path-bearing keys and mask absolute paths in strings."""
        # Recurse into dicts and lists; rewrite strings; pass other values through
        if isinstance(x, dict):
            return {k: scrub(v) for k, v in x.items() if k not in ('checkpoint', 'source', 'config')}
        if isinstance(x, list): return [scrub(v) for v in x]
        if isinstance(x, str):
            return re.sub(r'(?:/[\w.~-]+){2,}[^\s\"\x27<>]*', '[machine path omitted]', x)
        return x
    return scrub(snapshot)


def share_summary(snapshot):
    """Build a path-scrubbed, campaign-level summary to share with a teammate."""
    campaigns =[dict(campaign, recorded_run_count=campaign.get('recorded_run_count', len(campaign['runs'])),
                      runs=[], studies=[], jobs=[], models=[])
                 for campaign in snapshot['campaigns']]
    return export_data(dict(schema_version=1, collected_at=snapshot['collected_at'],
                            campaigns=campaigns, warnings=[]))


def with_summaries(snapshot, summaries):
    """Add teammates' shared campaigns that this snapshot doesn't already have."""
    campaigns = {c['id']: c for c in snapshot['campaigns']}
    # Local campaigns win over shared ones with the same ID
    for summary in summaries:
        for campaign in summary['campaigns']:
            campaigns.setdefault(campaign['id'], campaign)
    return dict(snapshot, campaigns=list(campaigns.values()))


def catalog_snapshot(snapshot):
    """Keep list views usable without sending curves and study charts up front."""
    keys = ('id', 'name', 'owner', 'status', 'stage', 'reason', 'stages', 'jobs',
            'scheduler_known', 'revision', 'family', 'architectures', 'scores', 'models',
            'recorded_run_count', 'timed_run_count', 'training_seconds', 'source_format',
            'evidence')
    campaigns = []
    # Copy only list-view fields; details load on demand
    for campaign in snapshot['campaigns']:
        row = {key: campaign[key] for key in keys if key in campaign}
        config = campaign.get('config', {})
        if config.get('workflow', {}).get('type') == 'match-scratch':  # show match observation schema
            row['match_schema'] = config.get('match', {}).get('config', {}).get('observation_schema', 'goal_v1')
        row.update(runs=[], studies=[], detail_required=True, study_count=len(campaign['studies']),
                   recorded_run_count=campaign.get('recorded_run_count', len(campaign['runs'])))
        campaigns.append(row)
    return dict(snapshot, campaigns=campaigns)


@lru_cache(maxsize=1)
def plotly_js():
    """Return the bundled Plotly.js source (cached)."""
    from plotly.offline import get_plotlyjs
    return get_plotlyjs()


def render(snapshot, offline=False):
    """Fill index.html with the snapshot; offline inlines Plotly and scrubs paths."""
    payload = json.dumps(export_data(snapshot) if offline else snapshot, allow_nan=False).replace('<', '\\u003c')
    return (HERE / 'index.html').read_text().replace('/*PLOTLY*/', plotly_js() if offline else '').replace(
        '/*SNAPSHOT*/null', payload).replace('/*OFFLINE*/false', str(offline).lower())


def accepts_gzip(header):
    """Tell whether an Accept-Encoding header allows gzip (q > 0)."""
    # Find the gzip entry and check its q-value
    for item in header.lower().split(','):
        encoding, *params = item.split(';')
        if encoding.strip() == 'gzip':
            try:
                return all(float(value) > 0 for key, _, value in
                           (param.partition('=') for param in params) if key.strip() == 'q')
            except ValueError:
                return False
    return False


class Dashboard:
    def __init__(self, config, cache, summaries=(), local_runs=None):
        """Load the cached cluster snapshot and build the combined snapshot."""
        self.config, self.cache = config, cache
        cache.mkdir(parents=True, exist_ok=True)
        self.control = str(cache / f'ssh-{target_key(config["ssh_host"])}') if config else None
        self.lock = threading.Lock()
        self.token = secrets.token_urlsafe(24)
        self.progress = dict(running=False, message='Ready', error=None) if config else dict(
            running=False, message='SSH refresh requires cluster settings', error=NETID_ERROR)
        self.cluster_snapshot = json.loads((cache / 'snapshot.json').read_text()) if (cache / 'snapshot.json').exists() else dict(
            schema_version=1, collected_at=None, campaigns=[], warnings=[])
        self.summaries = summaries
        self.local_runs = local_runs
        self.update_snapshot()

    def local_index(self):
        """Index cached cluster artifacts, reusing the saved index if unchanged."""
        source = self.cache / 'artifacts.json'
        if not source.exists():  # never refreshed from the cluster
            return {}
        stat = source.stat()
        identity = [stat.st_mtime_ns, stat.st_size]
        path = self.cache / 'cluster-index.json'
        cached = json.loads(path.read_text()) if path.exists() else {}
        if cached.get('identity') == identity:  # artifacts unchanged since last index
            return cached['index']
        index = cluster_index(json.loads(source.read_bytes()))
        atomic(path, dict(identity=identity, index=index))
        return index

    def update_snapshot(self):
        """Combine cluster, local-run and shared-summary campaigns into one snapshot."""
        snapshot = self.cluster_snapshot
        if self.local_runs is not None:  # also scan runs saved on this machine
            local = scan_local_runs(self.local_runs, self.local_index())
            atomic(self.cache / 'local-snapshot.json', local)
            snapshot = dict(snapshot, campaigns=[*snapshot['campaigns'], *local['campaigns']],
                            warnings=[*snapshot['warnings'], *local['warnings']],
                            local_collected_at=local['collected_at'])
        self.snapshot = with_summaries(snapshot, self.summaries)

    def refresh(self):
        """Start a background SSH collection; False if unconfigured or already running."""
        if self.config is None:  # no cluster settings
            return False
        if not self.lock.acquire(blocking=False): return False  # refresh already in progress
        self.progress = dict(running=True, message='Reading cluster artifacts over SSH…', error=None)
        def work():
            """Run collect.py on the cluster over SSH and merge the result."""
            try:
                cache_file = self.cache / 'artifacts.json'
                previous = json.loads(cache_file.read_bytes()) if cache_file.exists() else {}
                command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15']
                # Honor the user's existing SSH connection before requesting another login.
                if Path(self.control).exists(): command += ['-o', 'ControlPath=' + self.control]
                command += [self.config['ssh_host'], 'python3 - ' + shlex.quote(json.dumps(self.config))]
                index = repr(artifact_index(previous))
                script = 'CACHE_INDEX = ' + index + '\n' + (HERE / 'collect.py').read_text()
                result = subprocess.run(command, input=script,
                    text=True, capture_output=True, timeout=240)
                if result.returncode:  # SSH or collector failed
                    raise RuntimeError(result.stderr.strip()[-2000:])
                delta = json.loads(result.stdout)
                downloaded = len(delta['files'])
                reused = len(delta.get('fingerprints', {})) - downloaded
                bundle = merge_artifacts(previous, delta)
                self.progress['message'] = 'Preparing studies and learning curves…'
                snapshot = normalize(bundle)
                atomic(cache_file, bundle)
                atomic(self.cache / 'snapshot.json', snapshot)
                self.cluster_snapshot = snapshot
                self.update_snapshot()
                self.progress = dict(running=False, message=f'Refresh complete · {downloaded} downloaded, {reused} reused',
                                     error=None)
            except Exception as e:
                self.progress = dict(running=False, message='Refresh failed; previous snapshot retained', error=str(e))
            finally: self.lock.release()
        threading.Thread(target=work, daemon=True).start()
        return True


def serve(dashboard, port):
    """Serve the dashboard on 127.0.0.1 until interrupted."""
    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, mime='application/json', status=200, filename=None):
            """Send a response with security headers, gzipping large text bodies."""
            if not isinstance(data, bytes): data = data.encode()  # text to UTF-8
            compressed = accepts_gzip(self.headers.get('Accept-Encoding', '')) and len(data) >= 1024 and (
                mime.startswith('text/') or mime in ('application/json', 'application/javascript'))
            if compressed:  # client accepts gzip and body is worth compressing
                data = gzip.compress(data, compresslevel=4)
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.send_header('Vary', 'Accept-Encoding')
            if compressed:  # label the gzipped body
                self.send_header('Content-Encoding', 'gzip')
            if filename: self.send_header('Content-Disposition', 'attachment; filename="' + filename + '"')  # download
            self.send_header('Content-Length', str(len(data)))
            try:
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                # A reload or closed browser tab can interrupt any response.
                pass

        def trusted(self):
            """Reject requests whose Host isn't this server (DNS-rebinding guard)."""
            return self.headers.get('Host') == '127.0.0.1:' + str(self.server.server_port)

        def do_GET(self):
            """Serve the page, assets, JSON API and downloads."""
            if not self.trusted(): return self.reply('Forbidden', 'text/plain', 403)  # foreign Host
            route = urlparse(self.path).path
            # Route table: each match returns
            if route == '/':
                return self.reply(render(catalog_snapshot(dashboard.snapshot)), 'text/html; charset=utf-8')
            if route == '/assets/plotly.js':
                return self.reply(plotly_js(), 'application/javascript')
            if route == '/api/status':
                login = shlex.join(['ssh', '-MNf', '-o', 'ControlMaster=yes', '-o', 'ControlPersist=1h',
                                   '-o', 'ControlPath=' + dashboard.control, dashboard.config['ssh_host']]) if dashboard.config else None
                return self.reply(json.dumps(dict(**dashboard.progress, token=dashboard.token, login_command=login)))
            if route == '/api/snapshot':
                return self.reply(json.dumps(catalog_snapshot(dashboard.snapshot), separators=(',', ':')))
            if route.startswith('/api/campaign/'):  # full detail for one campaign
                campaign_id = route.removeprefix('/api/campaign/')
                campaign = next((c for c in dashboard.snapshot['campaigns'] if c['id'] == campaign_id), None)
                if campaign is not None:  # unknown IDs fall through to 404
                    return self.reply(json.dumps(campaign, separators=(',', ':')))
            if route == '/export': return self.reply(render(dashboard.snapshot, True), 'text/html; charset=utf-8', filename='campaign-results.html')  # offline HTML
            if route == '/models':  # model download manifest
                manifest = [dict(campaign=c['name'], **m) for c in dashboard.snapshot['campaigns'] for m in c.get('models', [])]
                return self.reply(json.dumps(manifest, indent=2), filename='model-download-manifest.json')
            self.reply('Not found', 'text/plain', 404)

        def do_POST(self):
            """Start a cluster or local refresh, for same-origin requests with the token."""
            origin = self.headers.get('Origin')
            expected = 'http://127.0.0.1:' + str(self.server.server_port)
            # CSRF guard: right Host, same Origin, and the per-session token
            if not self.trusted() or origin != expected or self.headers.get('X-Dashboard-Token') != dashboard.token:
                return self.reply('Forbidden', 'text/plain', 403)
            # Local rescan runs inline, unless a refresh holds the lock
            if self.path == '/api/refresh-local':
                if not dashboard.lock.acquire(blocking=False):
                    return self.reply(json.dumps(dict(started=False)), status=409)
                try:
                    dashboard.update_snapshot()
                finally:
                    dashboard.lock.release()
                return self.reply(json.dumps(dict(started=True)))
            if self.path != '/api/refresh': return self.reply('Not found', 'text/plain', 404)  # only other POST route
            started = dashboard.refresh()
            self.reply(json.dumps(dict(started=started)), status=202 if started else 409)

        # Silence the default per-request access log
        def log_message(self, *_): pass
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Dashboard: http://127.0.0.1:{server.server_port}', flush=True)
    server.serve_forever()


def main():
    """Parse options, then refresh, import, export or serve the dashboard."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path)
    p.add_argument('--cache', type=Path)
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--import-bundle', type=Path)
    p.add_argument('--export', type=Path)
    p.add_argument('--share-summary', type=Path, help='Export a path-scrubbed results summary for a teammate')
    p.add_argument('--include-summary', type=Path, action='append', default=[],
                   help='Include a teammate’s shared results summary')
    p.add_argument('--refresh-once', action='store_true', help='Read SSH once and exit (or export)')
    p.add_argument('--refresh-local', action='store_true', help='Index saved local runs and exit without SSH')
    p.add_argument('--local-runs', type=Path, default=LOCAL_RUNS)
    a = p.parse_args()
    try:
        config = resolve_target(a.config, refresh=a.refresh_once or not (a.export or a.share_summary or a.refresh_local))
        summaries = [json.loads(path.read_text()) for path in a.include_summary]
        # Shared summaries must be schema-1 dashboard exports
        if any(not isinstance(summary, dict) or summary.get('schema_version') != 1
               or not isinstance(summary.get('campaigns'), list)
               for summary in summaries):
            raise ValueError('Expected a dashboard summary with schema version 1.')
    except (OSError, ValueError) as error:
        p.error(str(error))
    if a.refresh_once and config is None:  # SSH refresh needs cluster settings
        p.error(NETID_ERROR)
    app = Dashboard(config, (a.cache or default_cache(config)).resolve(), summaries, a.local_runs.resolve())
    # Load a bundle collected elsewhere instead of over SSH
    if a.import_bundle:
        bundle = json.loads(a.import_bundle.read_text())
        snapshot = normalize(bundle)
        atomic(app.cache / 'artifacts.json', bundle)
        atomic(app.cache / 'snapshot.json', snapshot)
        app.cluster_snapshot = snapshot
        app.update_snapshot()
    # One-shot SSH refresh: wait for the background collection
    if a.refresh_once:
        import time
        app.refresh()
        while app.progress['running']: time.sleep(.1)  # wait for the worker thread
        if app.progress['error']: raise SystemExit(app.progress['error'])  # report failure
        print(f"Collected {len(app.snapshot['campaigns'])} campaigns")
    if a.share_summary:  # write the teammate summary
        atomic(a.share_summary, share_summary(app.snapshot))
        print(a.share_summary.resolve())
    if a.export:  # write offline HTML and stop
        a.export.write_text(render(app.snapshot, True))
        print(a.export.resolve())
        return
    if a.refresh_local:  # report what the local scan found
        local = [campaign for campaign in app.snapshot['campaigns'] if campaign.get('source_format') == 'local']
        print(f'Indexed {len(local)} local collections and {sum(c["recorded_run_count"] for c in local)} training runs')
    if a.refresh_once or a.share_summary or a.refresh_local: return  # batch modes don't serve
    serve(app, a.port)


if __name__ == '__main__': main()  # run as a script
