"""Local dashboard. Run: python -m tools.campaign_dashboard.app"""
import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import shlex
import subprocess
import threading
from urllib.parse import urlparse

from decision_making.cluster.cluster_account import NETID_ERROR, default_cache, resolve_target, target_key
from .model import normalize

HERE = Path(__file__).resolve().parent


def atomic(path, value):
    temp = path.with_suffix('.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, allow_nan=False, separators=(',', ':'))
    temp.replace(path)


def collection_time_ns(bundle):
    if bundle.get('collected_at'):
        collected = datetime.fromisoformat(bundle['collected_at'])
        return int(collected.timestamp() * 1_000_000_000)
    return 0


def artifact_index(bundle):
    fingerprints = bundle.get('fingerprints', {})
    return dict(files={path: fingerprints.get(path) for path in bundle.get('files', {})},
                legacy_before_ns=bundle.get('legacy_before_ns', collection_time_ns(bundle)))


def merge_artifacts(previous, delta):
    files = {**previous.get('files', {}), **delta['files']}
    sampling = {path: info for path, info in previous.get('curve_sampling', {}).items()
                if path not in delta['files']}
    sampling.update(delta.get('curve_sampling', {}))
    return dict(delta, files=files, roots=sorted(set(previous.get('roots', ())) | set(delta['roots'])),
                curve_sampling=sampling, fingerprints={**previous.get('fingerprints', {}), **delta.get('fingerprints', {})},
                legacy_before_ns=previous.get('legacy_before_ns', collection_time_ns(previous)))


def export_data(snapshot):
    """Remove machine paths from all strings/keys, including nested configs and figures."""
    import re
    def scrub(x):
        if isinstance(x, dict):
            return {k: scrub(v) for k, v in x.items() if k not in ('checkpoint', 'source', 'config')}
        if isinstance(x, list): return [scrub(v) for v in x]
        if isinstance(x, str):
            return re.sub(r'(?:/[\w.~-]+){2,}[^\s\"\x27<>]*', '[machine path omitted]', x)
        return x
    return scrub(snapshot)


def render(snapshot, offline=False):
    from plotly.offline import get_plotlyjs
    payload = json.dumps(export_data(snapshot) if offline else snapshot, allow_nan=False).replace('<', '\\u003c')
    return (HERE / 'index.html').read_text().replace('/*PLOTLY*/', get_plotlyjs()).replace(
        '/*SNAPSHOT*/null', payload).replace('/*OFFLINE*/false', str(offline).lower())


class Dashboard:
    def __init__(self, config, cache):
        self.config, self.cache = config, cache
        cache.mkdir(parents=True, exist_ok=True)
        self.control = str(cache / f'ssh-{target_key(config["ssh_host"])}') if config else None
        self.lock = threading.Lock()
        self.token = secrets.token_urlsafe(24)
        self.progress = dict(running=False, message='Ready', error=None) if config else dict(
            running=False, message='SSH refresh requires cluster settings', error=NETID_ERROR)
        self.snapshot = json.loads((cache / 'snapshot.json').read_text()) if (cache / 'snapshot.json').exists() else dict(
            schema_version=1, collected_at=None, campaigns=[], warnings=[])

    def refresh(self):
        if self.config is None:
            return False
        if not self.lock.acquire(blocking=False): return False
        self.progress = dict(running=True, message='Reading cluster artifacts over SSH…', error=None)
        def work():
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
                if result.returncode:
                    raise RuntimeError(result.stderr.strip()[-2000:])
                delta = json.loads(result.stdout)
                downloaded = len(delta['files'])
                reused = len(delta.get('fingerprints', {})) - downloaded
                bundle = merge_artifacts(previous, delta)
                self.progress['message'] = 'Preparing studies and learning curves…'
                snapshot = normalize(bundle)
                atomic(cache_file, bundle)
                atomic(self.cache / 'snapshot.json', snapshot)
                self.snapshot = snapshot
                self.progress = dict(running=False, message=f'Refresh complete · {downloaded} downloaded, {reused} reused',
                                     error=None)
            except Exception as e:
                self.progress = dict(running=False, message='Refresh failed; previous snapshot retained', error=str(e))
            finally: self.lock.release()
        threading.Thread(target=work, daemon=True).start()
        return True


def serve(dashboard, port):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, mime='application/json', status=200, filename=None):
            if not isinstance(data, bytes): data = data.encode()
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            if filename: self.send_header('Content-Disposition', 'attachment; filename="' + filename + '"')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers(); self.wfile.write(data)

        def trusted(self):
            return self.headers.get('Host') == '127.0.0.1:' + str(self.server.server_port)

        def do_GET(self):
            if not self.trusted(): return self.reply('Forbidden', 'text/plain', 403)
            route = urlparse(self.path).path
            if route == '/': return self.reply(render(dashboard.snapshot), 'text/html; charset=utf-8')
            if route == '/api/status':
                login = shlex.join(['ssh', '-MNf', '-o', 'ControlMaster=yes', '-o', 'ControlPersist=1h',
                                   '-o', 'ControlPath=' + dashboard.control, dashboard.config['ssh_host']]) if dashboard.config else None
                return self.reply(json.dumps(dict(**dashboard.progress, token=dashboard.token, login_command=login)))
            if route == '/api/snapshot': return self.reply(json.dumps(dashboard.snapshot))
            if route == '/export': return self.reply(render(dashboard.snapshot, True), 'text/html; charset=utf-8', filename='campaign-results.html')
            if route == '/models':
                manifest = [dict(campaign=c['name'], **m) for c in dashboard.snapshot['campaigns'] for m in c.get('models', [])]
                return self.reply(json.dumps(manifest, indent=2), filename='model-download-manifest.json')
            self.reply('Not found', 'text/plain', 404)

        def do_POST(self):
            origin = self.headers.get('Origin')
            expected = 'http://127.0.0.1:' + str(self.server.server_port)
            if not self.trusted() or origin != expected or self.headers.get('X-Dashboard-Token') != dashboard.token:
                return self.reply('Forbidden', 'text/plain', 403)
            if self.path != '/api/refresh': return self.reply('Not found', 'text/plain', 404)
            started = dashboard.refresh()
            self.reply(json.dumps(dict(started=started)), status=202 if started else 409)

        def log_message(self, *_): pass
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Dashboard: http://127.0.0.1:{server.server_port}', flush=True)
    server.serve_forever()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path)
    p.add_argument('--cache', type=Path)
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--import-bundle', type=Path)
    p.add_argument('--export', type=Path)
    p.add_argument('--refresh-once', action='store_true', help='Read SSH once and exit (or export)')
    a = p.parse_args()
    try:
        config = resolve_target(a.config, refresh=not a.export or a.refresh_once)
    except (OSError, ValueError) as error:
        p.error(str(error))
    if a.refresh_once and config is None:
        p.error(NETID_ERROR)
    app = Dashboard(config, (a.cache or default_cache(config)).resolve())
    if a.import_bundle:
        bundle = json.loads(a.import_bundle.read_text())
        app.snapshot = normalize(bundle)
        atomic(app.cache / 'artifacts.json', bundle)
        atomic(app.cache / 'snapshot.json', app.snapshot)
    if a.refresh_once:
        import time
        app.refresh()
        while app.progress['running']: time.sleep(.1)
        if app.progress['error']: raise SystemExit(app.progress['error'])
        print(f"Collected {len(app.snapshot['campaigns'])} campaigns")
    if a.export:
        a.export.write_text(render(app.snapshot, True))
        print(a.export.resolve())
        return
    if a.refresh_once: return
    serve(app, a.port)


if __name__ == '__main__': main()
