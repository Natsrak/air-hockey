import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .app import Dashboard, export_data, render
from .collect import collect
from .model import normalize, load_journal, job_root


class DashboardTests(unittest.TestCase):
    def bundle(self):
        root = '/cluster/corrected_demo_campaign'
        files = {}
        def put(rel, data): files[root + '/' + rel] = json.dumps(data)
        put('campaign.json', {'name': 'demo'})
        put('parents/tasks.json', {'tasks': [{}, {}]})
        put('parents/collected.json', {'target_met': True, 'candidates': []})
        put('parents/export/pool.json', {'selected': [{'id': 'p1', 'checkpoint': '/secret/model.pt',
             'checkpoint_sha256': 'abc', 'validation': {'success_rate': .9}}]})
        put('test/tasks.json', {'tasks': [{}]})
        put('test/test_report.json', {'candidates': [{'id': 'p1', 'validation': {'success_rate': .9}}],
             'test_evaluation': {'candidates': [{'id': 'p1', 'metrics': {'success_rate': .4},
                                                  'validation': {'success_rate': .6}}]}})
        run = 'parents/task_0000/attempt_0000/training/runs/run1/'
        put(run + 'config.json', {'seed': 101, 'network': {'hidden_sizes': [64, 64]}})
        files[root + '/' + run + 'metrics.csv'] = 'environment_steps,success_rate\n20,0.2\n40,0.3\n60,partial'
        return dict(files=files, roots=[root], registrations=[], jobs=[], warnings=[],
                    collected_at='2026-11-17T15:00:00+00:00')

    def test_test_scores_and_selected_models(self):
        c = normalize(self.bundle())['campaigns'][0]
        self.assertEqual([s['metrics']['success_rate'] for s in c['scores'] if s['split'] == 'test'], [.6])
        self.assertEqual(len(c['runs'][0]['rows']), 2)
        self.assertEqual(c['models'][0]['qualification'], 'qualified')
        self.assertEqual(c['architectures'], ['64×64'])

    def test_missing_artifacts_and_scheduler(self):
        b = self.bundle()
        b['files'][b['roots'][0] + '/campaign.json'] = '{'
        b['warnings'] = ['Scheduler unavailable: command missing']
        c = normalize(b)
        self.assertFalse(c['campaigns'][0]['scheduler_known'])
        self.assertTrue(any('Incomplete JSON' in w for w in c['warnings']))

    def test_exact_scheduler_root(self):
        self.assertEqual(job_root({'submit_line':'sbatch script --root=./runs/demo --stage pool',
            'current_working_directory':'/repo'}), '/repo/runs/demo')
        b = self.bundle()
        b['jobs'] = [{'submit_line':'sbatch script --root '+b['roots'][0]+'_other --stage pool'}]
        self.assertEqual(normalize(b)['campaigns'][0]['jobs'], [])

    def test_export_private_paths_and_embedded_script(self):
        data = normalize(self.bundle())
        data['warnings'] = ['missing /Users/person/private/secret.json']
        data['campaigns'][0]['reason'] = '</script><script>bad()</script>'
        scrubbed = json.dumps(export_data(data))
        self.assertNotIn('/Users/person', scrubbed)
        self.assertNotIn('/secret/model.pt', scrubbed)
        html = render(data, True)
        self.assertIn('const OFFLINE=true', html)
        self.assertNotIn('</script><script>bad()', html)
        self.assertNotIn('cdn.plot.ly', html.split('<script>')[0])

    def test_refresh_failure_retains_cache(self):
        import time
        with tempfile.TemporaryDirectory() as tmp:
            d = Dashboard({'ssh_host': 'example.invalid'}, Path(tmp))
            before = d.snapshot
            with patch('subprocess.run', side_effect=OSError('offline')):
                self.assertTrue(d.refresh())
                deadline = time.monotonic() + 5
                while d.progress['running'] and time.monotonic() < deadline: time.sleep(.01)
            self.assertIs(d.snapshot, before)
            self.assertIn('offline', d.progress['error'])

    def test_read_only_allowlist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'campaign.json').write_text('{}')
            (root / 'parents').mkdir()
            (root / 'parents/tasks.json').write_text('{"tasks": []}')
            (root / 'parents/model.pt').write_text('not copied')
            (root / 'parents/source').mkdir()
            (root / 'parents/source/config.json').write_text('{}')
            before = {str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            with patch('subprocess.run', side_effect=FileNotFoundError('squeue')):
                result = collect({'search_directories': [tmp]})
            after = {str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            self.assertEqual(before, after)
            self.assertEqual(len(result['files']), 2)
            self.assertTrue(result['warnings'])

    def test_journal_partial_tail(self):
        import optuna
        from optuna.storages.journal import JournalFileBackend
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'journal.log'
            study = optuna.create_study(storage=optuna.storages.JournalStorage(JournalFileBackend(str(path))), study_name='demo')
            study.optimize(lambda t: t.suggest_float('lr', .01, .1), n_trials=2)
            loaded = load_journal(path.read_text() + '{"partial":', 'sweep/journal.log')
            self.assertEqual(len(loaded[0]['trials']), 2)
            self.assertIn('Optimization history', loaded[0]['figures'])

    def test_reconstructed_array_trials(self):
        b = self.bundle()
        prefix = b['roots'][0] + '/interception-search/'
        b['files'][prefix + 'tasks.json'] = json.dumps({'tasks': [dict(kind='train', trial_index=0,
            search_branch=0, config={'seed':0, 'ppo':{'learning_rate': .001}, 'network':{'hidden_sizes':[64,64]}})]})
        b['files'][prefix + 'task_0000/attempt_0000/result.json'] = json.dumps({'candidates':[{'score':.72}]})
        # A deeper training/result.json is not the task result; lexical last is wrong.
        b['files'][prefix + 'task_0000/attempt_0000/training/result.json'] = json.dumps({'metrics':{'success_rate':.72}})
        c = normalize(b)['campaigns'][0]
        self.assertEqual(c['studies'][0]['trials'][0]['value'], .72)
        self.assertIn('reconstructed', c['studies'][0]['source'])

    def test_scoring_variants_keep_seed_and_test_split(self):
        b = self.bundle()
        b['files'][b['roots'][0] + '/experiment-test/report.json'] = json.dumps({'evaluations': {
            'stress': {'candidates':[{'id':'seed_101','seed':101,'validation':{'win_rate':.2}}]}}})
        score = next(s for s in normalize(b)['campaigns'][0]['scores'] if s.get('variant') == 'stress')
        self.assertEqual((score['split'],score['seed'],score['metrics']['win_rate']), ('test',101,.2))

    def test_retry_counts_only_latest_attempt(self):
        b = self.bundle()
        for attempt,state in [('0000','failed'),('0001','complete')]:
            b['files'][b['roots'][0] + f'/parents/task_0000/attempt_{attempt}/status.json'] = json.dumps({'state':state})
        stage = normalize(b)['campaigns'][0]['stages'][0]
        self.assertEqual((stage['complete'],stage['failed']), (1,0))

    def test_refresh_mutex_and_failed_login(self):
        import threading
        import time
        with tempfile.TemporaryDirectory() as tmp:
            d = Dashboard({'ssh_host':'example.invalid'},Path(tmp))
            event = threading.Event()
            def failure(*args,**kwargs):
                event.wait(2)
                return __import__('subprocess').CompletedProcess([],255,stdout='',stderr='Permission denied')
            with patch('subprocess.run',side_effect=failure):
                self.assertTrue(d.refresh())
                self.assertFalse(d.refresh())
                event.set()
                deadline = time.monotonic()+5
                while d.progress['running'] and time.monotonic()<deadline: time.sleep(.01)
            self.assertIn('Permission denied',d.progress['error'])


if __name__ == '__main__': unittest.main()
