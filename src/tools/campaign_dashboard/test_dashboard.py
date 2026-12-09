# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .app import (Dashboard, artifact_index, catalog_snapshot, export_data, merge_artifacts,
                  render, share_summary, with_summaries)
from .collect import collect
from .local_runs import cluster_index, scan_local_runs
from .model import normalize, load_journal, job_root, training_runtime


class DashboardTests(unittest.TestCase):
    def test_overview_retains_counts_and_results_without_plot_data(self):
        campaign = dict(id='sample', name='Sample', runs=[{'rows': [{'elapsed_seconds': 3}]}],
                        studies=[{'figures': {'test': 'only in detail'}}],
                        models=[], scores=[{'metrics': {'success_rate': .5}}],
                        config={'workflow': {'type': 'match-scratch'}})
        listing, = catalog_snapshot({'campaigns': [campaign]})['campaigns']
        self.assertEqual((listing['recorded_run_count'], listing['study_count']), (1, 1))
        self.assertEqual((listing['runs'], listing['studies']), ([], []))
        self.assertEqual(listing['scores'], campaign['scores'])
        self.assertEqual(listing['match_schema'], 'goal_v1')
        self.assertTrue(listing['detail_required'])
        self.assertIn('only in detail', render({'campaigns': [campaign]}, offline=True))

    def test_local_runs_keep_unique_tests_and_exclude_tracked_cluster_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = 'train\t123\n'
            cached_report = '{"status":"complete","goals_scored":4}'
            indexed = cluster_index({'files': {
                '/scratch/campaign/run/jobs.tsv': ledger,
                '/scratch/campaign/run/report.json': cached_report,
                '/scratch/campaign/run/runs/cluster_run/metrics.csv': 'environment_steps\n5\n',
            }})
            mixed = root / 'mixed'
            mixed.mkdir()
            (mixed / 'jobs.tsv').write_text(ledger)
            (mixed / 'report.json').write_text(cached_report)
            (mixed / 'local_smoke.json').write_text('{"metrics":{"success_rate":0.8}}')
            for name in ('cluster_run', 'local_run'):
                folder = mixed / name
                folder.mkdir()
                (folder / 'metrics.csv').write_text('environment_steps,elapsed_seconds\n5,15\n')
            setup = root / 'setup'
            setup.mkdir()
            (setup / 'interception_smoke.json').write_text(
                '{"environment":"interception_2d","training":{"evaluation_episodes":4},"network":{}}')
            copied = root / 'separate_copy'
            copied.mkdir()
            (copied / 'report.json').write_text('{ "goals_scored" : 4, "status" : "complete" }')
            local = scan_local_runs(root, indexed)
            campaign, = local['campaigns']
            self.assertEqual(campaign['name'], 'mixed')
            self.assertEqual(campaign['recorded_run_count'], 1)
            self.assertEqual(campaign['training_seconds'], 15)
            self.assertEqual(campaign['scores'][0]['metrics'], {'success_rate': .8})
            self.assertEqual({e['path'] for e in campaign['evidence']},
                             {'local_smoke.json', 'local_run/metrics.csv'})
            dashboard = Dashboard(None, root / 'cache', local_runs=root)
            self.assertTrue(any(c['name'] == 'mixed' for c in dashboard.snapshot['campaigns']))

    def test_training_runtime_counts_sessions_and_uses_the_final_summary(self):
        samples = [dict(elapsed_seconds=value) for value in (0, 20, 45, 7, 10, 12)]
        self.assertEqual(training_runtime(samples, {'elapsed_seconds': 16}), 61)
        self.assertIsNone(training_runtime([], {}))

    def test_configuration_copies_and_logged_runs_are_distinguished(self):
        configured = '/scratch/templates/A'
        actual = '/scratch/scoring/A'
        bundle = dict(roots=[configured, actual], collected_at=None, files={
            configured + '/campaign.json': '{}',
            actual + '/campaign.json': '{}',
            actual + '/train/policy/metrics.csv': 'environment_steps,elapsed_seconds\n10,20\n20,40\n',
            actual + '/train/policy/summary.json': '{"elapsed_seconds": 42}',
        })
        campaigns = {row['name']: row for row in normalize(bundle)['campaigns']}
        self.assertEqual(campaigns['templates / A']['status'], 'configuration only')
        self.assertEqual(campaigns['scoring / A']['recorded_run_count'], 1)
        self.assertEqual(campaigns['scoring / A']['training_seconds'], 42)

    def test_standalone_accounting_counts_written_policies_and_excludes_skips(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            (root / 'confirm').mkdir(parents=True)
            (root / 'jobs.tsv').write_text('train\t123\nfinal\t124\n')
            (root / 'manifest.json').write_text('{"spec": {}}')
            (root / 'confirm/000.json').write_text('{"steps": 262144}')
            (root / 'confirm/001.json').write_text('{"skipped": true}')

            def scheduler(args, **kwargs):
                from subprocess import CompletedProcess
                payload = '{"jobs":[]}' if args[0] == 'squeue' else '123_0|COMPLETED|120\n123_1|COMPLETED|60\n'
                return CompletedProcess(args, 0, stdout=payload)

            with patch('tools.campaign_dashboard.collect.subprocess.run', side_effect=scheduler):
                bundle = collect(dict(search_directories=[str(root)]))
            campaign, = normalize(bundle)['campaigns']
            self.assertEqual((campaign['recorded_run_count'], campaign['timed_run_count'],
                              campaign['training_seconds']), (1, 1, 120))

    def test_standalone_collects_all_candidates_and_merges_teammate_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / 'full-rail' / 'run'
            run.mkdir(parents=True)
            (run / 'jobs.tsv').write_text('final\t123\n')
            (run / 'manifest.json').write_text(json.dumps(dict(spec=dict(code='abcdef012345678'))))
            base = dict(parent='task533', label='frozen', goals=40, conceded=80, live_rallies=600)
            candidate = dict(base, label='fine_tuned', seed=524000, goals=45, conceded=78,
                             goal_differential=-33, checkpoint='/private/run/model.pt', sha256='hash',
                             bank=dict(concession_rate=.1, conceded=10, count=100))
            (run / 'report.json').write_text(json.dumps(dict(
                frozen={'task533': base}, candidates=[candidate], ranking=[])))
            teammate = root / 'self-play' / 'results'
            teammate.mkdir(parents=True)
            (teammate / 'manifest.json').write_text(json.dumps(
                dict(learner=133, parent_sha256={'133': 'hash'}, tasks=[{}])))
            (teammate / 'ranking.json').write_text(json.dumps(dict(
                baseline=dict(label='original', goal_difference=.12),
                candidates=[dict(label='task-0', goal_difference=.16)])))
            with patch('tools.campaign_dashboard.collect.subprocess.run') as scheduler:
                scheduler.return_value.returncode = 0
                scheduler.return_value.stdout = '{"jobs":[]}'
                bundle = collect(dict(search_directories=[tmp]))
            snapshot = normalize(bundle)
            indexed = {row['name']: row for row in snapshot['campaigns']}
            own = indexed['full-rail']
            self.assertEqual(len(own['scores']), 2)
            self.assertEqual(own['scores'][1]['metrics']['goal_differential'], -33)
            self.assertEqual(own['scores'][1]['metrics']['bank_concessions'], 10)
            self.assertEqual(own['models'][0]['checkpoint'], '/private/run/model.pt')
            self.assertEqual(indexed['self-play']['scores'][1]['metrics']['goal_difference_per_100'], 16)
            shared = share_summary(snapshot)
            self.assertNotIn('/private', json.dumps(shared))
            merged = with_summaries(dict(snapshot, campaigns=[own]), [shared, shared])
            self.assertEqual(len(merged['campaigns']), 2)

    def test_patricks_campaign_exposes_crawl_speed_and_frozen_winner(self):
        from .model import paired_patricks_suite

        bundle = self.bundle()
        root = bundle['roots'][0]
        config = dict(workflow=dict(type='patricks-env', stages=['validation', 'test']),
                      code_fingerprint='frozen', parents=[dict(hidden_sizes=[32, 32])])
        bundle['files'][root + '/campaign.json'] = json.dumps(config)
        candidate = dict(id='return-confirm:1', condition='enforced / scratch', seed=601,
                         qualified=True, qualification_failures=[],
                         validation=dict(feasible_return_rate=.81, by_shot={
                             'crawl_low': {'feasible_return_rate': .74, 'mean_incoming_speed': .14}}))
        for stage in ('validation', 'test'):
            bundle['files'][f'{root}/{stage}/collected.json'] = json.dumps(dict(
                candidates=[candidate], winner=candidate['id'], paired_suite_id=stage))
        bundle['files'].pop(root + '/test/test_report.json', None)
        campaign = normalize(bundle)['campaigns'][0]
        self.assertEqual(campaign['family'], 'patricks_env')
        self.assertEqual(campaign['comparison_results']['frozen_winner'], candidate['id'])
        test, = [row for row in campaign['scores'] if row['split'] == 'test']
        self.assertEqual(test['metrics']['crawl_low_feasible_return_rate'], .74)
        self.assertEqual(test['metrics']['crawl_low_mean_incoming_speed'], .14)
        context = dict(environment_kwargs=dict(defense_mode='learned'),
                       schedule=[dict(seed=100, feed='crawl_direct')])
        learned = paired_patricks_suite(config, context)
        context['environment_kwargs']['defense_mode'] = 'enforced'
        self.assertEqual(paired_patricks_suite(config, context), learned)
        context['schedule'][0]['seed'] = 101
        self.assertNotEqual(paired_patricks_suite(config, context), learned)

    def test_back_wall_campaign_exposes_held_out_and_paired_results(self):
        bundle = self.bundle()
        root = bundle['roots'][0]
        bundle['files'][root + '/campaign.json'] = json.dumps(dict(
            workflow=dict(type='return-back-wall', stages=['validation', 'test']),
            parents=[dict(hidden_sizes=[32, 32])]))
        candidate = dict(id='return-confirm:1', condition='transfer', seed=20261123,
                         checkpoint=root + '/latest.pt', checkpoint_sha256='test-hash',
                         metrics={'mean_return': 3.}, validation={'opponent_back_wall_rate': .2})
        pair = dict(pair_id='xy_i05_seed202', mean_difference={'mean_return': .1})
        bundle['files'][root + '/validation/collected.json'] = json.dumps(dict(
            candidates=[candidate], paired_transfer_minus_scratch=[pair]))
        bundle['files'][root + '/test/collected.json'] = json.dumps(dict(candidates=[candidate]))
        bundle['files'].pop(root + '/test/test_report.json', None)
        campaign = normalize(bundle)['campaigns'][0]
        self.assertEqual(campaign['family'], 'return')
        self.assertIn('32×32', campaign['architectures'])
        self.assertEqual(campaign['comparison_results']['paired_transfer_minus_scratch'], [pair])
        held_out = [row for row in campaign['scores'] if row['stage'] == 'test']
        self.assertEqual([row['split'] for row in held_out], ['test'])
        self.assertEqual(held_out[0]['metrics'], {'opponent_back_wall_rate': .2})
        self.assertIn('test-hash', [model['sha256'] for model in campaign['models']])

    def test_scratch_match_rankings_and_qualification_are_visible(self):
        bundle = self.bundle()
        root = bundle['roots'][0]
        bundle['files'][root + '/campaign.json'] = json.dumps(dict(
            workflow=dict(type='match-scratch', stages=['match-pool', 'match-test'])))
        bundle['files'][root + '/match-pool/tasks.json'] = json.dumps(dict(tasks=[{}]))
        ranking = [dict(recipe_id='r00', seeds=[401, 402, 403], mean_metrics=dict(success_rate=0.))]
        bundle['files'][root + '/match-pool/collected.json'] = json.dumps(dict(
            ranking=ranking, execution_complete=True, qualification_status='not assessed'))
        campaign = normalize(bundle)['campaigns'][0]
        self.assertEqual(campaign['search_rankings']['match-pool'], ranking)
        stage = next(s for s in campaign['stages'] if s['name'] == 'match-pool')
        self.assertIsNone(stage['target_met'])
        self.assertEqual(stage['qualification_status'], 'not assessed')

    def test_interface_grouping_leaves_other_report_formats_unchanged(self):
        from .model import verified_candidate_suite
        self.assertIsNone(verified_candidate_suite({}, {'evaluations': {'variant': {}}}, {}))
        self.assertIsNone(verified_candidate_suite(
            {'comparison_contract': {'kind': 'action-interface'}},
            {'evaluations': {'variant': {}}}, {}))

    def test_resweep_collection_bounds_curves_and_reads_large_manifests(self):
        import csv,io
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'campaign.json').write_text(json.dumps({'workflow':{'search':{'version':1}}}))
            bulk={'candidates':[],'padding':'x'*6000000}
            (root/'collected.json').write_text(json.dumps(bulk))
            stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=['environment_steps','success_rate','raw_std_min','actor_loss'])
            writer.writeheader()
            for i in range(1001):writer.writerow(dict(environment_steps=i,success_rate=.5 if i%100==0 else '',raw_std_min=.1,actor_loss=.2))
            source=stream.getvalue();(root/'metrics.csv').write_text(source)
            with patch('tools.campaign_dashboard.collect.subprocess.run') as scheduler:
                scheduler.return_value.returncode=0;scheduler.return_value.stdout='{"jobs":[]}'
                result=collect(dict(search_directories=[str(root)]))
            rows=list(csv.DictReader(io.StringIO(result['files'][str(root/'metrics.csv')])))
            self.assertLessEqual(len(rows),75)
            self.assertEqual([int(r['environment_steps']) for r in rows if r['success_rate']],list(range(0,1001,100)))
            self.assertEqual((rows[0]['environment_steps'],rows[-1]['environment_steps']),('0','1000'))
            self.assertEqual(rows[-1]['actor_loss'], '0.2')
            self.assertEqual(result['curve_sampling'][str(root/'metrics.csv')]['source_rows'],1001)
            self.assertEqual((root/'metrics.csv').read_bytes(),source.encode())
            self.assertEqual(json.loads(result['files'][str(root/'collected.json')]),bulk)
            self.assertFalse(result['warnings'])

    def test_incremental_collection_reuses_legacy_cache_and_merges_new_curves(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            old = base / 'previous/decision_making/runs/original'
            root = base / 'group/followup/decision_making/runs/extended'
            old.mkdir(parents=True)
            (old / 'campaign.json').write_text('{}')
            (old / 'report.json').write_text('{"previous": true}')
            config = {'search_directories': [tmp]}
            with patch('tools.campaign_dashboard.collect.subprocess.run') as scheduler:
                scheduler.return_value.returncode = 0
                scheduler.return_value.stdout = '{"jobs":[]}'
                cached = collect(config)
                cached.pop('fingerprints')  # Read caches created before incremental refresh.
                run = root / 'extension/task_0000/attempt_0000/training/runs/continued'
                run.mkdir(parents=True)
                (root / 'campaign.json').write_text('{"workflow":{"type":"extension"}}')
                (root / 'extension/tasks.json').write_text(json.dumps({'tasks': [{}], 'padding': 'x'*5_000_001}))
                (root / 'extension/collected.json').write_text('{"candidates":[]}')
                curve = run / 'metrics.csv'
                curve.write_text('environment_steps,mean_return,mean_episode_return,actor_loss,critic_loss\n'
                                 '1000001,0.4,0.2,0.1,0.3\n')
                delta = collect(config, artifact_index(cached))
                self.assertFalse(delta['warnings'])
                self.assertNotIn(str(old / 'report.json'), delta['files'])
                self.assertIn(str(old / 'report.json'), delta['fingerprints'])
                merged = merge_artifacts(cached, delta)
                campaign = next(c for c in normalize(merged)['campaigns'] if c['name'] == 'extended')
                self.assertEqual(campaign['status'], 'complete')
                self.assertEqual(campaign['runs'][0]['rows'][0], dict(environment_steps=1000001,
                    mean_return=.4, mean_episode_return=.2, actor_loss=.1, critic_loss=.3))
                self.assertFalse(collect(config, artifact_index(merged))['files'])
                curve.write_text(curve.read_text() + '1000002,0.5,0.1,0.1,0.2\n')
                (old / 'report.json').write_text('{')
                delta = collect(config, artifact_index(merged))
                self.assertEqual(set(delta['files']), {str(curve)})
                key = str(old / 'report.json')
                self.assertEqual(merge_artifacts(merged, delta)['files'][key], cached['files'][key])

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

    def test_standalone_history_is_read_only_and_keeps_suites_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            root=base/'revision/decision_making/runs/feasible_history'
            root.mkdir(parents=True)
            config=dict(environment='interception_2d',interface_version=5,
                environment_kwargs=dict(rejection_penalty_per_second=0.),
                training=dict(evaluation_seed_start=100,evaluation_episodes=100),network=dict(hidden_sizes=[128]*4))
            task=dict(stage='interception',condition='C',seed=101,config=config)
            (root/'experiment.json').write_text(json.dumps(dict(tasks=[task],suites=dict(validation=dict(seed_start=200,episodes=300)))))
            folder=root/'interception/C_seed101';folder.mkdir(parents=True)
            result=dict(task=task,status='completed',qualified=False,ppo_transitions=1000000,
                metrics=dict(success_rate=.33,command_rejection_rate=.99),
                reused_result_sha256='old-result',checkpoint='/old/actor.pt',checkpoint_sha256='saved-hash')
            (folder/'result.json').write_text(json.dumps(result))
            supervision=folder/'supervised';supervision.mkdir()
            (supervision/'supervised.json').write_text(json.dumps(dict(clone=dict(metrics=dict(success_rate=.93,rejection_rate=.02),episodes=[dict(seed=9,options={'scenario':'possession'})]))))
            run=folder/'runs/run';run.mkdir(parents=True)
            (run/'config.json').write_text(json.dumps(config))
            (run/'metrics.csv').write_text('environment_steps,success_rate,command_rejection_rate\n0,.93,.02\n2048,.33,.99\n')
            diagnostic=root/'startup_smoke';diagnostic.mkdir()
            (diagnostic/'metrics.csv').write_text('environment_steps,success_rate\n16,1.0\n')
            before={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            with patch('tools.campaign_dashboard.collect.subprocess.run') as scheduler:
                scheduler.return_value.returncode=0;scheduler.return_value.stdout='{"jobs":[]}'
                snapshot=normalize(collect(dict(search_directories=[str(base)])))
            viewed=snapshot['campaigns'][0]
            self.assertEqual(viewed['source_format'],'legacy_experiment')
            self.assertEqual(viewed['reused_results'],1)
            self.assertEqual(viewed['newly_trained_steps'],0)
            self.assertEqual(viewed['status'],'blocked')
            self.assertEqual(len(viewed['scores']),2)
            self.assertNotEqual(viewed['scores'][0]['suite_id'],viewed['scores'][1]['suite_id'])
            self.assertEqual(len(viewed['runs']),1)
            self.assertEqual(viewed['runs'][0]['rows'][0]['environment_steps'],2048)
            self.assertEqual(before,{str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()})
            self.assertEqual(scheduler.call_args.args[0][0],'squeue')

    def test_discovery_includes_prepared_campaign_but_not_experiment_indexes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            prepared=base/'penalty_sweeps/rejection_penalty_01/decision_making/runs/prepared';prepared.mkdir(parents=True)
            (prepared/'campaign.json').write_text('{"workflow":{"type":"fixed-comparison","stages":[]}}')
            index=base/'revision/decision_making/runs/group';index.mkdir(parents=True)
            (index/'experiment.json').write_text('{"roots":["another/campaign"]}')
            with patch('tools.campaign_dashboard.collect.subprocess.run') as scheduler:
                scheduler.return_value.returncode=0;scheduler.return_value.stdout='{"jobs":[]}'
                bundle=collect(dict(search_directories=[str(base)]))
            self.assertEqual(bundle['roots'],[str(prepared)])



if __name__ == '__main__': unittest.main()
