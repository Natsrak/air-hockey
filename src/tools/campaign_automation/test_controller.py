# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Controller behavior tests; no Slurm commands or email are sent."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('controller', Path(__file__).with_name('controller.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class ControllerTests(unittest.TestCase):
    def test_patricks_callback_uses_eight_cpus(self):
        self.c.config['controller_cpus'] = 8
        m.Controller.callback(self.c, [], [])
        args = self.submit.call_args.args[0]
        self.assertIn('--cpus-per-task=8', args)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)
        self.repo = self.home / 'repo'
        self.root = self.repo / 'runs' / 'example'
        self.root.mkdir(parents=True)
        self.directory = self.home / 'state' / 'example'
        self.directory.mkdir(parents=True)
        self.frozen = dict(code_fingerprint=m.fingerprint(self.repo), slurm={'partition': 'test'})
        m.write(self.root / 'campaign.json', self.frozen)
        m.write(self.directory / 'config.json', dict(name='example', repo=str(self.repo),
            root=str(self.root), email='test@example.com', partition='test',
            campaign_sha256=m.hashlib.sha256((self.root / 'campaign.json').read_bytes()).hexdigest()))
        self.c = m.Controller(self.directory)
        self.jobs = []
        self.queue = patch.object(m, 'queue', side_effect=lambda: self.jobs).start()
        self.addCleanup(patch.stopall)
        self.callback = patch.object(self.c, 'callback').start()
        self.notify = patch.object(self.c, 'notify').start()
        self.submit = patch.object(self.c, 'submit', return_value='123').start()
        self.commands = []
        patch.object(self.c, 'campaign', side_effect=self.campaign).start()

    def campaign(self, command, stage):
        self.commands.append((command, stage))
        if command == 'collect':
            m.write(self.root / stage / 'collected.json', {})
            return '{}'
        self.manifest(stage, ['pending', 'pending'])
        return f'sbatch -p test --cpus-per-task=8 --array=0-1 decision_making/cluster/campaign.sbatch --root {self.root} --stage {stage}\n'

    def manifest(self, stage, states):
        directory = self.root / stage
        directory.mkdir(exist_ok=True)
        m.write(directory / 'tasks.json', {'tasks': [{} for _ in states]})
        for i, state in enumerate(states):
            if state != 'pending':
                attempt = directory / f'task_{i:04d}' / 'attempt_0000'
                attempt.mkdir(parents=True)
                m.write(attempt / 'status.json', {'state': state})

    def collected(self, stage, **extra):
        (self.root / stage).mkdir(exist_ok=True)
        m.write(self.root / stage / 'collected.json', extra)

    def test_action_comparison_probes_before_applying_qualification(self):
        stages=['interception-confirm','interception-evaluation','return-confirm','validation','match-probe']
        self.frozen['workflow']=dict(type='fixed-comparison',comparison_kind='action-interface',stages=stages)
        m.write(self.root/'campaign.json',self.frozen)
        self.c.config['campaign_sha256']=m.hashlib.sha256((self.root/'campaign.json').read_bytes()).hexdigest()
        for stage in stages[:-1]:
            self.collected(stage,target_met=True,execution_complete=True,
                qualification_status='recorded; apply after match probe',
                candidates=[dict(experimental_eligible=False)])
        self.c.tick()
        self.assertEqual(self.commands,[('prepare','match-probe')])
        self.collected('match-probe',target_met=False,execution_complete=True)
        self.c.state['mode']='active'
        with self.assertRaisesRegex(RuntimeError,'qualification target unmet'):
            self.c.tick()
        self.assertEqual(self.c.state['mode'],'blocked')

    def test_resweep_refits_after_tuning_then_probes_without_a_performance_gate(self):
        stages=['interception-search','interception-evaluation','return-search','selection',
                'interception-confirm','parents','return-confirm','validation','match-probe']
        self.frozen['workflow']=dict(type='fixed-comparison',comparison_kind='action-interface',
                                    search={'version':1},stages=stages)
        m.write(self.root/'campaign.json',self.frozen)
        self.c.config['campaign_sha256']=m.hashlib.sha256((self.root/'campaign.json').read_bytes()).hexdigest()
        for stage in stages[:4]:self.collected(stage,target_met=True,execution_complete=True)
        self.c.tick()
        self.assertEqual(self.commands,[('prepare','interception-confirm')])

    def test_starts_next_stage_with_slurm_options_before_script(self):
        self.collected('pilot')
        self.c.tick()
        self.assertEqual(self.commands, [('prepare', 'interception-search')])
        argv, kind, stage = self.submit.call_args.args
        self.assertLess(argv.index('--export=ALL'), argv.index('decision_making/cluster/campaign.sbatch'))
        self.assertIn('--cpus-per-task=8', argv)
        self.callback.assert_called_once_with(['123'], [])

    def test_unthrottled_arrays_override_only_the_array_concurrency(self):
        self.collected('pilot')
        self.c.config['unthrottled_arrays'] = True
        self.c.campaign.side_effect = lambda *args: (
            'sbatch --cpus-per-task=8 --array=0-17%4 decision_making/cluster/campaign.sbatch')
        self.c.tick()
        argv, kind, stage = self.submit.call_args.args
        self.assertIn('--array=0-17', argv)
        self.assertNotIn('--array=0-17%4', argv)
        self.assertIn('--cpus-per-task=8', argv)

    def test_slurm_default_time_keeps_cpu_count_and_array_size(self):
        self.collected('pilot')
        self.c.config['use_slurm_default_time'] = True
        self.c.campaign.side_effect = lambda *args: (
            'sbatch --cpus-per-task=8 --time=08:00:00 --array=0-17 decision_making/cluster/campaign.sbatch')
        self.c.tick()
        argv, _, _ = self.submit.call_args.args
        self.assertNotIn('--time=08:00:00', argv)
        self.assertIn('--cpus-per-task=8', argv)
        self.assertIn('--array=0-17', argv)

    def test_adopts_partial_active_array_without_resubmission(self):
        self.manifest('pilot', ['complete', 'running'])
        self.jobs = [dict(job_id=124, array_job_id={'set': True, 'number': 123},
            command=str(self.repo / 'decision_making/cluster/campaign.sbatch'),
            current_working_directory=str(self.repo),
            submit_line=f'sbatch campaign.sbatch --root {self.root} --stage pilot')]
        self.c.tick()
        self.assertEqual(self.c.state['submissions'][0]['job_id'], '123')
        self.submit.assert_not_called()
        self.callback.assert_called_once_with(['123'], self.jobs)

    def test_collection_then_next_stage(self):
        self.manifest('pilot', ['complete', 'complete'])
        self.c.tick()
        self.assertEqual(self.commands, [('collect', 'pilot'), ('prepare', 'interception-search')])

    def test_late_dependency_can_wait_after_independent_training(self):
        upstream = self.home / 'upstream'
        upstream.mkdir()
        config = upstream / 'campaign.json'
        m.write(config, {})
        dependency = dict(root=str(upstream), stages=['test'],
                          campaign_sha256=m.hashlib.sha256(config.read_bytes()).hexdigest())
        self.frozen['workflow'] = dict(stages=['return-confirm', 'comparison'],
                                      stage_dependencies={'comparison': dependency})
        m.write(self.root / 'campaign.json', self.frozen)
        self.c.config['campaign_sha256'] = m.hashlib.sha256((self.root / 'campaign.json').read_bytes()).hexdigest()
        self.c.advance()
        self.assertEqual(self.commands, [('prepare', 'return-confirm')])
        self.collected('return-confirm')
        self.c.advance()
        self.assertEqual(self.commands, [('prepare', 'return-confirm')])
        self.callback.assert_called_with([], [], delay=True)
        (upstream / 'test').mkdir()
        m.write(upstream / 'test/collected.json', {})
        self.c.advance()
        self.assertEqual(self.commands[-1], ('prepare', 'comparison'))

    def test_failed_or_disappeared_tasks_stop(self):
        for states in (['complete', 'failed'], ['complete', 'pending'], ['running', 'pending']):
            with self.subTest(states=states), tempfile.TemporaryDirectory() as alternate:
                old = self.root
                self.root = Path(alternate)
                m.write(self.root / 'campaign.json', self.frozen)
                self.c.config['root'] = str(self.root)
                self.c.state['mode'] = 'active'
                self.manifest('pilot', states)
                with self.assertRaisesRegex(RuntimeError, 'no active Slurm jobs'):
                    self.c.tick()
                self.assertEqual(self.c.state['mode'], 'blocked')
                self.root = old
        self.submit.assert_not_called()

    def test_previously_submitted_pending_tasks_are_not_retried(self):
        self.manifest('pilot', ['pending', 'pending'])
        self.c.state['submissions'].append(dict(stage='pilot', status='submitted', job_id='99'))
        with self.assertRaisesRegex(RuntimeError, 'no automatic retry'):
            self.c.tick()
        self.submit.assert_not_called()

    def test_uncertain_submission_stops_after_restart(self):
        self.c.state['submissions'].append(dict(stage='pilot', status='uncertain', token='lost'))
        self.c.save('intent')
        recovered = m.Controller(self.directory)
        with patch.object(recovered, 'notify'), self.assertRaisesRegex(RuntimeError, 'Uncertain submission'):
            recovered.tick()
        self.submit.assert_not_called()

    def test_qualification_failure_stops(self):
        self.collected('pilot', target_met=False)
        with self.assertRaisesRegex(RuntimeError, 'qualification target unmet'):
            self.c.tick()
        self.submit.assert_not_called()

    def test_changed_fingerprint_stops(self):
        folder = self.repo / 'decision_making' / 'rl'
        folder.mkdir(parents=True)
        (folder / 'changed.py').write_text('changed = True\n')
        with self.assertRaisesRegex(RuntimeError, 'fingerprint changed'):
            self.c.tick()
        self.submit.assert_not_called()

    def test_changed_configuration_stops(self):
        m.write(self.root / 'campaign.json', dict(self.frozen, pilot_steps=100))
        with self.assertRaisesRegex(RuntimeError, 'configuration changed'):
            self.c.tick()

    def test_paused_and_blocked_do_not_advance(self):
        for mode in ('paused', 'blocked', 'complete'):
            self.c.state['mode'] = mode
            self.c.tick()
        self.submit.assert_not_called()
        self.queue.assert_not_called()

    def test_final_completion_notifies_once(self):
        for stage in m.STAGES:
            self.collected(stage)
        self.c.tick()
        self.c.tick()
        self.assertEqual(self.c.state['mode'], 'complete')
        self.notify.assert_called_once()

    def test_match_enabled_continues_past_return_test(self):
        self.frozen['match'] = {}
        # Actual match configuration is nonempty, as in frozen campaigns.
        self.frozen['match']['enabled'] = True
        m.write(self.root / 'campaign.json', self.frozen)
        self.c.config['campaign_sha256'] = m.hashlib.sha256((self.root / 'campaign.json').read_bytes()).hexdigest()
        for stage in m.STAGES:
            self.collected(stage)
        self.c.tick()
        self.assertEqual(self.commands, [('prepare', 'match-pilot')])

    def test_scratch_match_research_advances_without_qualification(self):
        self.frozen['workflow'] = dict(type='match-scratch', stages=m.MATCH)
        m.write(self.root / 'campaign.json', self.frozen)
        self.c.config['campaign_sha256'] = m.hashlib.sha256((self.root / 'campaign.json').read_bytes()).hexdigest()
        for stage in m.MATCH[:-1]:
            self.collected(stage, execution_complete=True, qualification_status='not assessed', research_only=True)
        self.c.tick()
        self.assertEqual(self.commands, [('prepare', 'match-test')])

    def test_submit_persists_intent_before_scheduler_and_id_after(self):
        def scheduler(argv, **kwargs):
            state = m.read(self.directory / 'state.json')
            self.assertEqual(state['submissions'][-1]['status'], 'uncertain')
            return '4321;cluster\n'
        with patch.object(m, 'run', side_effect=scheduler):
            result = m.Controller.submit(self.c, ['--wrap', 'true'], 'training', 'pilot')
        self.assertEqual(result, '4321')
        self.assertEqual(m.read(self.directory / 'state.json')['submissions'][-1]['job_id'], '4321')

    def test_scheduler_timeout_retains_uncertain_intent(self):
        with patch.object(m, 'run', side_effect=TimeoutError('scheduler timeout')):
            with self.assertRaises(TimeoutError):
                m.Controller.submit(self.c, ['--wrap', 'true'], 'training', 'pilot')
        self.assertEqual(m.read(self.directory / 'state.json')['submissions'][-1]['status'], 'uncertain')

    def test_live_callback_is_not_duplicated(self):
        self.c.state['controllers'].append(dict(job_id='123', status='submitted'))
        m.Controller.callback(self.c, ['987'], [dict(job_id=123)])
        self.submit.assert_not_called()

    def test_callback_uses_afterany_and_failure_email(self):
        m.Controller.callback(self.c, ['987'], [])
        args = self.submit.call_args.args[0]
        self.assertIn('--dependency=afterany:987', args)
        self.assertIn('--mail-type=FAIL', args)

    def test_four_deep_registrations_progress_independently_through_matches(self):
        configurations = []
        for depth in (3, 4):
            for width in (64, 128):
                name = f'xy_velocity_v2_d{depth}_w{width}'
                repo = self.home / name
                root = repo / 'decision_making/runs' / (name + '_campaign')
                root.mkdir(parents=True)
                frozen = dict(code_fingerprint=m.fingerprint(repo),
                              slurm={'partition': 'test'}, match=True)
                m.write(root / 'campaign.json', frozen)
                argv = ['controller.py', '--home', str(self.home), 'start', '--name', name,
                        '--repo', str(repo), '--root', str(root), '--email', 'test@example.com']
                with patch('sys.argv', argv), patch.object(m.Controller, 'callback') as callback:
                    m.main()
                    callback.assert_called_once()
                directory = self.home / 'state' / name
                controller = m.Controller(directory)
                configurations.append(controller.config)
                for stage in m.STAGES:
                    (root / stage).mkdir()
                    m.write(root / stage / 'collected.json', {})
                with patch.object(controller, 'campaign', return_value=(
                        f'sbatch -p test decision_making/cluster/campaign.sbatch --root {root} --stage match-pilot')) as prepare, \
                        patch.object(controller, 'submit', return_value='999'), \
                        patch.object(controller, 'callback'):
                    controller.tick()
                    prepare.assert_called_once_with('prepare', 'match-pilot')
                self.assertEqual(controller.state['stage'], 'match-pilot')
        self.assertEqual(len({c['root'] for c in configurations}), 4)
        self.assertEqual(len({c['repo'] for c in configurations}), 4)
        self.assertEqual(self.c.state['mode'], 'active')


    def dependency(self):
        upstream = self.home / 'upstream'
        upstream.mkdir()
        (upstream/'bridge-train').mkdir()
        m.write(upstream/'campaign.json', {'immutable': True})
        dependency = dict(root=str(upstream), stages=['bridge-train'],
            campaign_sha256=m.hashlib.sha256((upstream/'campaign.json').read_bytes()).hexdigest())
        self.frozen['workflow'] = dict(stages=['experiment-match'], dependency=dependency)
        m.write(self.root/'campaign.json',self.frozen)
        self.c.config['campaign_sha256'] = m.hashlib.sha256((self.root/'campaign.json').read_bytes()).hexdigest()
        return upstream, dependency

    def test_external_dependency_waits_without_submission(self):
        self.dependency()
        self.c.tick()
        self.callback.assert_called_once_with([],[],delay=True)
        self.submit.assert_not_called()
        self.notify.assert_not_called()
        self.assertEqual(self.c.state['mode'],'active')

    def test_external_dependency_releases_and_checks_hash(self):
        root, dep = self.dependency()
        checkpoint=root/'parent.pt';checkpoint.write_bytes(b'actor')
        m.write(root/'bridge-train/collected.json',dict(candidates=[dict(checkpoint=str(checkpoint),
            checkpoint_sha256=m.hashlib.sha256(b'actor').hexdigest())]))
        self.c.tick()
        self.assertEqual(self.commands,[('prepare','experiment-match')])
        checkpoint.write_bytes(b'changed')
        with self.assertRaisesRegex(RuntimeError,'changed'):
            self.c.dependency_ready(dep)

    def test_upstream_failure_notifies(self):
        root, dep = self.dependency()
        m.write(root/'bridge-train/tasks.json',dict(tasks=[{}]))
        (root/'bridge-train/task_0000/attempt_0000').mkdir(parents=True)
        m.write(root/'bridge-train/task_0000/attempt_0000/status.json',dict(state='failed'))
        with self.assertRaisesRegex(RuntimeError,'Upstream task failed'):
            self.c.tick()
        self.notify.assert_called_once()
        self.assertEqual(self.c.state['mode'],'blocked')

    def test_completed_return_artifacts_survive_later_match_failure(self):
        root, dep = self.dependency()
        dep['stages'] = ['pool', 'test']
        checkpoint=root/'parent.pt';checkpoint.write_bytes(b'actor')
        record=dict(candidates=[dict(checkpoint=str(checkpoint),
                    checkpoint_sha256=m.hashlib.sha256(b'actor').hexdigest())],target_met=True)
        for stage in dep['stages']:
            (root/stage).mkdir()
            m.write(root/stage/'collected.json',record)
        (root/'match-pool').mkdir()
        m.write(root/'match-pool/collected.json',dict(target_met=False))
        upstream=self.home/'state'/'producer';upstream.mkdir()
        m.write(upstream/'config.json',dict(root=str(root)))
        m.write(upstream/'state.json',dict(mode='blocked',reason='match-pool qualification failed'))
        self.assertTrue(self.c.dependency_ready(dep))

    def test_elapsed_mail_body(self):
        self.c.config['registered_at']=100
        with patch.object(m.time,'time',return_value=90161), patch.object(m,'run',return_value='') as run:
            m.Controller.notify(self.c,'complete','Done')
        body=run.call_args.kwargs['input']
        self.assertIn('1d 01h 01m 01s',body)
        self.assertIn('queue, dependency and paused time',body)

    def test_delayed_callback_and_deduplication(self):
        m.Controller.callback(self.c,[],[],delay=True)
        self.assertIn('--begin=now+5minutes',self.submit.call_args.args[0])
        self.submit.reset_mock()
        self.c.state['controllers']=[dict(job_id='123',status='submitted')]
        m.Controller.callback(self.c,[],[dict(job_id=123)],delay=True)
        self.submit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
