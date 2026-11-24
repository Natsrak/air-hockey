"""Use the existing Duke controller with preflight and report hooks for this rerun."""
import importlib.util
from pathlib import Path


HOME = Path('/usr/project/xtmp/kdb98/campaign_automation_corrected_20261117')
ORIGINAL = Path('/usr/project/xtmp/kdb98/ECE459/return_refire_20261124_01/'
                'decision_making/runs/return_refire_20261124_01')


def main():
    spec = importlib.util.spec_from_file_location('duke_controller', HOME / 'controller.py')
    controller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controller)
    # The existing callback builder uses this path for subsequent controller jobs.
    controller.__file__ = __file__

    class RefirePhysicsController(controller.Controller):
        def comparison(self, mode):
            repo = Path(self.config['repo'])
            return controller.run([str(repo / '.venv/bin/python'), '-m',
                                   'verification.refire_physics_comparison', mode,
                                   str(ORIGINAL), self.config['root']], cwd=repo).strip()

        def campaign(self, command, stage):
            output = super().campaign(command, stage)
            if command == 'prepare' and stage in ('validation', 'test'):
                self.comparison(stage)
            return output

        def save(self, event, **values):
            if event == 'campaign_complete':
                values['paired_comparison'] = self.comparison('report')
            return super().save(event, **values)

        def notify(self, subject, message):
            if subject == 'complete':
                message += f'\nPaired physics comparison: {self.state["paired_comparison"]}'
            return super().notify(subject, message)

    controller.Controller = RefirePhysicsController
    controller.main()


if __name__ == '__main__':
    main()
