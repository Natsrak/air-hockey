# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Use the existing Duke controller with preflight and report hooks for this rerun."""
import argparse
import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve()


def configure_parser(parser):
    parser.add_argument('--original-root', type=Path, help='Original matched campaign root (required on first start)')


def registration_options(parser, args):
    if args.original_root is None:
        parser.error('First refire start requires --original-root.')
    original_root = args.original_root.resolve()
    try:
        with (original_root / 'campaign.json').open() as manifest:
            manifest.read(1)
    except OSError as error:
        parser.error(f'Cannot read original campaign configuration: {error}')
    return {'original_root': str(original_root)}


def main():
    location = argparse.ArgumentParser(add_help=False)
    location.add_argument('--home', type=Path, default=HERE.parent)
    args, _ = location.parse_known_args()
    controller_path = args.home.resolve() / 'controller.py'
    if not controller_path.is_file():
        location.error(f'Install controller.py in {args.home} or pass its directory with --home.')
    spec = importlib.util.spec_from_file_location('duke_controller', controller_path)
    controller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controller)
    class RefirePhysicsController(controller.Controller):
        callback_script = HERE

        def comparison(self, mode):
            repo = Path(self.config['repo'])
            original_root = self.config.get('original_root')
            if not original_root:
                raise ValueError('Refire registration is missing original_root. See the campaign automation guide.')
            # Keep the checkout on sys.path while loading the comparison from the controller installation.
            launcher = 'import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name="__main__")'
            return controller.run([str(repo / '.venv/bin/python'), '-c', launcher,
                                   str(HERE.with_name('refire_physics_comparison.py')), mode,
                                   original_root, self.config['root']], cwd=repo).strip()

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

    controller.main(controller_type=RefirePhysicsController, configure_parser=configure_parser,
                    registration_options=registration_options)


if __name__ == '__main__':
    main()
