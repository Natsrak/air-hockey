# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Use the existing Duke controller with preflight and report hooks for this rerun."""
import argparse
import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve()


def configure_parser(parser):
    """Add the refire-only --original-root option."""
    parser.add_argument('--original-root', type=Path, help='Original matched campaign root (required on first start)')


def registration_options(parser, args):
    """Check the original campaign is readable and record its root at registration."""
    if args.original_root is None:  # required on first start
        parser.error('First refire start requires --original-root.')
    original_root = args.original_root.resolve()
    try:
        with (original_root / 'campaign.json').open() as manifest:
            manifest.read(1)
    except OSError as error:
        parser.error(f'Cannot read original campaign configuration: {error}')
    return {'original_root': str(original_root)}


def main():
    """Load the installed controller.py and run it with refire comparison hooks."""
    location = argparse.ArgumentParser(add_help=False)
    location.add_argument('--home', type=Path, default=HERE.parent)
    args, _ = location.parse_known_args()
    controller_path = args.home.resolve() / 'controller.py'
    if not controller_path.is_file():  # controller must be installed alongside
        location.error(f'Install controller.py in {args.home} or pass its directory with --home.')
    spec = importlib.util.spec_from_file_location('duke_controller', controller_path)
    controller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controller)
    class RefirePhysicsController(controller.Controller):
        callback_script = HERE

        def comparison(self, mode):
            """Run refire_physics_comparison.py in the repo's venv and return its output."""
            repo = Path(self.config['repo'])
            original_root = self.config.get('original_root')
            if not original_root:  # registration predates the option
                raise ValueError('Refire registration is missing original_root. See the campaign automation guide.')
            # Keep the checkout on sys.path while loading the comparison from the controller installation.
            launcher = 'import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name="__main__")'
            return controller.run([str(repo / '.venv/bin/python'), '-c', launcher,
                                   str(HERE.with_name('refire_physics_comparison.py')), mode,
                                   original_root, self.config['root']], cwd=repo).strip()

        def campaign(self, command, stage):
            """Run the campaign command, then the preflight comparison for scored stages."""
            output = super().campaign(command, stage)
            if command == 'prepare' and stage in ('validation', 'test'):  # preflight before scoring
                self.comparison(stage)
            return output

        def save(self, event, **values):
            """Save state, attaching the paired comparison report on completion."""
            if event == 'campaign_complete':  # final report
                values['paired_comparison'] = self.comparison('report')
            return super().save(event, **values)

        def notify(self, subject, message):
            """Email as usual, adding the comparison result to the completion email."""
            if subject == 'complete':  # include the paired result
                message += f'\nPaired physics comparison: {self.state["paired_comparison"]}'
            return super().notify(subject, message)

    controller.main(controller_type=RefirePhysicsController, configure_parser=configure_parser,
                    registration_options=registration_options)


if __name__ == '__main__':  # run as a script
    main()
