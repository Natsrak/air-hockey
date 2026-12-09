# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Plot seeded curriculum reset states without a GUI or trained checkpoint."""
import argparse
from pathlib import Path
import numpy as np
from .train_ppo import load_config, make_env


def main():
    """Draw one panel per reset scenario and save the figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    env = make_env(load_config(args.config))
    cases = [('ordinary', None), ('fast', 0), ('fast', 1), ('fast', 2),
             ('possession', None), ('recovery', None)]
    fig, axes = plt.subplots(1, len(cases), figsize=(16, 6), constrained_layout=True)
    try:
        # Reset into each scenario with its own seed and plot it.
        for index, ((kind, band), ax) in enumerate(zip(cases, axes)):
            options = dict(scenario=kind)
            # Fast serves pick a speed band.
            if band is not None:
                options['fast_band'] = band
            _, info = env.reset(seed=100+index, options=options)
            s = info['state']
            ax.add_patch(Rectangle((0, 0), .6564, 1.358, fill=False))
            low, high = env.bounds[:, 0], env.bounds[:, 1]
            ax.add_patch(Rectangle(low, *(high-low), fill=False, edgecolor='green', linestyle='--'))
            # Draw puck and mallet with a velocity arrow.
            for body, color in [('puck', 'tab:red'), ('mallet', 'tab:blue')]:
                p = [s[body+'_x'], s[body+'_y']]
                radius = float(env.physics.model.geom(body+'_geom').size[0])
                ax.add_patch(Circle(p, radius, color=color))
                ax.arrow(*p, s[body+'_vx']*.05, s[body+'_vy']*.05,
                         width=.003, color=color, length_includes_head=True)
            ax.set(xlim=(-.03, .69), ylim=(-.03, 1.39), aspect='equal',
                   title=f'{kind}'+('' if band is None else f' band {band}'), xlabel='X (m)')
        axes[0].set_ylabel('Y (m)')
        fig.suptitle('Reset states: puck red, mallet blue; arrows show 50 ms velocity displacement')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=150)
    finally:
        env.close()
        plt.close(fig)


# Run as a script.
if __name__ == '__main__':
    main()
