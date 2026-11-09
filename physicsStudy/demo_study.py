"""Generate synthetic ground-truth repeated-bounce and friction trials (no camera)."""
import csv
import json
from pathlib import Path
import numpy as np


def main():
    output = Path(__file__).resolve().parent/'runs'/'synthetic_demo'
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(459)
    rows, truth = [], []
    for trial in range(8):
        local = np.arange(0, .8, .01)
        e = .65+trial*.025
        p = np.column_stack([.22+.12*local, np.where(local <= .4, .92+local, 1.32-e*(local-.4))])
        p += rng.normal(0, .00015, p.shape)
        for t, xy in zip(local+trial, p):
            rows.append([len(rows)+1, t, 'ok', trial, '', '', xy[0]*1000, xy[1]*1000, 1])
        truth.append(dict(trial=trial+1, normal_restitution=e))
    for trial in range(6):
        t = np.arange(0, .8, .01)
        deceleration = .2
        initial_speed = .5+.07*trial
        p = np.column_stack([np.full(len(t), .3), .15+initial_speed*t-.5*deceleration*t*t])
        p += rng.normal(0, .00015, p.shape)
        for now, xy in zip(t+8+trial, p):
            rows.append([len(rows)+1, now, 'ok', 8+trial, '', '', xy[0]*1000, xy[1]*1000, 1])
    with (output/'positions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 't_s', 'status', 'segment', 'x_px', 'y_px', 'x_mm', 'y_mm', 'candidate_count'])
        writer.writerows(rows)
    metadata = dict(table_width_mm=660, table_length_mm=1350, puck_radius_mm=30,
                    synthetic=True, air_state='simulated', noise_std_mm=.15, wall_ground_truth=truth,
                    note='Synthetic demo; not measurements of this air hockey table')
    (output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(output)


if __name__ == '__main__':
    main()
