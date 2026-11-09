"""Offline wall-restitution and free-slide analysis. All internal units are SI."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def fit_motion(t, p, degree=1):
    origin = float(np.mean(t))
    tau = np.asarray(t) - origin
    design = np.column_stack([tau**i for i in range(degree+1)])
    beta, _, rank, _ = np.linalg.lstsq(design, p, rcond=-1)
    if rank != degree+1:
        raise ValueError('Insufficient independent timestamps')
    error = p - design @ beta
    dof = len(t)-degree-1
    variance = np.sum(error**2, axis=0)/dof if dof > 0 else np.full(2, np.nan)
    covariance_scale = np.linalg.inv(design.T @ design)
    return dict(time=origin, position=beta[0], velocity=beta[1],
                acceleration=2*beta[2] if degree == 2 else np.zeros(2),
                velocity_se=np.sqrt(variance*covariance_scale[1, 1]),
                acceleration_se=2*np.sqrt(variance*covariance_scale[2, 2]) if degree == 2 else np.zeros(2),
                rmse=float(np.sqrt(np.mean(np.sum(error**2, axis=1)))))


def tangential_metrics(vin, vout, se_in=None, se_out=None, min_speed=.05):
    """Signed k=vt_out/vt_in; suppress ill-conditioned near-head-on ratios."""
    threshold = max(min_speed, 3*se_in if se_in is not None else 0)
    valid = abs(vin) >= threshold
    k = float(vout/vin) if valid else None
    k_se = (float(np.sqrt((se_out/vin)**2+(vout*se_in/vin**2)**2))
            if valid and se_in is not None and se_out is not None else None)
    return dict(incoming_tangential_m_s=float(vin), outgoing_tangential_m_s=float(vout),
                incoming_tangential_fit_se_m_s=float(se_in) if se_in is not None else None,
                outgoing_tangential_fit_se_m_s=float(se_out) if se_out is not None else None,
                tangential_coefficient=k, tangential_coefficient_fit_se=k_se,
                tangential_min_incoming_m_s=float(threshold),
                tangential_coefficient_status=('incoming_tangential_too_small' if not valid else
                                               'ok' if k_se is not None else 'ok_fit_se_unavailable'))


def load_samples(path):
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    # Preserve missing detections as breaks. Never bridge an occlusion in a fit.
    groups, current = [], []
    previous_t, previous_segment = None, None
    for row in rows:
        t = float(row['t_s'])
        if not np.isfinite(t) or (previous_t is not None and t <= previous_t):
            raise ValueError('Frame timestamps must be finite and strictly increasing')
        segment = row.get('segment', '0')
        valid = row['status'] == 'ok' and row['x_mm'] != '' and row['y_mm'] != ''
        if current and (not valid or segment != previous_segment or t-previous_t > .05):
            groups.append(np.asarray(current))
            current = []
        if valid:
            p = np.array([float(row['x_mm']), float(row['y_mm'])]) / 1000
            if not np.isfinite(p).all():
                raise ValueError('Nonfinite coordinates')
            current.append([t, *p])
        previous_t, previous_segment = t, segment
    if current:
        groups.append(np.asarray(current))
    return groups


def analyze(groups, width, length, radius, window=.07, guard=.015, wall_tolerance=.025,
            min_speed=.15, max_rmse=.003, friction_min_seconds=.35):
    walls = [('x_min', 0, radius, -1), ('x_max', 0, width-radius, 1),
             ('y_min', 1, radius, -1), ('y_max', 1, length-radius, 1)]
    events, slides, velocities = [], [], []
    for group_id, group in enumerate(groups):
        if len(group) < 6:
            continue
        t, p = group[:, 0], group[:, 1:]
        local_velocities = []
        for i, now in enumerate(t):
            local = np.abs(t-now) <= window/2
            if local.sum() >= 5:
                fit = fit_motion(t[local], p[local])
                local_velocities.append([now, *fit['velocity']])
        last_event = -np.inf
        event_times = []
        for i in range(1, len(t)-1):
            now = t[i]
            if now-last_event < 2*(window+guard):
                continue
            before = (t >= now-guard-window) & (t <= now-guard)
            after = (t >= now+guard) & (t <= now+guard+window)
            if min(before.sum(), after.sum()) < 5:
                continue
            incoming, outgoing = fit_motion(t[before], p[before]), fit_motion(t[after], p[after])
            if max(incoming['rmse'], outgoing['rmse']) > max_rmse:
                continue
            for name, axis, boundary, sign in walls:
                vin, vout = incoming['velocity'], outgoing['velocity']
                if sign*vin[axis] < min_speed or sign*vout[axis] > -min_speed:
                    continue
                # Find the intersection of the two fitted normal trajectories.
                denom = vin[axis]-vout[axis]
                intercept_in = incoming['position'][axis]-vin[axis]*incoming['time']
                intercept_out = outgoing['position'][axis]-vout[axis]*outgoing['time']
                impact_t = (intercept_out-intercept_in)/denom
                if not t[before][-1] <= impact_t <= t[after][0]:
                    continue
                location = incoming['position']+vin*(impact_t-incoming['time'])
                if abs(location[axis]-boundary) > wall_tolerance:
                    continue
                other = 1-axis
                limit = length if other == 1 else width
                if not radius+wall_tolerance < location[other] < limit-radius-wall_tolerance:
                    continue  # Corner collisions cannot identify a single wall normal.
                e = abs(vout[axis]/vin[axis])
                e_se = e*np.sqrt((incoming['velocity_se'][axis]/vin[axis])**2 +
                                 (outgoing['velocity_se'][axis]/vout[axis])**2)
                energy_ratio = float(np.dot(vout, vout)/np.dot(vin, vin))
                events.append(dict(trial=len(events)+1, group=group_id, t_s=float(impact_t), wall=name,
                    x_mm=float(location[0]*1000), y_mm=float(location[1]*1000),
                    vx_in_m_s=float(vin[0]), vy_in_m_s=float(vin[1]),
                    vx_out_m_s=float(vout[0]), vy_out_m_s=float(vout[1]),
                    speed_in_m_s=float(np.linalg.norm(vin)), speed_out_m_s=float(np.linalg.norm(vout)),
                    normal_restitution=float(e), restitution_fit_se=float(e_se),
                    tangential_axis='x' if other == 0 else 'y',
                    **tangential_metrics(vin[other], vout[other], incoming['velocity_se'][other], outgoing['velocity_se'][other]),
                    translational_energy_loss_fraction=1-energy_ratio,
                    tangential_velocity_change_m_s=float(vout[other]-vin[other]),
                    incoming_rmse_mm=incoming['rmse']*1000, outgoing_rmse_mm=outgoing['rmse']*1000,
                    incoming_samples=int(before.sum()), outgoing_samples=int(after.sum()),
                    candidate_split_s=float(now), incoming_start_s=float(t[before][0]), incoming_end_s=float(t[before][-1]),
                    outgoing_start_s=float(t[after][0]), outgoing_end_s=float(t[after][-1]),
                    flag='energy_gain_review' if energy_ratio > 1.05 else 'candidate_review'))
                last_event = impact_t
                event_times.append(impact_t)
                break
        velocities.extend(v for v in local_velocities if all(abs(v[0]-impact) > window/2+guard for impact in event_times))
        # Interior straight slides: exclude wall zones and bounce fitting regions.
        good = np.all((p > [radius+wall_tolerance, radius+wall_tolerance]) &
                      (p < [width-radius-wall_tolerance, length-radius-wall_tolerance]), axis=1)
        for impact in event_times:
            good &= np.abs(t-impact) > window+guard
        # Split on sharp changes of heading (launches, paddle contacts, other disturbances).
        delta = np.diff(p, axis=0)
        speeds = np.linalg.norm(delta, axis=1)/np.diff(t)
        good[1:] &= speeds >= min_speed
        good[:-1] &= speeds >= min_speed
        for i in range(1, len(delta)):
            norm = np.linalg.norm(delta[i])*np.linalg.norm(delta[i-1])
            if norm > 0 and np.dot(delta[i], delta[i-1])/norm < np.cos(np.deg2rad(20)):
                good[max(0, i-1):i+2] = False
        indices = np.flatnonzero(good)
        chunks = np.split(indices, np.where(np.diff(indices) != 1)[0]+1)
        for chunk in chunks:
            if len(chunk) < 10 or t[chunk[-1]]-t[chunk[0]] < friction_min_seconds:
                continue
            tt, pp = t[chunk], p[chunk]
            fit = fit_motion(tt, pp, degree=2)
            speed = np.linalg.norm(fit['velocity'])
            if speed < min_speed:
                continue
            heading = fit['velocity']/speed
            deceleration = -np.dot(fit['acceleration'], heading)
            lateral = abs(heading[0]*fit['acceleration'][1]-heading[1]*fit['acceleration'][0])
            se = float(np.sqrt(np.sum((heading*fit['acceleration_se'])**2)))
            quality = ('review_nonuniform_motion' if fit['rmse'] > max_rmse or lateral > max(.1, abs(deceleration)*.25)
                       else 'accelerating_review' if deceleration <= 0 else 'candidate_review')
            slides.append(dict(trial=len(slides)+1, group=group_id, start_s=float(tt[0]), end_s=float(tt[-1]),
                samples=len(chunk), mean_speed_m_s=float(speed), deceleration_m_s2=float(deceleration),
                deceleration_fit_se_m_s2=se, effective_mu=float(deceleration/9.80665),
                effective_mu_fit_se=se/9.80665, lateral_acceleration_m_s2=float(lateral),
                position_rmse_mm=fit['rmse']*1000, flag=quality))
    return events, slides, np.asarray(velocities).reshape(-1, 3)


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        else:
            f.write('status\nno_candidates\n')


def make_plots(output, groups, events, slides, velocities, width, length):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    ax = axes[0, 0]
    for g in groups:
        ax.plot(g[:, 2]*1000, g[:, 1]*1000, linewidth=.9)
    for e in events:
        ax.scatter(e['y_mm'], e['x_mm'], color='crimson', s=20)
    ax.set(xlabel='Y along table (mm)', ylabel='X across table (mm)', xlim=(0, length*1000), ylim=(width*1000, 0), title='Tracks and wall-bounce candidates')
    ax.set_aspect('equal')
    ax = axes[0, 1]
    if len(velocities):
        ax.scatter(velocities[:, 0], np.linalg.norm(velocities[:, 1:], axis=1), s=3)
    for slide in slides:
        ax.axvspan(slide['start_s'], slide['end_s'], color='green', alpha=.12)
    for event in events:
        ax.axvline(event['t_s'], color='crimson', alpha=.4)
    ax.set(xlabel='Time (s)', ylabel='Local fitted speed (m/s)', title='Speed; green = free-slide candidates')
    ax = axes[1, 0]
    if events:
        ax.errorbar([e['trial'] for e in events], [e['normal_restitution'] for e in events],
                    yerr=[e['restitution_fit_se'] for e in events], fmt='o', label='Normal restitution e (± fit SE)')
        ax.plot([e['trial'] for e in events], [e['translational_energy_loss_fraction'] for e in events], 's', label='Translation energy loss fraction')
        ax.legend(fontsize=8)
    ax.set(xlabel='Wall trial', ylabel='Dimensionless', title='Repeated bounce measurements')
    ax = axes[1, 1]
    if slides:
        for slide in slides:
            ax.errorbar(slide['mean_speed_m_s'], slide['deceleration_m_s2'], yerr=slide['deceleration_fit_se_m_s2'], fmt='o',
                        color='green' if slide['flag'] == 'candidate_review' else 'orange')
    ax.set(xlabel='Mean fitted speed (m/s)', ylabel='Deceleration (m/s²)', title='Free slides: inspect speed dependence')
    fig.suptitle('Air hockey study — automatic candidates require review')
    fig.savefig(output/'overview.png', dpi=160)
    fig.savefig(output/'overview.svg')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Recording directory containing positions.csv and metadata.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--window-ms', type=float, default=70)
    args = parser.parse_args()
    if not np.isfinite(args.window_ms) or args.window_ms < 20:
        parser.error('window-ms must be finite and at least 20')
    metadata = json.loads((args.run/'metadata.json').read_text())
    dimensions = [metadata[k]/1000 for k in ['table_width_mm', 'table_length_mm', 'puck_radius_mm']]
    if not np.isfinite(dimensions).all() or min(dimensions) <= 0 or dimensions[2]*2 >= min(dimensions[:2]):
        raise ValueError('Invalid table dimensions or puck radius')
    groups = load_samples(args.run/'positions.csv')
    events, slides, velocities = analyze(groups, *dimensions, window=args.window_ms/1000)
    output = args.output or args.run/'analysis'
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'wall_trials.csv', events)
    write_csv(output/'friction_trials.csv', slides)
    summary = dict(wall_candidates=len(events), friction_candidates=len(slides),
                   input=str(args.run.resolve()), window_ms=args.window_ms,
                   note='Fit standard errors exclude calibration, timing, lens distortion and model bias. Candidates need review.')
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    make_plots(output, groups, events, slides, velocities, *dimensions[:2])
    print(json.dumps(summary, indent=2))
    print('Results:', output)


if __name__ == '__main__':
    main()
