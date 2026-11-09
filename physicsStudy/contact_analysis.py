"""Offline, manually timed paddle/corner impacts. Distances are mm at input, SI in fits."""
import numpy as np
from study_analysis import fit_motion

CORNERS = ('top-left', 'top-right', 'bottom-left', 'bottom-right')


def _fit_side(rows, impact_time, before, window_ms):
    lo, hi = ((impact_time-.015-window_ms/1000, impact_time-.015) if before else
              (impact_time+.015, impact_time+.015+window_ms/1000))
    selected = [r for r in rows if lo-1e-9 <= float(r['t_s']) <= hi+1e-9]
    if len(selected) < 5 or any(r.get('status', 'ok') != 'ok' or r.get('x_mm') in ('', None) or r.get('y_mm') in ('', None) for r in selected):
        raise ValueError('Need at least five uninterrupted positions in each impact fit window')
    times = np.array([float(r['t_s']) for r in selected])
    if np.any(np.diff(times) <= 0) or np.any(np.diff(times) > .05):
        raise ValueError('Nonmonotonic timestamps or a gap over 50 ms in a fit window')
    if len({str(r.get('segment', 0)) for r in selected}) != 1:
        raise ValueError('A fit window crosses a tracking break')
    positions = np.array([[float(r['x_mm']), float(r['y_mm'])] for r in selected])/1000
    if not np.isfinite(times).all() or not np.isfinite(positions).all():
        raise ValueError('Nonfinite positions or timestamps')
    fitted = fit_motion(times, positions)
    if fitted['rmse'] > .003:
        raise ValueError('Position-fit RMS error exceeds 3 mm; inspect center marks/tracking')
    return fitted, selected


def _at(fit, now):
    return fit['position']+fit['velocity']*(now-fit['time'])


def find_impact_frame(rows, start_frame, end_frame, window_ms=70):
    """Find one sharp velocity change; intersect the fitted paths to refine its time."""
    selected = [r for r in rows if start_frame <= int(r['frame']) <= end_frame]
    candidates = []
    for row in selected:
        now = float(row['t_s'])
        try:
            incoming, pre = _fit_side(selected, now, True, window_ms)
            outgoing, post = _fit_side(selected, now, False, window_ms)
        except ValueError:
            continue
        delta = incoming['velocity']-outgoing['velocity']
        if np.linalg.norm(delta) < .2 or np.linalg.norm(incoming['velocity']) < .15:
            continue
        crossing = now+np.dot(_at(outgoing, now)-_at(incoming, now), delta)/np.dot(delta, delta)
        gap = np.linalg.norm(_at(incoming, crossing)-_at(outgoing, crossing))
        if float(pre[-1]['t_s']) <= crossing <= float(post[0]['t_s']) and gap <= .01:
            candidates.append((float(crossing), incoming['rmse']+outgoing['rmse']+gap))
    if not candidates:
        raise ValueError('No clear velocity change found. Narrow the interval or mark impact with i.')
    candidates.sort()
    clusters = [[candidates[0]]]
    for candidate in candidates[1:]:
        if candidate[0]-clusters[-1][-1][0] > 2*(window_ms/1000+.015):
            clusters.append([])
        clusters[-1].append(candidate)
    if len(clusters) != 1:
        raise ValueError('Multiple velocity changes found. Narrow the interval or choose impact with i.')
    impact_time = min(clusters[0], key=lambda pair: pair[1])[0]
    return int(min(selected, key=lambda r: abs(float(r['t_s'])-impact_time))['frame'])


def measure_contact(rows, start_frame, end_frame, impact_frame, metadata, settings, paddle_centers=None, window_ms=70):
    """Return one manual contact result. Corner groups are descriptive unless a normal is known."""
    try:
        automatic = impact_frame is None
        if automatic:
            impact_frame = find_impact_frame(rows, start_frame, end_frame, window_ms)
        if not start_frame < impact_frame < end_frame:
            raise ValueError('Impact must lie between the marked trial start and end')
        selected = [r for r in rows if start_frame <= int(r['frame']) <= end_frame]
        impact = next((r for r in selected if int(r['frame']) == impact_frame), None)
        if impact is None:
            raise ValueError('Impact frame is absent from recording')
        now = float(impact['t_s'])
        incoming, pre = _fit_side(selected, now, True, window_ms)
        outgoing, post = _fit_side(selected, now, False, window_ms)
        pin, pout = _at(incoming, now), _at(outgoing, now)
        if np.linalg.norm(pin-pout) > .025:
            raise ValueError('Trajectories do not meet within 25 mm at the marked impact; adjust i')
        point = (pin+pout)/2
        vin, vout = incoming['velocity'], outgoing['velocity']
        speed_in, speed_out = np.linalg.norm(vin), np.linalg.norm(vout)
        if speed_in < .15:
            raise ValueError('Incoming speed is below 0.15 m/s')
        result = dict(status='accepted', window_ms=window_ms, puck_radius_mm=metadata['puck_radius_mm'], collision=settings['collision'], impact_frame=int(impact_frame), impact_method='velocity_change' if automatic else 'manual', t_s=now,
            x_mm=float(point[0]*1000), y_mm=float(point[1]*1000),
            vx_in_m_s=float(vin[0]), vy_in_m_s=float(vin[1]), vx_out_m_s=float(vout[0]), vy_out_m_s=float(vout[1]),
            speed_in_m_s=float(speed_in), speed_out_m_s=float(speed_out),
            translational_energy_loss_fraction=float(1-speed_out**2/speed_in**2),
            incoming_start_s=float(pre[0]['t_s']), incoming_end_s=float(pre[-1]['t_s']),
            outgoing_start_s=float(post[0]['t_s']), outgoing_end_s=float(post[-1]['t_s']),
            incoming_samples=len(pre), outgoing_samples=len(post), incoming_rmse_mm=incoming['rmse']*1000,
            outgoing_rmse_mm=outgoing['rmse']*1000)
        paddle_in, paddle_out = np.zeros(2), np.zeros(2)
        normal = None
        if settings['collision'] == 'paddle':
            centers = paddle_centers or {}
            marked = [dict(frame=r['frame'], t_s=r['t_s'], x_mm=centers[str(r['frame'])]['x_mm'],
                           y_mm=centers[str(r['frame'])]['y_mm']) for r in selected if str(r['frame']) in centers]
            if settings.get('paddle_mode', 'stationary') == 'stationary':
                if not marked:
                    raise ValueError('Click the physical paddle center on a frame inside this trial')
                points = np.array([[r['x_mm'], r['y_mm']] for r in marked])/1000
                center = np.mean(points, axis=0)
                if np.max(np.linalg.norm(points-center, axis=1)) > .005:
                    raise ValueError('Paddle center marks move over 5 mm; use moving mode')
            else:
                fi, ci = _fit_side(marked, now, True, window_ms)
                fo, co = _fit_side(marked, now, False, window_ms)
                if np.linalg.norm(_at(fi, now)-_at(fo, now)) > .015:
                    raise ValueError('Paddle center trajectories do not meet at impact')
                center = (_at(fi, now)+_at(fo, now))/2
                paddle_in, paddle_out = fi['velocity'], fo['velocity']
                result.update(paddle_incoming_samples=len(ci), paddle_outgoing_samples=len(co))
            displacement = point-center
            distance = np.linalg.norm(displacement)
            expected = (metadata['puck_radius_mm']+settings['paddle_radius_mm'])/1000
            if distance <= 0 or abs(distance-expected) > .025:
                raise ValueError('Puck/paddle centers are not at the expected contact distance (25 mm tolerance)')
            normal = displacement/distance
            result.update(paddle_radius_mm=settings['paddle_radius_mm'], paddle_x_mm=float(center[0]*1000), paddle_y_mm=float(center[1]*1000),
                paddle_vx_in_m_s=float(paddle_in[0]), paddle_vy_in_m_s=float(paddle_in[1]),
                paddle_vx_out_m_s=float(paddle_out[0]), paddle_vy_out_m_s=float(paddle_out[1]),
                paddle_mode=settings.get('paddle_mode', 'stationary'))
        else:
            corner = settings.get('corner', 'top-left')
            target = np.array([0 if corner.startswith('top') else metadata['table_width_mm'],
                               0 if corner.endswith('left') else metadata['table_length_mm']])/1000
            if np.max(np.abs(point-target)) > settings.get('corner_margin_mm', 120)/1000:
                raise ValueError('Marked contact is outside the selected corner region')
            if settings.get('normal') is not None:
                normal = np.asarray(settings['normal'], dtype=float)
                if normal.shape != (2,) or not np.isfinite(normal).all() or np.linalg.norm(normal) <= 0:
                    raise ValueError('Contact normal must be a finite nonzero X,Y vector')
                normal = normal/np.linalg.norm(normal)
                result['model'] = 'corner_supplied_normal'
            else:
                result.update(model='corner_combined', normal_restitution=None,
                              note='Combined corner velocity/energy change; no unique contact normal or material restitution')
            result['corner'] = corner
        if normal is not None:
            relative_in = float(np.dot(vin-paddle_in, normal))
            relative_out = float(np.dot(vout-paddle_out, normal))
            if relative_in >= -.15 or relative_out <= 0:
                raise ValueError('Relative normal velocity does not show approach followed by separation')
            result.update(normal_x=float(normal[0]), normal_y=float(normal[1]),
                incoming_normal_m_s=-relative_in, outgoing_normal_m_s=relative_out,
                normal_restitution=-relative_out/relative_in)
        return result
    except (ValueError, KeyError, TypeError) as error:
        return dict(status='rejected', reason=str(error))
