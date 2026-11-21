"""Validate switch measurements; does not access hardware or modify firmware."""
import argparse
import json
import math
from pathlib import Path


def validate(c):
    errors=[]
    if c.get('version')!=1: errors.append('version must be 1')
    if c.get('enabled') is not True: errors.append('enabled is false: homing is intentionally unconfigured')
    glitch_ms = c.get('unexpected_seek_glitch_ms', 0)
    if type(glitch_ms) is not int or not 0 <= glitch_ms <= 10:
        errors.append('unexpected_seek_glitch_ms must be an integer from 0 to 10')
    if type(c.get('allow_single_input_seek_chatter', False)) is not bool:
        errors.append('allow_single_input_seek_chatter must be true or false')
    order=c.get('homing_order',[])
    if sorted(order)!=['x','y']: errors.append('homing_order must contain x and y once')
    switches=c.get('switches',[])
    by_name={s['name']:s for s in switches}
    pins=[]
    def positive(value):
        return type(value) in (int,float) and math.isfinite(value) and value>0
    for s in switches:
        if not s.get('installed'): continue
        pin=s.get('gpio')
        if type(pin)!=int or (pin not in [10,11,12,13,14,15,16,17,18,19,20,21,22] and not (pin in [6,7] and c.get('pin_role_overrides',{}).get(str(pin))=='limit_switch')):
            errors.append(s['name']+': choose a free GPIO; avoid step/dir, encoder, radio and reserved pins')
        pins.append(pin)
        if s.get('rewiring_required'): errors.append(s['name']+': resolve rewiring_required before enabling')
        if s.get('pull')!='up': errors.append(s['name']+': this firmware requires pull=up')
        if s.get('contact_type') not in ['NC','NO']: errors.append(s['name']+': contact_type must be NC or NO')
        if type(s.get('active_level'))!=int or s['active_level'] not in [0,1]: errors.append(s['name']+': active_level must be 0 or 1')
        if s.get('axis') not in ['x','y'] or s.get('guards_direction') not in [-1,1]: errors.append(s['name']+': invalid axis/direction')
        value=s.get('paddle_center_at_trigger_mm')
        group_only=s.get('axis')=='y' and s.get('coordinate_source','').startswith('endpoint_measurements:')
        if not group_only and (type(value) not in [int,float] or not math.isfinite(value)):
            errors.append(s['name']+': measured paddle-center trigger coordinate required')
        if s.get('pull')=='up' and s.get('contact_type')=='NC' and s.get('active_level')!=1:
            errors.append(s['name']+': NC-to-ground with pull-up must be active HIGH')
    if len(pins)!=len(set(pins)): errors.append('installed switch GPIOs must be unique')
    for group,measurement in c.get('endpoint_measurements',{}).items():
        if measurement.get('coordinate_confirmed') is not True:
            errors.append(group+': endpoint coordinate/sign still requires confirmation')
        value=measurement.get('paddle_center_coordinate_mm')
        if type(value) not in [int,float] or not math.isfinite(value):
            errors.append(group+': absolute endpoint coordinate required')
        else:
            expected=measurement['reference_coordinate_mm']+measurement['offset_mm']*measurement['offset_direction']
            if abs(expected-value)>.001: errors.append(group+': inconsistent landmark conversion')
    if c.get('paired_switch_policy') not in ['require_both_at_first_contact','use_first_pressed_reference']:
        errors.append('paired_switch_policy must be require_both_at_first_contact or use_first_pressed_reference; automatic squaring is not implemented')
    grouped=[name for names in c.get('endpoint_groups',{}).values() for name in names]
    installed=[s['name'] for s in switches if s.get('installed')]
    if sorted(grouped)!=sorted(installed) or len(grouped)!=len(set(grouped)):
        errors.append('endpoint_groups must contain each installed switch exactly once')
    for endpoint,names in c.get('endpoint_groups',{}).items():
        for name in names:
            s=by_name.get(name,{})
            if s.get('axis')!=endpoint[:1] or s.get('guards_direction')!=(-1 if endpoint.endswith('_min') else 1):
                errors.append(endpoint+': inconsistent switch axis/direction')
    workspace=c.get('measured_safe_workspace_mm',{})
    for axis in ['x','y']:
        a=c.get('axes',{}).get(axis,{})
        endpoint=a.get('home_endpoint')
        if endpoint:
            members=c.get('endpoint_groups',{}).get(endpoint,[])
            if endpoint not in [axis+'_min',axis+'_max'] or not members or any(n not in by_name or not by_name[n].get('installed') or by_name[n].get('axis')!=axis or by_name[n].get('guards_direction')!=(-1 if endpoint.endswith('_min') else 1) for n in members):
                errors.append(axis+': select an installed home_endpoint group for this axis')
        else:
            errors.append(axis+': choose home_endpoint (for example '+axis+'_min)')
        for key in ['seek_speed_mm_s','latch_speed_mm_s','backoff_speed_mm_s','seek_max_travel_mm','release_max_travel_mm','latch_max_travel_mm','clearance_mm','phase_timeout_s','debounce_ms']:
            if not positive(a.get(key)): errors.append(axis+': fill positive '+key)
        if positive(a.get('latch_speed_mm_s')) and positive(a.get('seek_speed_mm_s')) and a['latch_speed_mm_s']>a['seek_speed_mm_s']: errors.append(axis+': latch speed must not exceed seek speed')
        if all(positive(a.get(k)) for k in ['release_max_travel_mm','clearance_mm']) and a['clearance_mm']>=a['release_max_travel_mm']:
            errors.append(axis+': clearance must be smaller than release travel bound')
        if all(positive(a.get(k)) for k in ['phase_timeout_s','debounce_ms']) and a['debounce_ms']>=a['phase_timeout_s']*1000:
            errors.append(axis+': debounce must be shorter than timeout')
        if any(positive(a.get(k)) and a[k]>30 for k in ['seek_speed_mm_s','latch_speed_mm_s','backoff_speed_mm_s']):
            errors.append(axis+': homing speeds must not exceed 30 mm/s')
        if positive(a.get('phase_timeout_s')) and a['phase_timeout_s']>3600:
            errors.append(axis+': timeout must not exceed one hour')
        lo,hi=workspace.get(axis+'min'),workspace.get(axis+'max')
        if type(lo) not in [int,float] or type(hi) not in [int,float] or not math.isfinite(lo) or not math.isfinite(hi) or lo>=hi: errors.append(axis+': measured safe workspace bounds required')
    if all(type(workspace.get(k)) in [int,float] and math.isfinite(workspace[k]) for k in ['xmin','xmax','ymin','ymax']):
        for axis in ['x','y']:
            ends=c.get('endpoint_measurements',{})
            low=ends.get(axis+'_min',{}).get('paddle_center_coordinate_mm')
            high=ends.get(axis+'_max',{}).get('paddle_center_coordinate_mm')
            if type(low) in [int,float] and type(high) in [int,float]:
                if not low<=workspace[axis+'min']<workspace[axis+'max']<=high:
                    errors.append(axis+': normal workspace must be within measured switch endpoints')
            a=c.get('axes',{}).get(axis,{})
            endpoint=a.get('home_endpoint')
            coordinate=ends.get(endpoint,{}).get('paddle_center_coordinate_mm')
            if type(coordinate) in [int,float] and positive(a.get('clearance_mm')):
                # Switch release consumes unknown extra travel; final position is checked on Pico.
                final=coordinate+(1 if endpoint.endswith('_min') else -1)*a['clearance_mm']
                if not workspace[axis+'min']<=final<=workspace[axis+'max']:
                    errors.append(axis+': final clearance must reach normal workspace')
    return errors


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('settings',nargs='?',type=Path,default=Path(__file__).with_name('homing_settings.json'))
    args=parser.parse_args()
    errors=validate(json.loads(args.settings.read_text()))
    print('\n'.join(errors) if errors else 'Settings complete; hardware review and firmware integration still required.')
    raise SystemExit(bool(errors))
