"""Park a switch-homed paddle between the defensive dots; no HOME or SET_POS."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from camera_contact import homed_session, query, validate_state
from shot_bridge import load_shot_settings, DEFAULT_SHOT_CONFIG, point, inside

MEASUREMENTS=Path(__file__).parent/'configs/rink_measurements.json'


def defensive_midpoint(measurements):
    if measurements.get('units')!='mm': raise ValueError('Millimeter measurements required')
    landmarks=measurements['landmarks_mm']
    top=point(landmarks['defensive_upper'],'defensive upper')
    bottom=point(landmarks['defensive_lower'],'defensive lower')
    if abs(top[1]-bottom[1])>.1: raise ValueError('Defensive dots must share the same Y coordinate')
    return (top+bottom)/2


def park_client(client):
    settings,adapter=load_shot_settings(DEFAULT_SHOT_CONFIG)
    initial,settings,_=homed_session(client,settings)
    table_target=defensive_midpoint(json.loads(MEASUREMENTS.read_text()))
    target=adapter.to_gantry(table_target)
    if not inside(target,settings['workspace_mm']): raise ValueError('Defensive midpoint outside Pico workspace')
    print('PARK',json.dumps(dict(start_gantry_mm=initial.tolist(),target_table_mm=table_target.tolist(),target_gantry_mm=target.tolist(),delta_gantry_mm=(target-initial).tolist())),flush=True)
    attempted=False
    try:
        if np.linalg.norm(target-initial)>.1:
            attempted=True
            client.move_and_wait(x_m=float(target[0]/1000),y_m=float(target[1]/1000),angle_rad=0,timeout=10)
        final=query(client,'STATE','state')
        actual=validate_state(final,settings['workspace_mm'],require_switch_homing=True)
        if np.linalg.norm(actual-target)>.2: raise RuntimeError('Controller did not reach defensive midpoint')
        print('PARKED',json.dumps(final),flush=True)
        return final
    except BaseException as error:
        if attempted:
            try: client.stop(force=isinstance(error,KeyboardInterrupt))
            except Exception: pass
        raise


def park(port):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from trajectory_planning.serial_controller import SerialGantry
    client=SerialGantry(port=port)
    try: return park_client(client)
    finally: client.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',required=True)
    args=parser.parse_args()
    park(args.port)


if __name__=='__main__': main()
