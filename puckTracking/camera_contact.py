"""Known-start puck-only contact: p previews; Enter confirms; exits after one MOVE."""
import argparse
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from calibration import load_profile, DEFAULT_OUTPUT, project, draw_axes
from diagnostics import load_settings, camera_args, DEFAULT_CONFIG
from nano.vision import Camera, analyze_red
from shot_bridge import load_shot_settings, DEFAULT_SHOT_CONFIG, create_contact_goal, encode_packet, inside, point


def validate_state(state, workspace, require_switch_homing=False):
    if require_switch_homing and state.get("position_source")!="switch_homing":
        raise ValueError("Successful switch homing required; manual SET_POS is not sufficient")
    if state.get('homed') is not True or state.get('moving') is not False:
        raise ValueError('Controller must be initialized and stopped; no automatic SET_POS')
    if state.get('faults', 0) or state.get('limits', 0):
        raise ValueError('Controller reports a fault or limit switch')
    xy = point([state['x_mm'], state['y_mm']], 'controller position')
    if not inside(xy, workspace):
        raise ValueError('Controller position outside configured workspace')
    return xy


def checked_goal(puck, initial, settings, adapter):
    # Center-target mode requested for live positioning: no radius offset.
    config = dict(settings, simulated_start_gantry_mm=list(initial),
                  puck_radius_mm=0, paddle_radius_mm=0)
    goal = create_contact_goal(puck, config, adapter, require_behind=False)
    if goal['speed_mm_ms'] != 0 or goal.get('arrival_time_ms') is not None:
        raise ValueError('First camera test requires rest arrival, no explicit time')
    goal['target_mode'] = 'puck_center'
    return goal


def query(client, cmd, kind):
    # Never flush away asynchronous limit/recovery messages. Updated firmware
    # echoes STATE IDs so streamed snapshots cannot masquerade as query replies.
    token=getattr(client,'query_sequence',1000000000)
    if type(token) is not int: token=1000000000
    client.query_sequence=token+1
    client.ser.write(encode_packet(dict(id=token,cmd=cmd)))
    client.ser.flush()
    deadline = time.monotonic()+2
    while time.monotonic() < deadline:
        try:
            obj = json.loads(client.ser.readline().decode())
        except (ValueError, UnicodeDecodeError):
            continue
        if hasattr(client, 'observe_response'):
            client.observe_response(obj)
        if isinstance(obj, dict) and (obj.get('type') == kind or obj.get('status') == kind):
            if obj.get('id')==token or (cmd=='STATE' and 'id' not in obj and getattr(client,'safety_query_ids',False) is not True):
                return obj
    raise TimeoutError('No '+kind+' response')


def homed_session(client, settings):
    """Read the controller's physical reference/bounds; never send SET_POS or LIMITS."""
    config=query(client,'CONFIG','CONFIG')
    if config.get('homing_enabled') is not True:
        raise ValueError('Upload configured homing firmware and complete HOME first')
    if config.get('limit_interrupt') is not True or config.get('limit_recovery') != 'home_only':
        raise ValueError('Updated interrupt/home-only safety firmware required before motion')
    workspace={k:float(config[field]) for k,field in [('xmin','x_min'),('xmax','x_max'),('ymin','y_min'),('ymax','y_max')]}
    from shot_bridge import bounds
    workspace=bounds(workspace,'Pico measured workspace')
    for field in ['v_mm_ms','a_mm_ms2']:
        value=config.get(field)
        if type(value) not in (int,float) or not np.isfinite(value) or value<=0:
            raise ValueError('Invalid controller '+field)
    state=query(client,'STATE','state')
    initial=validate_state(state,workspace,require_switch_homing=True)
    return initial,dict(settings,workspace_mm=workspace),config


def main(use_homed_position=False):
    parser = argparse.ArgumentParser(description=("Stationary puck test using switch-homed Pico position; no SET_POS" if use_homed_position else __doc__))
    parser.add_argument('--port', required=True)
    parser.add_argument('--calibration',type=Path,default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    settings, adapter = load_shot_settings(DEFAULT_SHOT_CONFIG)
    vision, _ = load_settings(DEFAULT_CONFIG)
    profile, matrix = load_profile(args.calibration)
    if profile.get('rink_orientation') != settings['rink_orientation']:
        raise ValueError('Calibration orientation mismatch')
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from trajectory_planning.serial_controller import SerialGantry
    camera = Camera(camera_args(vision))
    client = None
    attempted = False
    title = 'Puck-only contact - p preview; Enter send; q quit'
    scale = 1
    preview = None
    initial = None
    status = 'Keep puck stationary. p previews, Enter sends ONCE.'
    def verified_state(state):
        return validate_state(state,settings['workspace_mm'],require_switch_homing=use_homed_position)
    try:
        client = SerialGantry(port=args.port)
        if use_homed_position:
            initial,settings,config=homed_session(client,settings)
            if 'table_width_mm' in profile and 'table_length_mm' in profile:
                settings=dict(settings,table_bounds_mm=dict(xmin=0,xmax=profile['table_width_mm'],ymin=0,ymax=profile['table_length_mm']))
            speed=config['v_mm_ms']; acceleration=config['a_mm_ms2']
            print('Using switch-homed Pico position:',initial,'mm; no SET_POS. Firmware limits:',speed,'mm/ms,',acceleration,'mm/ms^2',flush=True)
        else:
            from rest_gantry import RestGantry
            stopped = query(client, 'STATE', 'state')
            if stopped.get('moving') is not False or stopped.get('faults', 0) or stopped.get('limits', 0):
                raise ValueError('Controller must be stopped without faults before known-start initialization')
            initial = verified_state(RestGantry.from_settings(client, settings).initialize_start(timeout=3))
            ident = client.next_id
            client.next_id += 1
            speed=1.5; acceleration=.005
            client.ser.write(encode_packet(dict(id=ident,cmd='LIMITS',v_mm_ms=speed,a_mm_ms2=acceleration)))
            client.ser.flush()
            client.wait_for_status(ident,'ACCEPTED',timeout=2)
            config=query(client,'CONFIG','CONFIG')
            if not np.isclose(config['v_mm_ms'],speed) or not np.isclose(config['a_mm_ms2'],acceleration):
                raise ValueError('Test limits not verified')
            print('Stopped start:',initial,'mm. Known start declared with SET_POS; physical placement is required.',flush=True)
        camera.open()
        cv2.namedWindow(title)
        capture = camera.cap
        while True:
            frame = camera.read()
            received = time.monotonic()
            if capture is not camera.cap:
                raise RuntimeError('Camera reconnected; restart test')
            if list(frame.shape[1::-1]) != profile['image_size']:
                raise ValueError('Camera image size changed; recalibration required')
            candidates, _ = analyze_red(frame, vision['hsv'])
            eligible = [c for c in candidates if c['accepted']]
            puck = None
            if len(eligible) == 1:
                puck = project(matrix, [[eligible[0]['x_px'], eligible[0]['y_px']]])[0]
            shown = frame.copy()
            draw_axes(shown, matrix)
            for candidate in eligible:
                cv2.drawContours(shown, [candidate['contour']], -1, (0,255,0), 2)
            if use_homed_position and initial is not None:
                motor_center=tuple(np.int32(project(np.linalg.inv(matrix),[adapter.to_table(initial)])[0]))
                cv2.drawMarker(shown,motor_center,(255,255,0),cv2.MARKER_CROSS,22,2)
                cv2.putText(shown,'PICO POSITION',motor_center,cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,0),1)
            if preview is not None:
                center = tuple(np.int32(project(np.linalg.inv(matrix), [preview['contact_table_mm']])[0]))
                cv2.circle(shown, center, 12, (255,0,255), 3)
            scale = min(1, 1200/shown.shape[1], 700/shown.shape[0])
            shown = cv2.resize(shown, None, fx=scale, fy=scale)
            cv2.putText(shown, status, (10,25), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1)
            cv2.imshow(title, shown)
            key = cv2.waitKey(1) & 255
            if key in (ord('q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord('p'):
                preview = None
                try:
                    if puck is None:
                        raise ValueError('Exactly one accepted puck candidate required')
                    initial = verified_state(query(client, 'STATE', 'state'))
                    preview = checked_goal(puck, initial, settings, adapter)
                    print('PREVIEW START/DELTA', json.dumps(dict(start_gantry_mm=initial.tolist(), target_gantry_mm=preview['contact_gantry_mm'], delta_gantry_mm=(np.array(preview['contact_gantry_mm'])-initial).tolist())), flush=True)
                    print('PREVIEW', json.dumps(preview), flush=True)
                    status = 'Target X={:.1f} Y={:.1f} mm; Enter sends once; p updates; q quits'.format(*preview['contact_gantry_mm'])
                except ValueError as error:
                    status = str(error)
            if key in (10,13) and preview is not None:
                if puck is None or (time.monotonic()-received)*1000 > settings['max_age_ms']:
                    raise ValueError('Fresh unambiguous puck required')
                goal = checked_goal(puck, initial, settings, adapter)
                if np.linalg.norm(np.array(goal['contact_gantry_mm'])-preview['contact_gantry_mm']) > 3:
                    raise ValueError('Puck moved over 3 mm; restart and preview again')
                state = verified_state(query(client, 'STATE', 'state'))
                if np.linalg.norm(state-initial) > .2:
                    raise ValueError('Controller moved since preview; no MOVE sent')
                if (time.monotonic()-received)*1000 > settings['max_age_ms']:
                    raise ValueError('Observation expired while checking controller; restart')
                link_config = query(client, 'CONFIG', 'CONFIG')
                if not np.isclose(link_config['v_mm_ms'], speed) or not np.isclose(link_config['a_mm_ms2'], acceleration):
                    raise ValueError('Controller limits changed; no MOVE sent')
                if any(not np.isclose(link_config[field],settings['workspace_mm'][key]) for key,field in [('xmin','x_min'),('xmax','x_max'),('ymin','y_min'),('ymax','y_max')]) and use_homed_position:
                    raise ValueError('Controller workspace changed; no MOVE sent')
                if (time.monotonic()-received)*1000 > settings['max_age_ms']:
                    raise ValueError('Observation expired; no MOVE sent')
                attempted = True
                print('MOVE START/DELTA', json.dumps(dict(start_gantry_mm=state.tolist(), target_gantry_mm=goal['contact_gantry_mm'], delta_gantry_mm=(np.array(goal['contact_gantry_mm'])-state).tolist())), flush=True)
                print('Sending ONE rest-arrival contact', json.dumps(goal), flush=True)
                client.move_and_wait(x_m=goal['contact_gantry_mm'][0]/1000, y_m=goal['contact_gantry_mm'][1]/1000, angle_rad=goal['angle_gantry_rad'], timeout=8)
                final = query(client, 'STATE', 'state')
                xy = verified_state(final)
                if np.linalg.norm(xy-goal['contact_gantry_mm']) > .2:
                    raise RuntimeError('Final controller position mismatch')
                print('DONE', json.dumps(final), 'Physical arrival requires observation.', flush=True)
                break
    except BaseException as error:
        if attempted and client is not None:
            client.stop(force=isinstance(error,KeyboardInterrupt))
        raise
    finally:
        camera.close()
        cv2.destroyAllWindows()
        if client is not None:
            client.close()


if __name__ == '__main__':
    main()
