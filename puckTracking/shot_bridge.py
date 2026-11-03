"""Puck observation -> contact geometry -> gantry goal. No host trajectory planner."""
import json
import math
from pathlib import Path
import time
import numpy as np
from calibration import ROOT, project

DEFAULT_SHOT_CONFIG = ROOT / 'configs/dry_run.json'


def point(value, name):
    value = np.asarray(value, dtype=float)
    if value.shape != (2,) or not np.isfinite(value).all():
        raise ValueError(name + ' must contain two finite coordinates')
    return value


def finite(value, name, minimum=None, maximum=None, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(name + ' must be finite')
    if minimum is not None and (value < minimum if allow_zero else value <= minimum):
        raise ValueError(name + (' must be at least ' if allow_zero else ' must be greater than ') + str(minimum))
    if maximum is not None and value > maximum:
        raise ValueError(name + ' exceeds ' + str(maximum))
    return value


class CoordinateAdapter:
    """Table millimeters <-> gantry millimeters; no meter conversion anywhere."""
    def __init__(self, rows):
        affine = np.asarray(rows, dtype=float)
        if affine.shape != (2, 3) or not np.isfinite(affine).all():
            raise ValueError('table_to_gantry_mm must be a finite 2x3 matrix')
        linear = affine[:, :2]
        if (not np.isin(linear, [-1, 0, 1]).all() or
                not np.all(np.sum(abs(linear), axis=0) == 1) or
                not np.all(np.sum(abs(linear), axis=1) == 1)):
            raise ValueError('Frame mapping may swap/flip axes and translate, not scale units')
        self.matrix = np.vstack([affine, [0, 0, 1]])
        self.inverse = np.linalg.inv(self.matrix)

    def to_gantry(self, table_mm):
        return project(self.matrix, [point(table_mm, 'table position')])[0]

    def to_table(self, gantry_mm):
        return project(self.inverse, [point(gantry_mm, 'gantry position')])[0]

    def direction_to_gantry(self, direction):
        result = self.matrix[:2, :2] @ point(direction, 'direction')
        magnitude = np.linalg.norm(result)
        if magnitude < 1e-9:
            raise ValueError('Direction must be nonzero')
        return result / magnitude


def bounds(value, name):
    result = {key: float(value[key]) for key in ('xmin', 'xmax', 'ymin', 'ymax')}
    if (not all(math.isfinite(v) for v in result.values()) or
            not result['xmin'] < result['xmax'] or not result['ymin'] < result['ymax']):
        raise ValueError('Invalid ' + name)
    return result


def inside(p, b):
    return b['xmin'] <= p[0] <= b['xmax'] and b['ymin'] <= p[1] <= b['ymax']


def load_shot_settings(path):
    config = json.loads(Path(path).read_text())
    if config.get('version') != 2 or config.get('mode') != 'dry_run':
        raise ValueError('Use version-2 contact-goal dry_run settings; old host-planner settings are incompatible')
    adapter = CoordinateAdapter(config['table_to_gantry_mm'])
    config['table_bounds_mm'] = bounds(config['table_bounds_mm'], 'table bounds')
    config['workspace_mm'] = bounds(config['workspace_mm'], 'provisional gantry workspace')
    if 'start_position_gantry_m' in config:
        initial = np.round(point(config['start_position_gantry_m'], 'start_position_gantry_m')*1000,6)
        if 'simulated_start_gantry_mm' in config and not np.allclose(
                point(config['simulated_start_gantry_mm'], 'simulated_start_gantry_mm'), initial, rtol=0, atol=1e-6):
            raise ValueError('Conflicting meter and millimeter starting positions')
        # Internal derived cache for the geometry/overlay; JSON has one source.
        config['simulated_start_gantry_mm'] = initial.tolist()
    else:
        initial = point(config['simulated_start_gantry_mm'], 'simulated_start_gantry_mm')
    if not inside(initial, config['workspace_mm']):
        raise ValueError('Simulated start must be inside provisional workspace')
    workspace = config['workspace_mm']
    for p in ((workspace['xmin'], workspace['ymin']), (workspace['xmax'], workspace['ymin']),
              (workspace['xmax'], workspace['ymax']), (workspace['xmin'], workspace['ymax'])):
        if not inside(adapter.to_table(p), config['table_bounds_mm']):
            raise ValueError('Transformed workspace must be inside the table')
    for name in ('puck_radius_mm', 'paddle_radius_mm', 'max_age_ms'):
        finite(config[name], name, minimum=0)
    finite(config['contact_angle_table_rad'], 'contact_angle_table_rad')
    finite(config['contact_speed_mm_ms'], 'contact_speed_mm_ms', minimum=0, maximum=2.5, allow_zero=True)
    if config.get('arrival_time_ms') is not None:
        finite(config['arrival_time_ms'], 'arrival_time_ms', minimum=0)
    if config['max_age_ms'] > 1000:
        raise ValueError('max_age_ms must not exceed 1000')
    output = (ROOT / config['output_directory']).resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError:
        raise ValueError('Dry-run output must remain inside puckTracking')
    config['_output'] = output
    return config, adapter


def create_contact_goal(puck_table_mm, config, adapter, require_behind=True):
    """Collision geometry only. Firmware must generate/validate the actual path."""
    puck = point(puck_table_mm, 'puck position')
    if not inside(puck, config['table_bounds_mm']):
        raise ValueError('Puck outside provisional table bounds')
    angle = finite(config['contact_angle_table_rad'], 'contact angle')
    direction = np.array([math.cos(angle), math.sin(angle)])
    contact = puck - (config['puck_radius_mm'] + config['paddle_radius_mm']) * direction
    target = adapter.to_gantry(contact)
    if not inside(target, config['workspace_mm']):
        raise ValueError('Paddle contact center outside provisional gantry workspace')
    d_gantry = adapter.direction_to_gantry(direction)
    initial = point(config['simulated_start_gantry_mm'], 'simulated start')
    if require_behind and np.dot(initial-target, d_gantry) >= -1e-6:
        raise ValueError('Simulated paddle must already be behind the contact point; host does not plan staging')
    return dict(puck_table_mm=puck.tolist(), contact_table_mm=contact.tolist(),
                contact_gantry_mm=target.tolist(), direction_table=direction.tolist(),
                direction_gantry=d_gantry.tolist(),
                angle_gantry_rad=float(math.atan2(d_gantry[1], d_gantry[0])),
                speed_mm_ms=float(config['contact_speed_mm_ms']),
                arrival_time_ms=config.get('arrival_time_ms'))


def contact_move_packet(goal, command_id):
    """Canonical gantry MOVE packet; positions are already gantry-frame mm."""
    if type(command_id) is not int or command_id < 0:
        raise ValueError('Command id must be a nonnegative integer')
    target = point(goal['contact_gantry_mm'], 'contact target')
    heading = finite(goal['angle_gantry_rad'], 'contact heading')
    speed = finite(goal['speed_mm_ms'], 'contact speed', minimum=0, allow_zero=True)
    payload = dict(id=command_id, cmd='MOVE', x_mm=float(target[0]), y_mm=float(target[1]),
                   angle_rad=float(heading))
    if speed > 0:
        payload['v_mm_ms'] = float(speed)
    if goal.get('arrival_time_ms') is not None:
        payload['t_ms'] = float(finite(goal['arrival_time_ms'], 'arrival time', minimum=0))
    return payload


def encode_packet(payload):
    """One newline-terminated JSON object, within gantry's 255-byte contract."""
    encoded = (json.dumps(payload, separators=(',', ':'), allow_nan=False)+'\n').encode('utf8')
    if len(encoded) > 255:
        raise ValueError('Command exceeds the existing 255-byte wire contract')
    return encoded


class FakeGantry:
    """Record and acknowledge goal syntax/endpoints only; no trajectory simulation."""
    def __init__(self, workspace, reject_move=False):
        self.workspace = workspace
        self.initial_position = None
        self.events = []
        self.next_id = 1
        self.reject_move = reject_move

    def _command(self, payload):
        payload = dict(payload, id=self.next_id)
        self.next_id += 1
        encode_packet(payload)
        self.events.append(dict(direction='host_to_fake', message=payload))
        return payload['id']

    def _reply(self, command_id, status, **extra):
        self.events.append(dict(direction='fake_to_host', message=dict(id=command_id, status=status, **extra)))

    def set_position(self, mm):
        mm = point(mm, 'simulated start')
        if not inside(mm, self.workspace):
            raise ValueError('Simulated start outside workspace')
        command_id = self._command(dict(cmd='SET_POS', x_mm=float(mm[0]), y_mm=float(mm[1])))
        self.initial_position = mm
        self._reply(command_id, 'ACCEPTED')

    def submit_contact(self, goal):
        if self.initial_position is None:
            raise RuntimeError('Fake controller not initialized')
        target = point(goal['contact_gantry_mm'], 'contact target')
        payload = contact_move_packet(goal, self.next_id)
        command_id = self._command(payload)
        if not inside(target, self.workspace) or self.reject_move:
            self._reply(command_id, 'ERROR', reason='simulated_rejection')
            raise RuntimeError('Fake controller rejected contact request')
        self._reply(command_id, 'ACCEPTED')
        # No DONE and no position update: no trajectory or physical motion ran.

    def stop(self):
        self._reply(self._command(dict(cmd='STOP')), 'ACCEPTED')


class DryRunShot:
    def __init__(self, config, adapter, fake_factory=FakeGantry):
        self.config, self.adapter, self.fake_factory = config, adapter, fake_factory
        self.goal = None
        self.status = 'CONTACT DRY RUN: click paddle, p prepares one goal; r resets; no motors'
        self.pending = self.used = False
        self.attempts = 0
        self.report = None

    def trigger(self, frame_id, now):
        if self.pending or self.used:
            return False
        self.pending = True
        self.after_frame = frame_id
        self.trigger_time = now
        self.status = 'CONTACT DRY RUN: waiting for the next fresh frame'
        return True

    def reset(self):
        self.pending = self.used = False
        self.goal = self.report = None
        self.status = 'CONTACT DRY RUN reset: p prepares one new goal; no motors'

    def consume(self, observation, paddle_visible, now):
        if not self.pending or observation['frame_id'] <= self.after_frame:
            return None
        self.pending = False
        self.used = True
        self.attempts += 1
        fake = self.fake_factory(self.config['workspace_mm'])
        report = dict(mode='contact_goal_dry_run', frame_id=observation['frame_id'],
                      trigger_monotonic_s=self.trigger_time, observation=dict(observation),
                      config={k:v for k,v in self.config.items() if not k.startswith('_')},
                      simulation_only=True, trajectory_planned=False, host_generated_path=False,
                      trajectory_owner='gantry/trajectory.cpp',
                      physical_motion_ms=None, controller_planning_ms=None)
        started = time.perf_counter()
        try:
            age = (now-observation['receipt_monotonic_s'])*1000
            if not math.isfinite(age) or age < 0 or age > self.config['max_age_ms']:
                raise ValueError('Fresh puck observation required')
            if not paddle_visible:
                raise ValueError('Select a visible paddle proxy before the dry run')
            if observation['puck_table_mm'] is None:
                raise ValueError('Exactly one unambiguous puck candidate required')
            t = time.perf_counter()
            self.goal = create_contact_goal(observation['puck_table_mm'], self.config, self.adapter)
            report['host_contact_geometry_ms'] = (time.perf_counter()-t)*1000
            report['contact_goal'] = self.goal
            fake.set_position(self.config['simulated_start_gantry_mm'])
            fake.submit_contact(self.goal)
            report['status'] = 'contact_goal_prepared'
            self.status = 'CONTACT GOAL prepared from frame {}; trajectory belongs to Pico. r resets'.format(observation['frame_id'])
        except (ValueError, RuntimeError) as error:
            if fake.events:
                fake.stop()
            self.goal = None
            report.update(status='rejected', reason=str(error))
            self.status = 'CONTACT GOAL rejected: '+str(error)+'; r resets'
        report['host_total_ms'] = (time.perf_counter()-started)*1000
        report['events'] = fake.events
        self.report = report
        return report

    def save(self):
        if self.report is None:
            return None
        from datetime import datetime, timezone
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
        directory = self.config['_output']
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / ('contact_'+stamp+'.json')
        path.write_text(json.dumps(self.report, indent=2, allow_nan=False)+'\n')
        return path

    def overlay(self, frame, matrix):
        import cv2
        inverse = np.linalg.inv(matrix)
        workspace = self.config['workspace_mm']
        corners = [[workspace['xmin'],workspace['ymin']], [workspace['xmax'],workspace['ymin']],
                   [workspace['xmax'],workspace['ymax']], [workspace['xmin'],workspace['ymax']]]
        table = [self.adapter.to_table(p) for p in corners]
        cv2.polylines(frame, [np.int32(project(inverse,table))], True, (200,100,200), 2)
        initial = self.adapter.to_table(self.config['simulated_start_gantry_mm'])
        start = tuple(np.int32(project(inverse,[initial])[0]))
        cv2.drawMarker(frame,start,(200,100,200),cv2.MARKER_CROSS,18,2)
        if self.goal is None:
            return
        contact = np.array(self.goal['contact_table_mm'])
        tip = contact + 100*np.array(self.goal['direction_table'])
        center, end = np.int32(project(inverse,[contact,tip]))
        cv2.circle(frame,tuple(center),7,(255,0,255),-1)
        cv2.putText(frame,'PADDLE CENTER AT CONTACT',tuple(center),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,0,255),1)
        cv2.arrowedLine(frame,tuple(center),tuple(end),(255,0,255),2,tipLength=.15)
        # The arrow is heading only: no start-to-goal path is drawn or computed.
