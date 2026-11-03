"""Vision -> team shot planner -> fake gantry only. No serial dependencies."""
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
from calibration import ROOT, project

DEFAULT_SHOT_CONFIG = ROOT/'configs/dry_run.json'


def load_planner():
    repository = str(ROOT.parent)
    if repository not in sys.path:
        sys.path.insert(0, repository)
    try:
        from trajectory_planning.shot_planner import PlannerConfig, plan_shot
    except ImportError as error:
        raise RuntimeError('Dry-run requires the ECE459 trajectory_planning package and compatible NumPy/Python: '+str(error))
    return PlannerConfig, plan_shot


class CoordinateAdapter:
    """Table mm <-> planner meters; translation applies only to position."""
    def __init__(self, rows):
        affine = np.asarray(rows, dtype=float)
        if affine.shape != (2, 3) or not np.isfinite(affine).all():
            raise ValueError('table_to_planner_mm must be a finite 2x3 matrix')
        linear=affine[:,:2]
        if not np.isin(linear,[-1,0,1]).all() or not np.all(np.sum(abs(linear),axis=0)==1) or not np.all(np.sum(abs(linear),axis=1)==1):
            raise ValueError('Coordinate mapping must only swap/flip axes and translate, not silently scale units')
        self.matrix=np.vstack([affine,[0,0,1]])
        self.inverse=np.linalg.inv(self.matrix)

    def to_planner(self, mm):
        return project(self.matrix,[mm])[0]/1000

    def to_table(self, meters):
        return project(self.inverse,[np.asarray(meters,dtype=float)*1000])[0]


def point(value,name):
    value=np.asarray(value,dtype=float)
    if value.shape!=(2,) or not np.isfinite(value).all():
        raise ValueError(name+' must contain two finite coordinates')
    return value


def bounds(value,name):
    result={key:float(value[key]) for key in ('xmin','xmax','ymin','ymax')}
    if not all(math.isfinite(v) for v in result.values()) or not result['xmin']<result['xmax'] or not result['ymin']<result['ymax']:
        raise ValueError('Invalid '+name)
    return result


def inside(p,b):
    return b['xmin']<=p[0]<=b['xmax'] and b['ymin']<=p[1]<=b['ymax']


def load_shot_settings(path):
    config=json.loads(Path(path).read_text())
    if config.get('version')!=1 or config.get('mode')!='dry_run':
        raise ValueError('Only version-1 dry_run configuration is supported; no live transport exists')
    adapter=CoordinateAdapter(config['table_to_planner_mm'])
    config['table_bounds_mm']=bounds(config['table_bounds_mm'],'table bounds')
    config['workspace_mm']=bounds(config['workspace_mm'],'provisional workspace')
    point(config['goal_table_mm'],'goal_table_mm')
    initial=point(config['simulated_start_planner_mm'],'simulated_start_planner_mm')
    if not inside(initial,config['workspace_mm']):
        raise ValueError('Simulated start must be inside provisional workspace')
    table=config['table_bounds_mm']
    workspace=config['workspace_mm']
    for p in ((workspace['xmin'],workspace['ymin']),(workspace['xmax'],workspace['ymax'])):
        if not inside(p,table):raise ValueError('Workspace must be inside planner table bounds')
    for name in ('puck_radius_mm','paddle_radius_mm','staging_distance_mm','follow_through_mm','max_age_ms'):
        value=config[name]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
            raise ValueError(name+' must be positive and finite')
    if config['max_age_ms']>1000:
        raise ValueError('max_age_ms must not exceed 1000')
    output=(ROOT/config['output_directory']).resolve()
    try:output.relative_to(ROOT.resolve())
    except ValueError:raise ValueError('Dry-run output must remain inside puckTracking')
    config['_output']=output
    return config,adapter


class FakeGantry:
    """Synchronous protocol simulator; never opens a device or emits real steps."""
    def __init__(self, workspace, reject_move_number=None):
        self.workspace=workspace
        self.position=None
        self.events=[]
        self.next_id=1
        self.move_count=0
        self.reject_move_number=reject_move_number

    def _command(self,payload):
        payload=dict(payload,id=self.next_id)
        self.next_id+=1
        if len(json.dumps(payload).encode('utf8'))+1>255:
            raise ValueError('Command exceeds the existing 255-byte wire contract')
        self.events.append(dict(direction='host_to_fake',message=payload))
        return payload['id']

    def _reply(self,command_id,status,**extra):
        self.events.append(dict(direction='fake_to_host',message=dict(id=command_id,status=status,**extra)))

    def set_position(self,mm):
        mm=point(mm,'simulated start')
        if not inside(mm,self.workspace):raise ValueError('Simulated start outside workspace')
        command_id=self._command(dict(cmd='SET_POS',x_mm=float(mm[0]),y_mm=float(mm[1])))
        self.position=mm
        self._reply(command_id,'ACCEPTED')

    def move_and_wait(self,x_m,y_m,angle_rad):
        if self.position is None:raise RuntimeError('Fake controller not initialized')
        target=point([x_m,y_m],'mallet target')*1000
        if not math.isfinite(angle_rad):raise ValueError('Invalid heading')
        command_id=self._command(dict(cmd='MOVE',x_mm=float(target[0]),y_mm=float(target[1]),angle_rad=float(angle_rad),v_mm_ms=0.0))
        self.move_count+=1
        if not inside(target,self.workspace) or self.move_count==self.reject_move_number:
            self._reply(command_id,'ERROR',reason='out_of_bounds' if not inside(target,self.workspace) else 'simulated_rejection')
            raise RuntimeError('Fake controller rejected movement')
        self._reply(command_id,'ACCEPTED')
        self.position=target
        self._reply(command_id,'DONE')

    def stop(self):
        command_id=self._command(dict(cmd='STOP'))
        self._reply(command_id,'ACCEPTED')


def create_plan(puck_table_mm, config, adapter):
    PlannerConfig,plan_shot=load_planner()
    table=config['table_bounds_mm']
    planning=PlannerConfig(puck_radius=config['puck_radius_mm']/1000,
                           paddle_radius=config['paddle_radius_mm']/1000,
                           staging_distance=config['staging_distance_mm']/1000,
                           follow_through=config['follow_through_mm']/1000,
                           **{key:value/1000 for key,value in table.items()})
    puck=adapter.to_planner(point(puck_table_mm,'puck position'))
    goal=adapter.to_planner(point(config['goal_table_mm'],'goal position'))
    if not inside(puck*1000,table):raise ValueError('Puck outside provisional table bounds')
    plan=plan_shot(puck_xy=tuple(puck),goal_xy=tuple(goal),config=planning)
    for name in ('staging_point','contact_point','strike_target'):
        if not inside(getattr(plan,name)*1000,config['workspace_mm']):
            raise ValueError(name.replace('_',' ')+' outside provisional robot workspace')
    return plan


class DryRunShot:
    def __init__(self,config,adapter,fake_factory=FakeGantry):
        self.config=config
        self.adapter=adapter
        self.fake_factory=fake_factory
        self.plan=None
        self.status='DRY RUN: click paddle, then p plans one shot; r resets; no motors'
        self.pending=False
        self.used=False
        self.attempts=0
        self.report=None

    def trigger(self,frame_id,now):
        if self.pending or self.used:return False
        self.pending=True
        self.after_frame=frame_id
        self.trigger_time=now
        self.status='DRY RUN: waiting for the next fresh frame'
        return True

    def reset(self):
        self.pending=self.used=False
        self.plan=self.report=None
        self.status='DRY RUN reset: p plans one new shot; no motors'

    def consume(self,observation,paddle_visible,now):
        if not self.pending:return None
        if observation['frame_id']<=self.after_frame:return None
        self.pending=False
        self.used=True
        self.attempts+=1
        fake=self.fake_factory(self.config['workspace_mm'])
        report=dict(mode='dry_run',frame_id=observation['frame_id'],
                    frame_received_monotonic_s=observation['receipt_monotonic_s'],
                    observation=dict(observation),config={k:v for k,v in self.config.items() if not k.startswith('_')},
                    simulation_only=True,physical_motion_ms=None,controller_planning_ms=None)
        started=time.perf_counter()
        try:
            age=(now-observation['receipt_monotonic_s'])*1000
            if not math.isfinite(age) or age<0 or age>self.config['max_age_ms']:
                raise ValueError('Fresh puck observation required')
            if not paddle_visible:raise ValueError('Select a visible paddle proxy before the dry run')
            if observation['puck_table_mm'] is None:raise ValueError('Exactly one unambiguous puck candidate required')
            t=time.perf_counter()
            self.plan=create_plan(observation['puck_table_mm'],self.config,self.adapter)
            report['host_shot_planning_ms']=(time.perf_counter()-t)*1000
            report['waypoints_planner_mm']={name:(getattr(self.plan,name)*1000).tolist()
                                           for name in ('puck','goal','staging_point','contact_point','strike_target')}
            report['waypoints_table_mm']={name:self.adapter.to_table(getattr(self.plan,name)).tolist()
                                         for name in ('puck','goal','staging_point','contact_point','strike_target')}
            fake.set_position(self.config['simulated_start_planner_mm'])
            for name in ('staging_point','strike_target'):
                p=getattr(self.plan,name)
                fake.move_and_wait(x_m=float(p[0]),y_m=float(p[1]),angle_rad=self.plan.approach_angle_rad)
            report['status']='simulated_complete'
            self.status='DRY RUN complete: frozen plan from frame {}; r resets. NO MOTION'.format(observation['frame_id'])
        except (ValueError,RuntimeError,ImportError) as error:
            if fake.events:fake.stop()
            self.plan=None
            report['status']='rejected'
            report['reason']=str(error)
            self.status='DRY RUN rejected: '+str(error)+'; r resets'
        report['host_total_ms']=(time.perf_counter()-started)*1000
        report['events']=fake.events
        self.report=report
        return report

    def save(self):
        if self.report is None:return None
        from datetime import datetime,timezone
        stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
        directory=self.config['_output']
        directory.mkdir(parents=True,exist_ok=True)
        path=directory/('shot_'+stamp+'.json')
        path.write_text(json.dumps(self.report,indent=2,allow_nan=False)+'\n')
        return path

    def overlay(self,frame,matrix):
        import cv2
        inverse=np.linalg.inv(matrix)
        workspace=self.config['workspace_mm']
        corners=[[workspace['xmin'],workspace['ymin']],[workspace['xmax'],workspace['ymin']],
                 [workspace['xmax'],workspace['ymax']],[workspace['xmin'],workspace['ymax']]]
        table=[self.adapter.to_table(np.array(p)/1000) for p in corners]
        polygon=np.int32(project(inverse,table))
        cv2.polylines(frame,[polygon],True,(200,100,200),2)
        initial=self.adapter.to_table(np.array(self.config['simulated_start_planner_mm'])/1000)
        start=tuple(np.int32(project(inverse,[initial])[0]))
        cv2.drawMarker(frame,start,(200,100,200),cv2.MARKER_CROSS,18,2)
        if self.plan is None:return
        nodes={name:tuple(np.int32(project(inverse,[self.adapter.to_table(getattr(self.plan,name))])[0]))
               for name in ('puck','goal','staging_point','contact_point','strike_target')}
        # Waypoint guides only, not a simulation of the firmware's cubic path.
        order=('staging_point','contact_point','strike_target')
        for first,second in zip(order,order[1:]):
            cv2.line(frame,nodes[first],nodes[second],(255,0,255),2)
        for name in order:
            cv2.circle(frame,nodes[name],6,(255,0,255),-1)
            cv2.putText(frame,name.replace('_',' '),nodes[name],cv2.FONT_HERSHEY_SIMPLEX,.45,(255,0,255),1)
        cv2.line(frame,nodes['puck'],nodes['goal'],(180,180,180),1)
