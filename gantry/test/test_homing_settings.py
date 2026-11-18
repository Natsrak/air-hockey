"""Offline settings/generator/host tests. No real serial port or firmware compiler."""
import copy
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from generate_homing_config import render
from validate_homing import validate
from home_pico import run


def fixture():
    # Simulation fixture only. These are not physical hardware settings.
    c=json.loads((Path(__file__).resolve().parents[1]/'homing_settings.json').read_text())
    c['enabled']=True
    for s in c['switches']:
        if s['name']=='bottom_left': s['rewiring_required']=False
    for axis in ['x','y']:
        c['axes'][axis].update(home_endpoint=axis+'_min',seek_max_travel_mm=700,
            release_max_travel_mm=20,latch_max_travel_mm=20,clearance_mm=5,phase_timeout_s=200)
    c['measured_safe_workspace_mm']=dict(xmin=59,xmax=603,ymin=60,ymax=634)
    return c


class FakePort:
    def __init__(self): self.writes=[]; self.lines=[]
    def reset_input_buffer(self): self.lines=[]
    def flush(self): pass
    def write(self,data):
        m=json.loads(data); self.writes.append(m)
        if m['cmd']=='SWITCHES': self.lines.append(dict(id=1,status='SWITCHES',homing_enabled=True,limit_interrupt=True,limit_recovery='home_only',switches=[]))
        if m['cmd']=='HOME': self.lines.extend([dict(id=2,status='ACCEPTED'),dict(type='homing',id=2,axis='x',phase='seek'),dict(id=2,status='DONE')])
        if m['cmd']=='STATE': self.lines.append(dict(type='state',homed=True,moving=False,x_mm=60,y_mm=61))
        return len(data)
    def readline(self): return (json.dumps(self.lines.pop(0))+'\n').encode() if self.lines else b''


class SettingsTests(unittest.TestCase):
    def test_complete_fixture_renders_six_active_switches(self):
        c=fixture(); self.assertEqual(validate(c),[])
        text,errors=render(c); self.assertEqual(errors,[])
        self.assertIn('ENABLED=true',text)
        self.assertIn('"bottom_left", true',text)
    def test_first_pressed_and_strict_reference_policies(self):
        c=fixture(); c['paired_switch_policy']='use_first_pressed_reference'
        text,errors=render(c)
        self.assertEqual(errors,[])
        self.assertIn('REQUIRE_ALL_REFERENCE=false',text)
        c['paired_switch_policy']='require_both_at_first_contact'
        text,errors=render(c)
        self.assertEqual(errors,[])
        self.assertIn('REQUIRE_ALL_REFERENCE=true',text)
        c['paired_switch_policy']='ignore_switches'
        self.assertTrue(validate(c))
    def test_reserved_pin_and_pending_rewire_block_enabling(self):
        c=fixture(); c['switches'][2]['gpio']=0; c['switches'][2]['rewiring_required']=True
        text,errors=render(c)
        self.assertTrue(any('free GPIO' in e for e in errors))
        self.assertTrue(any('rewiring_required' in e for e in errors))
        self.assertIn('ENABLED=false',text)
    def test_pair_group_and_bounds_validation(self):
        c=fixture(); c['endpoint_groups']['y_min']=['top_left']
        self.assertTrue(validate(c))
        c=fixture(); c['axes']['x']['clearance_mm']=25
        self.assertTrue(validate(c))
        c=fixture(); c['measured_safe_workspace_mm']['xmin']=1
        self.assertTrue(validate(c))
    def test_unconfigured_settings_render_disabled(self):
        c=fixture(); c['enabled']=False
        text,errors=render(c)
        self.assertTrue(errors); self.assertIn('ENABLED=false',text)
    def test_workspace_can_reach_but_not_exceed_switch_endpoints(self):
        c=fixture()
        for axis in ('x', 'y'):
            for end in ('min', 'max'):
                c['measured_safe_workspace_mm'][axis+end] = c['endpoint_measurements'][axis+'_'+end]['paddle_center_coordinate_mm']
        text, errors = render(c)
        self.assertEqual(errors, [])
        self.assertIn('XMIN=54.864f', text)
        self.assertIn('YMIN=55.245f', text)
        for key, delta in [('xmin', -.01), ('xmax', .01), ('ymin', -.01), ('ymax', .01)]:
            outside=copy.deepcopy(c)
            outside['measured_safe_workspace_mm'][key] += delta
            self.assertTrue(validate(outside), key)
    def test_host_reads_switches_without_motion_by_default(self):
        port=FakePort(); run(port)
        self.assertEqual([m['cmd'] for m in port.writes],['SWITCHES'])
    def test_host_home_never_sends_move_or_set_pos(self):
        port=FakePort(); result=run(port,home=True)
        self.assertTrue(result['homed'])
        self.assertEqual([m['cmd'] for m in port.writes],['SWITCHES','HOME','STATE'])


if __name__=='__main__': unittest.main()
