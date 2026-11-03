"""Offline checks for HSV mount identity and corner-origin mm calibration."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import calibration
from calibration import build_profile, local_blue_center, load_profile, project
from paddle import MountTracker
import calibrate

POINTS=[[500,100],[500,300],[100,100],[100,300],[300,200],[40,20]]


def scene(mount_x=100, other_x=500):
    frame=np.full((360,640,3),180,np.uint8)
    cv2.rectangle(frame,(mount_x-25,100),(mount_x+25,140),(0,128,255),-1)
    cv2.rectangle(frame,(other_x-25,100),(other_x+25,140),(0,128,255),-1)
    cv2.circle(frame,(350,240),20,(0,0,255),-1)
    return frame


class CalibrationPaddleTests(unittest.TestCase):
    def test_mm_scale_origin_and_axes(self):
        data=build_profile(POINTS,[600,400])
        matrix=np.array(data['matrix'])
        world=project(matrix,POINTS)
        np.testing.assert_allclose(world[5],[0,0],atol=1e-5)
        self.assertAlmostEqual(world[1,0]-world[0,0],387.35,places=3)
        self.assertAlmostEqual(world[0,1]-world[2,1],920.75,places=3)
        self.assertGreater(project(matrix,[[40,40]])[0,0],0)
        self.assertGreater(project(matrix,[[60,20]])[0,1],0)
        self.assertEqual(data['units'],'mm')
        self.assertTrue(data['names'][0].startswith('O-top'))
        self.assertTrue(data['names'][2].startswith('D-top'))
        self.assertGreater(world[0,1],world[2,1])
        self.assertEqual(data['rink_orientation'],dict(robot_defends='left',robot_scores='right'))
        self.assertAlmostEqual(data['center_consistency_mm'],0,places=3)
        self.assertTrue(np.all(world>=-.0001))

    def test_invalid_points_and_legacy_file_rejected(self):
        for points in [[[0,0]]*6,POINTS[:5],POINTS[:5]+[[300,200]],
                       [POINTS[i] for i in [2,3,0,1,4,5]]]:
            with self.assertRaises(ValueError):
                build_profile(points,[600,400])
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'profile.json'
            path.write_text(json.dumps(build_profile(POINTS,[600,400])))
            data,matrix=load_profile(path)
            self.assertEqual(data['schema_version'],2)
            path.write_text(json.dumps(dict(schema_version=1)))
            with self.assertRaises(ValueError):load_profile(path)

    def test_blue_brightness_and_manual_fallback(self):
        for s,v in [(255,15),(40,240),(255,255)]:
            hsv=np.zeros((100,100,3),np.uint8)
            cv2.circle(hsv,(50,50),7,(110,s,v),-1)
            frame=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
            point,method=local_blue_center(frame,[53,51])
            np.testing.assert_allclose(point,[50,50],atol=.5)
            self.assertEqual(method,'local blue refinement')
        point,method=local_blue_center(np.zeros((100,100,3),np.uint8),[50,50])
        self.assertEqual(point,[50.,50.])
        self.assertIn('manual',method)

    def test_selected_mount_does_not_pick_other_or_red_puck(self):
        tracker=MountTracker()
        self.assertTrue(tracker.select(scene(),[100,120],0))
        contour,_=tracker.update(scene(120),.1)
        self.assertIsNotNone(contour)
        np.testing.assert_allclose(tracker.center,[120,120],atol=1)
        self.assertTrue(tracker.excludes(dict(x_px=120.,y_px=120.),contour))
        self.assertFalse(tracker.excludes(dict(x_px=350.,y_px=240.),contour))
        self.assertIn('not paddle center',tracker.state)

    def test_mount_loss_ambiguity_and_no_automatic_reacquisition(self):
        tracker=MountTracker()
        tracker.select(scene(),[100,120],0)
        frame=scene(110,180)
        self.assertIsNone(tracker.update(frame,.1)[0])
        self.assertIn('AMBIGUOUS',tracker.state)
        self.assertIsNone(tracker.update(scene(),2)[0])
        self.assertIn('LOST',tracker.state)
        self.assertTrue(tracker.select(scene(),[100,120],2.1))
        self.assertIsNotNone(tracker.update(scene(),2.2)[0])
        tracker.clear()
        self.assertIsNone(tracker.update(scene(),3)[0])

    def test_red_only_proxy_rejects_orange_and_keeps_red(self):
        from nano.vision import DEFAULT_HSV
        tracker=MountTracker(red_ranges=DEFAULT_HSV['ranges'])
        frame=scene()
        self.assertFalse(tracker.select(frame,[100,120],0))
        cv2.rectangle(frame,(75,100),(125,140),(0,0,255),-1)
        self.assertTrue(tracker.select(frame,[100,120],.1))
        contour,mask=tracker.update(frame,.2)
        self.assertIsNotNone(contour)
        self.assertGreater(mask[120,100],0)
        self.assertEqual(mask[120,500],0)
        self.assertIn('PADDLE PROXY',tracker.state)

    def test_shadowed_paddle_filter_does_not_widen_puck_filter(self):
        from nano.vision import analyze_red
        settings=json.loads((Path(__file__).parent/'configs/diagnostics.json').read_text())
        hsv=np.zeros((300,600,3),np.uint8)
        cv2.rectangle(hsv,(70,80),(130,130),(174,90,25),-1)
        cv2.rectangle(hsv,(470,80),(530,130),(7,200,100),-1)
        cv2.circle(hsv,(320,220),20,(177,200,120),-1)
        frame=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
        candidates,_=analyze_red(frame,settings['hsv'])
        self.assertEqual(sum(c['accepted'] for c in candidates),1)
        from tracking import make_paddle_tracker
        tracker=make_paddle_tracker(settings)
        self.assertIsNone(tracker.red_ranges)
        self.assertEqual(tracker.options['min_value'],20)
        self.assertTrue(tracker.select(frame,[100,100],0))
        contour,mask=tracker.update(frame,.1)
        self.assertIsNotNone(contour)
        self.assertGreater(mask[100,100],0)
        # The restored sampled-color mask may include distant orange regions;
        # selection must remain on the clicked paddle, not those regions.
        np.testing.assert_allclose(tracker.center,[100,105],atol=1)
        self.assertLess(cv2.boundingRect(contour)[0],200)

    def test_mount_invalid_color_and_settings(self):
        tracker=MountTracker()
        self.assertFalse(tracker.select(np.full((100,100,3),200,np.uint8),[50,50],0))
        with self.assertRaises(ValueError):MountTracker(dict(hue_tolerance=90))
        with self.assertRaises(ValueError):MountTracker(dict(max_jump_px=-1))

    def test_six_click_export_flow(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            image=root/'rink.png'
            cv2.imwrite(str(image),np.full((400,600,3),180,np.uint8))
            output=root/'calibration.json'
            callback=None
            first=True
            def register(name,fn):
                nonlocal callback
                callback=fn
            def key(delay):
                nonlocal first
                if first:
                    first=False
                    for x,y in POINTS:
                        callback(cv2.EVENT_LBUTTONDOWN,x,y,cv2.EVENT_FLAG_SHIFTKEY,None)
                    return -1
                return 13
            argv=['calibrate.py','--image',str(image),'--output',str(output)]
            with patch.object(sys,'argv',argv),patch.object(calibration,'ROOT',root), \
                 patch.object(cv2,'namedWindow'),patch.object(cv2,'setMouseCallback',side_effect=register), \
                 patch.object(cv2,'imshow'),patch.object(cv2,'getWindowProperty',return_value=1), \
                 patch.object(cv2,'waitKey',side_effect=key),patch.object(cv2,'destroyAllWindows'), \
                 contextlib.redirect_stdout(io.StringIO()):
                calibrate.main()
            data,_=load_profile(output)
            self.assertEqual(len(data['point_methods']),6)
            self.assertTrue(output.with_suffix('.raw.png').exists())
            self.assertTrue(output.with_suffix('.preview.png').exists())


if __name__=='__main__':unittest.main()
