"""Lean HSV puck + selected paddle-mount preview, optional saved mm calibration."""
import argparse
from pathlib import Path
import time
import cv2
import numpy as np
from diagnostics import load_settings,camera_args,DEFAULT_CONFIG
from nano.vision import Camera,analyze_red
from calibration import load_profile,DEFAULT_OUTPUT,project,draw_axes
from paddle import MountTracker


def make_paddle_tracker(settings):
    # Preserve the previously working click-sampled color tracker. The strict
    # global puck hue bands must not fragment the selected paddle surface.
    return MountTracker(settings.get('paddle'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run',action='store_true',help='Prepare one contact goal for gantry/trajectory.cpp; fake transport only')
    parser.add_argument('--shot-config',type=Path,default=Path(__file__).parent/'configs/dry_run.json')
    parser.add_argument('--show-rejected',action='store_true',help='Show orange outlines for rejected puck contours')
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--calibration',type=Path,help='Version-2 mm export; defaults to saved table_calibration.json if present')
    parser.add_argument('--seconds',type=float,help='Optional test duration after camera startup')
    args=parser.parse_args()
    if args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds<=0):
        parser.error('--seconds must be positive and finite')
    settings,_=load_settings(args.config)
    path=args.calibration or (DEFAULT_OUTPUT if DEFAULT_OUTPUT.exists() else None)
    profile=matrix=None
    if path is not None:
        profile,matrix=load_profile(path)
    shot=None
    if args.dry_run:
        if profile is None:
            raise ValueError('Dry-run needs a saved millimeter calibration')
        from shot_bridge import load_shot_settings,DryRunShot
        shot_settings,adapter=load_shot_settings(args.shot_config)
        if profile.get('rink_orientation')!=shot_settings['rink_orientation']:
            raise ValueError('Calibration and dry-run rink orientations disagree')
        shot=DryRunShot(shot_settings,adapter)
    frame_id=0
    mount=make_paddle_tracker(settings)
    camera=Camera(camera_args(settings))
    title='HSV red puck + paddle - click red paddle - q quits'
    click=None
    scale=1
    frame=None
    show_mask=False
    def choose(event,x,y,flags,param):
        nonlocal click
        if event==cv2.EVENT_LBUTTONDOWN:
            click=[x/scale,y/scale]
    try:
        camera.open()
        capture=camera.cap
        cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(title,choose)
        print('Click exposed red paddle once; x clears selection; m toggles its sampled-color mask; q quits.')
        print('Mount tracking is a visual proxy, not calibrated physical paddle position. No motor output.')
        if shot is not None:
            print('DRY RUN ONLY: p prepares a next-frame contact goal; r resets. No serial port is opened.')
            print('Purple rectangle/start cross are PROVISIONAL SIMULATED workspace/start, not measured paddle position.')
        started=time.monotonic()
        while args.seconds is None or time.monotonic()-started<args.seconds:
            frame=camera.read()
            now=time.monotonic()
            frame_id+=1
            if capture is not camera.cap:
                mount.clear()
                capture=camera.cap
            if profile is not None and list(frame.shape[1::-1])!=profile['image_size']:
                raise ValueError('Frame size changed: recalibrate; no silent rescaling')
            if click is not None:
                mount.select(frame,click,now)
                click=None
            contour,mask=mount.update(frame,now)
            candidates,_=analyze_red(frame,settings['hsv'])
            eligible=[c for c in candidates if c['accepted'] and not mount.excludes(c,contour)]
            if shot is not None:
                puck_mm=None
                if len(eligible)==1:
                    puck_mm=project(matrix,[[eligible[0]['x_px'],eligible[0]['y_px']]])[0].tolist()
                observation=dict(frame_id=frame_id,receipt_monotonic_s=now,puck_table_mm=puck_mm)
                report=shot.consume(observation,contour is not None,time.monotonic())
                if report is not None:
                    try:
                        print('Saved contact-goal dry run:',shot.save(),flush=True)
                    except OSError as error:
                        print('Contact goal processed but report save failed:',error,flush=True)
                    print(shot.status,flush=True)
            shown=frame.copy()
            if matrix is not None:
                draw_axes(shown,matrix)
                if shot is not None:
                    shot.overlay(shown,matrix)
            eligible_ids={c['id'] for c in eligible}
            for item in candidates:
                passed=item['id'] in eligible_ids
                if passed or args.show_rejected:
                    cv2.drawContours(shown,[item['contour']],-1,(0,255,0) if passed else (0,165,255),2)
            if contour is not None:
                cv2.drawContours(shown,[contour],-1,(255,255,0),3)
                loc=tuple(np.int32(mount.center))
                cv2.circle(shown,loc,4,(255,255,0),-1)
                cv2.putText(shown,'PADDLE PROXY',loc,cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,0),2)
            if len(eligible)==1:
                puck=eligible[0]
                label='Puck candidate'
                if matrix is not None:
                    position=project(matrix,[[puck['x_px'],puck['y_px']]])[0]
                    label+=' X={:.1f} Y={:.1f} mm'.format(*position)
                else:
                    label+=' (uncalibrated)'
            elif len(eligible)>1:
                label='Ambiguous red objects: no puck selected'
            else:
                label='Puck not detected'
            scale=min(1,1200/shown.shape[1],700/shown.shape[0])
            shown=cv2.resize(shown,None,fx=scale,fy=scale)
            lines=[label,mount.state]
            if shot is not None:
                lines.extend([shot.status,'CONTACT GOAL ONLY: arrow is heading, not path; gantry/trajectory.cpp plans motion. NO MOTORS'])
            panel=np.zeros((max(70,30*len(lines)+10),shown.shape[1],3),np.uint8)
            for i,line in enumerate(lines):
                cv2.putText(panel,line,(8,25+30*i),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1)
            cv2.imshow(title,np.vstack([shown,panel]))
            if show_mask:
                cv2.imshow('Selected mount HSV mask',cv2.resize(mask,None,fx=scale,fy=scale))
            key=cv2.waitKey(1)&255
            if key in (ord('q'),27) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                break
            if key==ord('p') and shot is not None:
                shot.trigger(frame_id,time.monotonic())
            if key==ord('r') and shot is not None:
                shot.reset()
            if key==ord('x'):
                mount.clear()
            if key==ord('m'):
                show_mask=not show_mask
                if not show_mask:
                    cv2.destroyWindow('Selected mount HSV mask')
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError,ValueError,RuntimeError,KeyError,cv2.error) as error:
        raise SystemExit(str(error))
