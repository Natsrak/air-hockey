"""Automatic blue-circle calibration with explicit review before saving; no motors."""
import argparse
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import cv2
import numpy as np
from calibration import build_profile, project, draw_axes, DEFAULT_OUTPUT, scoped_output, NAMES
from diagnostics import load_settings, camera_args, DEFAULT_CONFIG
from nano.vision import Camera


def detect_landmarks(frame, min_saturation=25):
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,np.array([85,min_saturation,10]),np.array([145,255,255]))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    candidates=[]
    total=frame.shape[0]*frame.shape[1]
    for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]:
        area=cv2.contourArea(contour)
        perimeter=cv2.arcLength(contour,True)
        if not total*.000025 < area < total*.015 or perimeter<=0: continue
        (cx,cy),radius=cv2.minEnclosingCircle(contour)
        circularity=4*np.pi*area/(perimeter*perimeter)
        coverage=area/(np.pi*radius*radius) if radius else 0
        _,_,w,h=cv2.boundingRect(contour)
        if circularity<.65 or coverage<.70 or min(w,h)/max(w,h)<.55: continue
        m=cv2.moments(contour)
        candidates.append(dict(point=[m['m10']/m['m00'],m['m01']/m['m00']],area=area))
    # Larger disks take priority over small neutral-zone dots; geometry decides the set.
    candidates=sorted(candidates,key=lambda c:c['area'],reverse=True)[:16]
    best=None
    for indices in itertools.combinations(range(len(candidates)),4):
        group=sorted(indices,key=lambda i:candidates[i]['point'][0])
        left=sorted(group[:2],key=lambda i:candidates[i]['point'][1])
        right=sorted(group[2:],key=lambda i:candidates[i]['point'][1])
        order=right+left
        p=np.float32([candidates[i]['point'] for i in order])
        polygon=p[[0,1,3,2]]
        if not cv2.isContourConvex(polygon) or abs(cv2.contourArea(polygon))<total*.08: continue
        areas=np.array([candidates[i]['area'] for i in order])
        if max(areas)/min(areas)>3: continue
        transform=cv2.getPerspectiveTransform(p,np.float32([[0,1],[1,1],[0,0],[1,0]]))
        for k,c in enumerate(candidates):
            if k in indices or cv2.pointPolygonTest(polygon,tuple(c['point']),False)<=0: continue
            normalized=project(transform,[c['point']])[0]
            error=np.linalg.norm(normalized-[.5,.5])
            if error>.08 or c['area']<.7*np.median(areas): continue
            score=error+.01*np.std(areas)/np.mean(areas)-.01*abs(cv2.contourArea(polygon))/total
            if best is None or score<best[0]: best=(score,p.tolist()+[c['point']])
    if best is None: raise ValueError('No consistent five-dot layout found; ensure all dots are clear or use click-assisted calibrate.py')
    return best[1],mask,candidates


def measured_profile(points,size,width,length,side,end):
    if min(width,length,side,end)<=0 or not np.isfinite([width,length,side,end]).all():
        raise ValueError('Measurements must be positive and finite')
    targets=np.float32([[side,end+length],[side+width,end+length],[side,end],[side+width,end]])
    matrix=cv2.getPerspectiveTransform(np.float32(points[:4]),targets)
    origin=project(np.linalg.inv(matrix),[[0,0]])[0]
    profile=build_profile(list(points)+[origin.tolist()],size,width,length)
    profile['method']='automatic blue-circle layout; measured wall offsets; center independently checked'
    profile['point_methods']=['automatic blue circle']*5+['inferred from measured wall offsets']
    profile['measured_side_offset_mm']=side
    profile['measured_end_offset_mm']=end
    profile['table_width_mm']=2*side+width
    profile['table_length_mm']=2*end+length
    expected=np.array([side+width/2,end+length/2])
    measured=project(profile['matrix'],[points[4]])[0]
    profile['center_expected_mm']=expected.tolist()
    profile['center_measured_mm']=measured.tolist()
    profile['center_error_xy_mm']=(measured-expected).tolist()
    return profile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--measurements',type=Path,default=Path(__file__).parent/'configs/rink_measurements.json')
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--image',type=Path)
    parser.add_argument('--width-mm',type=float,default=None,help='zone-dot spacing across width')
    parser.add_argument('--length-mm',type=float,default=None,help='zone-dot spacing along length')
    parser.add_argument('--side-offset-mm',type=float,default=None)
    parser.add_argument('--end-offset-mm',type=float,default=None)
    args=parser.parse_args()
    measurements=json.loads(args.measurements.read_text())
    if measurements.get('version') != 1 or measurements.get('units') != 'mm':
        raise ValueError('Use version-1 millimeter rink measurements')
    zone=measurements['zone_dots']
    for argument,key in [('width_mm','width_spacing_mm'),('length_mm','length_spacing_mm'),('side_offset_mm','side_offset_mm'),('end_offset_mm','end_offset_mm')]:
        if getattr(args,argument) is None: setattr(args,argument,float(zone[key]))
    output=scoped_output(args.output)
    settings,_=load_settings(args.config)
    camera=Camera(camera_args(settings))
    title='Automatic calibration - SPACE detect/retry - ENTER save - q cancel'
    frame=None
    frozen=False
    data=None
    points=[]
    message='SPACE freezes and detects five blue circles; no motors.'
    try:
        if args.image:
            frame=cv2.imread(str(args.image))
            if frame is None: raise ValueError('Cannot read image')
        else: camera.open()
        cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
        detect=bool(args.image)
        while True:
            if not frozen and not args.image: frame=camera.read()
            if detect:
                frozen=True
                detect=False
                data=None
                points=[]
                try:
                    points,_,_=detect_landmarks(frame)
                    data=measured_profile(points,frame.shape[1::-1],args.width_mm,args.length_mm,args.side_offset_mm,args.end_offset_mm)
                    message='Center error X={:.1f} Y={:.1f} mm; inspect ALL labels, ENTER saves'.format(*data['center_error_xy_mm'])
                    print(message,flush=True)
                except (ValueError,cv2.error) as error: message=str(error)
            shown=frame.copy()
            if data is not None:
                draw_axes(shown,data['matrix'])
                for p,name in zip(points,NAMES[:5]):
                    loc=tuple(np.int32(p))
                    cv2.circle(shown,loc,12,(0,255,0),2)
                    cv2.putText(shown,name,loc,cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
                border=project(np.linalg.inv(data['matrix']),[[0,0],[data['table_width_mm'],0],[data['table_width_mm'],data['table_length_mm']],[0,data['table_length_mm']]])
                cv2.polylines(shown,[np.int32(border)],True,(255,0,255),2)
            scale=min(1,1200/shown.shape[1],680/shown.shape[0])
            display=cv2.resize(shown,None,fx=scale,fy=scale)
            panel=np.zeros((65,display.shape[1],3),np.uint8)
            cv2.putText(panel,message,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1)
            cv2.putText(panel,'SPACE detect/retry | r live | ENTER save | q cancel',(8,48),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
            cv2.imshow(title,np.vstack([display,panel]))
            key=cv2.waitKey(20)&255
            if key in (27,ord('q')) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1: break
            if key==ord(' '): detect=True
            if key==ord('r') and not args.image: frozen=False;data=None;points=[]
            if key in (10,13) and data is not None:
                data['measurements_source']=str(args.measurements.resolve())
                data['camera']=vars(camera_args(settings))
                data['created_utc']=datetime.now(timezone.utc).isoformat()
                output.parent.mkdir(parents=True,exist_ok=True)
                for suffix,pixels in [('.raw.png',frame),('.preview.png',shown)]:
                    if not cv2.imwrite(str(output.with_suffix(suffix)),pixels): raise OSError('Image save failed')
                output.write_text(json.dumps(data,indent=2)+'\n')
                print('Saved',output,flush=True)
                break
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__=='__main__':
    main()
