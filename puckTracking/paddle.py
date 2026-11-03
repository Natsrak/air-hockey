"""HSV-only, manually seeded orange-mount tracker; never a physical paddle pose."""
import cv2
import numpy as np

DEFAULTS = dict(hue_tolerance=10, min_saturation=45, min_value=20,
                min_area_px2=25, max_jump_px=140, lost_timeout_s=1,
                exclude_padding_px=20)


class MountTracker:
    def __init__(self, options=None, red_ranges=None):
        self.red_ranges = red_ranges
        self.options = dict(DEFAULTS)
        self.options.update(options or {})
        for name, value in self.options.items():
            if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                raise ValueError('Invalid paddle option '+name)
        if self.options['hue_tolerance'] > 40 or max(self.options['min_saturation'],self.options['min_value']) > 255:
            raise ValueError('Invalid paddle HSV settings')
        self.clear()

    def clear(self):
        self.hue = self.center = self.area = self.contour = self.last_seen = None
        self.state = 'Click the visible paddle surface once'

    def _allowed_colors(self, hsv):
        if self.red_ranges is None:
            return np.full(hsv.shape[:2], 255, np.uint8)
        allowed = np.zeros(hsv.shape[:2], np.uint8)
        for band in self.red_ranges:
            allowed |= cv2.inRange(hsv, np.array(band['lower'], np.uint8), np.array(band['upper'], np.uint8))
        return allowed

    def _regions(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        delta = np.abs(hsv[:,:,0].astype(np.int16)-self.hue)
        delta = np.minimum(delta,180-delta)
        mask = np.uint8((delta <= self.options['hue_tolerance']) &
                        (hsv[:,:,1] >= self.options['min_saturation']) &
                        (hsv[:,:,2] >= self.options['min_value']))*255
        mask &= self._allowed_colors(hsv)
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        contours = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
        regions=[]
        for contour in contours:
            m=cv2.moments(contour)
            if m['m00'] >= self.options['min_area_px2']:
                center=np.array([m['m10']/m['m00'],m['m01']/m['m00']])
                regions.append((contour,center,m['m00']))
        return regions,mask

    def select(self, frame, click, now):
        x,y=map(int,click)
        if not 0 <= x < frame.shape[1] or not 0 <= y < frame.shape[0]:
            return False
        hsv=cv2.cvtColor(frame[max(0,y-3):y+4,max(0,x-3):x+4],cv2.COLOR_BGR2HSV)
        sample=hsv[(hsv[:,:,1]>=self.options['min_saturation']) & (hsv[:,:,2]>=self.options['min_value']) & (self._allowed_colors(hsv)>0)]
        if len(sample)<3:
            self.clear()
            self.state='No allowed color here: click exposed red paddle' if self.red_ranges else 'No saturated color here: click visible paddle surface'
            return False
        self.hue=int(np.argmax(np.bincount(sample[:,0],minlength=180)))
        regions,_=self._regions(frame)
        containing=[r for r in regions if cv2.pointPolygonTest(r[0],tuple(map(float,click)),False)>=0]
        if len(containing)!=1:
            self.clear()
            self.state='No clear allowed-color region here; try another exposed paddle part'
            return False
        self.contour,self.center,self.area=containing[0]
        self.last_seen=now
        self.state='PADDLE PROXY (not paddle center)'
        return True

    def update(self, frame, now):
        empty=np.zeros(frame.shape[:2],np.uint8)
        if self.hue is None:
            return None,empty
        regions,mask=self._regions(frame)
        if now-self.last_seen>self.options['lost_timeout_s']:
            self.state='PADDLE LOST: click paddle to reselect'
            return None,mask
        choices=[r for r in regions if np.linalg.norm(r[1]-self.center)<=self.options['max_jump_px']
                 and .35<=r[2]/self.area<=2.5]
        if len(choices)!=1:
            self.state='PADDLE LOST / AMBIGUOUS: do not infer paddle position'
            return None,mask
        self.contour,self.center,self.area=choices[0]
        self.last_seen=now
        self.state='PADDLE PROXY (not paddle center)'
        return self.contour,mask

    def excludes(self, candidate, contour):
        if contour is None:
            return False
        return cv2.pointPolygonTest(contour,(candidate['x_px'],candidate['y_px']),True)>=-self.options['exclude_padding_px']
