import unittest
import cv2
import numpy as np
from auto_calibrate import detect_landmarks, measured_profile
from calibration import project

class AutoCalibrationTests(unittest.TestCase):
    def test_blue_layout_and_absolute_coordinates(self):
        image=np.full((900,1500,3),220,np.uint8)
        points=[[1250,200],[1250,700],[250,200],[250,700],[750,450]]
        for i,p in enumerate(points): cv2.circle(image,tuple(p),18 if i<4 else 24,(255,0,0),-1)
        for p in [(650,400),(850,500)]: cv2.circle(image,p,5,(255,0,0),-1)
        cv2.ellipse(image,(80,450),(45,45),0,-90,90,(255,0,0),-1)
        found,_,_=detect_landmarks(image)
        np.testing.assert_allclose(found,points,atol=.1)
        profile=measured_profile(found,[1500,900],390.144,933.45,135.128,207.645)
        actual=project(profile['matrix'],found)
        np.testing.assert_allclose(actual[0],[135.128,1141.095],atol=.001)
        np.testing.assert_allclose(actual[4],[330.2,674.37],atol=.001)
    def test_missing_dot_rejected(self):
        with self.assertRaises(ValueError): detect_landmarks(np.zeros((400,600,3),np.uint8))

if __name__=='__main__': unittest.main()
