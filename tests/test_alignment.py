import copy
from dataclasses import replace
import unittest

import numpy as np

from tests.helpers import MOUNT, model, pair, profile
from yolop.wide_pose import WidePose, approved_wide, live_projection, pose


class WideApproval(unittest.TestCase):
    def test_registered_wide_profile_does_not_depend_on_narrow(self):
        p = profile()
        self.assertIsNotNone(approved_wide(p))
        p["road"] = {"unusable": True}
        self.assertIsNotNone(approved_wide(p))
        self.assertFalse(WidePose(p).ready)

    def test_camera_signature_and_sensor_must_match(self):
        for key, bad in (("control_approved",False),("sensor","ar0231"),("device","unknown"),
                        ("approval_revisions",{}),("wide",None)):
            with self.subTest(key=key):
                self.assertIsNone(approved_wide(dict(profile(),**{key:bad})))
        for key in ("K","revision","translation_m","distortion"):
            p = copy.deepcopy(profile())
            if key=="K":p["wide"][key][0][0]+=1
            elif key=="revision":p["wide"][key]="test"
            else:p["wide"][key][-1]+=.01
            self.assertIsNone(approved_wide(p))

    def test_pose_orientation_and_mount_limits(self):
        camera=WidePose(profile()).base
        np.testing.assert_allclose(live_projection(camera,model()).R_camera_to_vehicle,pose(MOUNT,"wide"))
        for bad in ((), (0.,.08,*MOUNT[2:]), (*MOUNT[:6],1.35)):
            self.assertIsNone(live_projection(camera,model(mount=bad)))
        self.assertIsNone(live_projection(camera,model(calibrated=False)))

    def test_live_angle_and_height_update_do_not_mutate_profile(self):
        p=WidePose(profile()).base
        mount = (.002,.021,*MOUNT[2:6],1.245)
        actual=live_projection(p,model(mount=mount))
        self.assertAlmostEqual(actual.translation_m[2],1.245)
        self.assertAlmostEqual(p.translation_m[2],1.22)
        np.testing.assert_allclose(actual.R_camera_to_vehicle,pose(mount,"wide"))
        self.assertLessEqual(actual.max_radius,.85)
        self.assertEqual(live_projection(replace(p,max_radius=.28),model()).max_radius,.28)

    def test_distortion_projection_round_trip(self):
        v=np.array([[6.,1.2],[8.,-1.7],[15.,3.8],[12.,-3.5]])
        for kind,d in (("pinhole",[0.]*5),("pinhole",[-.04,.02,0.,0.,0.]),("fisheye",[-.015,0.,0.,0.])):
            c=replace(WidePose(profile()).base,distortion=d,distortion_model=kind)
            uv=c.pixels(v,(640,400))
            np.testing.assert_allclose(c.ground(uv,(640,400)),v,atol=1e-5)

    def test_invalid_rays_and_unmeasured_region_never_count(self):
        c=replace(WidePose(profile()).base,max_radius=.30)
        self.assertTrue(np.isnan(c.pixels([[-1.,0.],[8.,6.],[0.,0.],[100.,0.]],(640,400))).all())
        self.assertTrue(np.isfinite(c.pixels([[10.,0.]],(640,400))).all())

    def test_missing_sensor_and_unexpected_image_size(self):
        for m in (model(sensor=""),model(sensor="ar0231"),model(can_valid=False)):
            w=WidePose(profile())
            self.assertIsNone(w.update(pair(m).wide,m,np.ones((400,640),np.uint8)))
            self.assertFalse(w.ready)
        w=WidePose(profile())
        self.assertIsNone(w.update(pair().wide,model(),np.zeros((402,640),np.uint8)))
        self.assertEqual("camera_geometry",w.reason)

    def test_missing_motion_can_only_preview(self):
        for bad in ((),(30.,0.,0.,0.,0.,0.),(6.,0.,0.,0.,0.,1.)):
            w=WidePose(profile())
            m=model(camera_motion=bad)
            self.assertIsNotNone(w.update(pair().wide,m,np.ones((400,640),np.uint8)))
            self.assertFalse(w.ready)
            self.assertIsNone(w.projector)
