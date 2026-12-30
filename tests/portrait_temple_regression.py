"""Calibrated temple refits must preserve root tangents and both eyes."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "create_metahuman"))
import portrait_temple as fit


def data(side="L"):
    cam = dict(at=[0, 0, -100], right=[1, 0, 0], down=[0, 1, 0], ahead=[0, 0, 1],
               focal=1000, principal=[200, 200])
    view = dict(camera=cam, role="primary", side=side, outer=[[150, 200], [250, 200]])
    support = dict(view, role="support", camera=dict(cam, at=[0.35, 0, -100]))
    xyz = np.zeros((60, 35, 3), dtype="<f4")
    xyz[..., 0] = np.linspace(6, 8, 60)[:, None] * (1 if side == "L" else -1)
    xyz[..., 1] = np.linspace(-10, 4, 35)
    ref = [dict(level=y, reference=[0.63, 0.74, 0.87]) for y in np.linspace(-0.65, 0.26, 7)]
    return xyz, view, [support], ref


def clear(x):
    return np.zeros(len(x), bool)


class Temple(unittest.TestCase):
    def test_only_a_common_small_socket_translation_justifies_requery(self):
        import copy
        import unreal_portrait_appearance as api
        home=dict(lod=0,eyes={s:dict(translation=[x,0.,0.],rotation=[1.,0.,0.,0.],material=dict(iris=1.))
                          for s,x in zip('LR',[-3.,3.])},lights=dict(key=dict(position=[0.,40.,0.],power=1.)))
        self.assertFalse(api.transient_registration(home,home))
        moved=copy.deepcopy(home)
        for eye in moved['eyes'].values():
            eye['translation'][2]-=.002
        self.assertTrue(api.transient_registration(home,moved))
        moved['lights']['key']['power']=1.001
        self.assertFalse(api.transient_registration(home,moved))
        moved['lights']['key']['power']=1.
        moved['eyes']['R']['material']['iris']=.99
        self.assertFalse(api.transient_registration(home,moved))
        moved['eyes']['R']['material']['iris']=1.
        moved['eyes']['R']['translation'][2]=0.
        self.assertFalse(api.transient_registration(home,moved))

    def test_matched_not_mirrored(self):
        for side in ("R", "L"):
            original, first, others, ref = data(side)
            result, stats = fit.refit(original, first, others, ref, collisions=clear)
            np.testing.assert_array_equal(original[:, :2], result[:, :2])
            np.testing.assert_array_equal(original[..., 2], result[..., 2])
            self.assertEqual(stats["unmoved"], 0)
            for before, after, row in zip(stats["before"], stats["after"], ref):
                for b, a, t in zip(before["x"], after["x"], row["reference"]):
                    self.assertLess(abs(a - t), abs(b - t))

    def test_complete_segments(self):
        xy = np.repeat([[[0.6, -1.], [1.0, 1.]]], 12, 0)
        np.testing.assert_allclose(fit.bands(xy, [0.])[0]["x"], [0.8] * 3)
        xy[:, 1, :] = [0.15, 1.]
        self.assertTrue(fit._blocked(xy, 0.).all())

    def test_collision_fallback(self):
        xyz, p, support, ref = data()
        hit = lambda x: (x[..., 0] > 8.001).any(1)
        result, stats = fit.refit(xyz, p, support, ref, collisions=hit)
        self.assertFalse(hit(result).any())
        self.assertGreater(stats["unmoved"], 0)
        np.testing.assert_array_equal(result[-1], xyz[-1])

    def test_reject_stale_or_unobserved(self):
        xyz, p, support, ref = data()
        for other in ([], [p], [dict(support[0], side="R")]):
            with self.assertRaises(ValueError):
                fit.refit(xyz, p, other, ref, collisions=clear)
        for invalid in (ref[::-1], ref[:2], [dict(r, reference=[.8, .7, .9]) for r in ref]):
            with self.assertRaises(ValueError):
                fit.refit(xyz, p, support, invalid, collisions=clear)
        with self.assertRaises(ValueError):
            fit.refit(xyz, p, support, ref, collisions=lambda x: np.ones(len(x), bool))


    def test_matched_matte_calibrates_exterior_only(self):
        import portrait_temple_review as survey
        _, anchors, _, _ = data()
        x = np.arange(.08,1.12,.001)
        original = np.zeros((2, len(x), 3))
        original[:,:,1] = 50
        samples = {k:original.copy() for k in survey.TAGS}
        for tag in ("control","repeat","restored"):
            samples[tag][0,(x>.6)&(x<.70),0] = 50
        for tag in ("candidate","again"):
            samples[tag][0,(x>.6)&(x<.78),0] = 50
        ref = [dict(level=y, reference=[.61,.69,.79]) for y in (-.20,.10)]
        photo = np.tile(np.linspace(.6,.81,101),(2,1))
        obs = survey.assess(samples,x,anchors,ref,photo)
        self.assertEqual(obs[0]["tests"]["width"]["status"],"improved")
        self.assertEqual(obs[0]["tests"]["outer"]["status"],"improved")
        self.assertEqual(obs[1]["status"],"unobserved")
        corrected = survey.correction(ref,obs)
        self.assertGreater(corrected[0]["reference"][2],.79)
        self.assertEqual(corrected[1],ref[1])
        samples.pop("restored")
        with self.assertRaises(ValueError):
            survey.assess(samples,x,anchors,ref,photo)

    def test_tint_keeps_base_and_rolls_back_partial_failure(self):
        import unreal_portrait_appearance as api
        from types import SimpleNamespace
        value = "Iris Primary Color Value"
        sat = "Iris Global Saturation"
        class Material(dict):
            get_scalar_parameter_value = dict.__getitem__
            set_scalar_parameter_value = dict.__setitem__
        base = {s:{value:.75,sat:1.27} for s in "LR"}
        mats = {3:Material(base["L"]),4:Material(base["R"])}
        face = SimpleNamespace(get_material=mats.get)
        controls = {"L":{value:.9},"R":{sat:1.372,value:.86}}
        receipt = dict(controls=controls,checks={s:{"eligible":True} for s in "LR"},role="primary",
                       status="measured_primary",applied=False,coverage=dict(restored=True,original_maps=True,frames=6))
        receipt["approval"] = api._stamp(receipt)
        state = api.apply_tint(face,receipt,base,lambda:True)
        self.assertEqual(mats[4][sat],1.372)
        self.assertEqual(mats[3][sat],1.27)
        api.release_tint(state,lambda:True)
        self.assertEqual(mats[3],base["L"])
        self.assertEqual(mats[4],base["R"])
        mats[4][sat]=.6
        with self.assertRaises(ValueError):
            api.apply_tint(face,receipt,base,lambda:True)
        self.assertEqual(mats[3],base["L"])
        self.assertEqual(mats[4][sat],.6)
        receipt["controls"]["L"][sat]=1.
        with self.assertRaises(ValueError):
            api.verify_tint(receipt)

    def test_camera_replay_requires_two_registered_frames_and_a_rigid_shift(self):
        import unreal_portrait_appearance as api
        from types import SimpleNamespace
        env = SimpleNamespace(Vector=lambda x,y,z:SimpleNamespace(x=x,y=y,z=z))
        class Lamp:
            p = env.Vector(.002,1.,0.)
            def get_actor_label(self):return "key"
            def get_actor_location(self):return self.p
            def set_actor_location(self,p,*_):self.p=p
        key = Lamp()
        station = dict(shift_cm=[0,0,0],source="source",origin=[0,5,0],relative={"key":[0,1,0]},world={})
        registered = dict(views={"primary":station},assembly="actor")
        camera = dict(role="primary",at=[0,5,0],focal=5.)
        target = dict(shift_cm=[0,0,0],at=[0,5,0],source="source",camera=api._stamp(camera),
                      assembly="actor",body="body",pose="head",frames={"f":1,"r":2},lights=["key"])
        proof = dict(assembly="actor",registration=api._stamp(registered),views={"primary":target})
        mount = dict(station,camera=dict(camera,at=[.002,5,0]),shift_cm=[.002,0,0],
                     pose="head",body="body",assembly="actor")
        result = api.stabilize(env,mount,registered,proof,[key])
        self.assertEqual(result["camera"],camera)
        self.assertEqual(key.p.x,0)
        mount["camera"]["at"]=[.02,5,0]
        with self.assertRaises(ValueError):
            api.stabilize(env,mount,registered,proof,[key])
        target["frames"].pop("r")
        with self.assertRaises(ValueError):
            api.stabilize(env,result,registered,proof,[key])

    def test_transient_serial_does_not_change_archive_requirements(self):
        import unreal_portrait_appearance as api
        expected = dict(label="tail",token="token",visible=True,curves=81,archive="sha",
                        transferred=True,material="/Transient_2.Collection_5.MI_Groom")
        changed = dict(expected,material="/Transient_4.Collection_9.MI_Groom")
        self.assertEqual(api.tail_binding(expected,changed)["curves"],81)
        with self.assertRaises(ValueError):
            api.tail_binding(expected,dict(changed,archive="wrong"))


if __name__ == "__main__":
    unittest.main()
