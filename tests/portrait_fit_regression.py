"""Exercise the actual reversible portrait worker without Unreal or proprietary assets."""
import json
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'create_metahuman'))
import portrait_fit as fit
import portrait_fit_surface as surface
import portrait_profile as profile
import portrait_appearance as appearance
import portrait_support as support


def camera():
    return dict(at=[0,0,-10],right=[1,0,0],down=[0,1,0],ahead=[0,0,1],focal=400.)


def view(vertices, regions, role='primary', name=None):
    return dict(name=name or role,role=role,camera=camera(),camera_checked=True,hair_clear=True,
                regions=regions,target=fit.project(vertices,camera()).tolist())


def receipt(v):
    v['captures'] = [dict(id=str(i),camera=deepcopy(v['camera']),light='fixed',pose='rest',
                          quality='same') for i in range(4)]


def paired():
    return dict(reference=[0.,0.],control=[4.,5.],repeat=[4.1,5.1],
                candidate=[2.,3.],again=[2.1,3.1])


class SupportLighting(unittest.TestCase):
    def fixture(self):
        view = dict(role="support")
        row = dict(view=view, raw={"lid":.22}, trial={"eye_optics":{"Iris Global Saturation":1.12}})
        scene = support.Session(row,"stage","child","v",{},[])
        b = dict(row=support.stamp(row), camera=support.stamp(view), stage="stage",
                 dna="child", fields="v", index=1, side="L", pose=support.stamp([row["raw"],{}]),
                 lips=dict(lips=.9), reduced=dict(lips=.88), trial_only=True,
                 light=dict(position=[2,2,2],intensity=2.,specular=0),
                 gains=[.85,1.3,1.6], layers=dict(lip=.72),reduced_layers=dict(lip=.704))
        trial = dict(binding=b,token=support.stamp(b))
        anchors = ("control","repeat","raw","restored")
        tags = ("control","repeat","candidate","again","raw","restored","reduced","confirm")
        labels = ["balanced_bounce_"+k for k in tags]
        frames = {name:support.stamp(name) for name in labels}
        zones=("cheekL","underEyeL","cheekR","underEyeR","nose","upperLip","lowerLip")
        display={zone:dict(reference=[100.,80.,60.],observed=True) for zone in zones}
        samples,masks={},{}
        for anchor in anchors:
            shots=[{} for _ in labels]
            masks[anchor]={}
            for zone in zones:
                rgb=[[110.,90.,70.],[110.,90.,70.],[104.,84.,64.],[104.,84.,64.],
                     [115.,95.,75.],[115.,95.,75.],[103.,83.,63.],[103.,83.,63.]]
                if zone=="upperLip":
                    rgb[2][0]=rgb[3][0]=112.
                if zone=="underEyeR" and anchor=="repeat":
                    rgb[4][0]=110.
                    rgb[5][0]=rgb[6][0]=rgb[7][0]=111.
                for shot,color in zip(shots,rgb):
                    shot[zone]=dict(rgb=color,highlight=0.,fine_rms=1.)
                if "Lip" not in zone:
                    masks[anchor][zone]=dict(observed=True,reference=display[zone]["reference"],
                                             native_pixels=100,native_total=100,rgb=rgb)
            samples[anchor]=shots
        options={}
        for name,ids in [("retained",(0,1,2,3,4,5)),("reduced",(0,1,6,7,4,5))]:
            item=support.measure(trial,display,samples,ids,skin=masks)
            item.update(controls=b["lips" if name=="retained" else "reduced"],
                        exposure_order=[labels[j] for j in ids])
            options[name]=item
        report=dict(trial,frames=frames,options=options,native_verified=True,
                    locked_except_lights_and_lips=True,applied=False,restored=True,
                    passed_numeric=False,eligible=None)
        pairs=[["balanced_bounce_raw","balanced_bounce_restored"],
               ["bounce_control","bounce_repeat"],["support_control","support_repeat"]]
        names=set(options["reduced"]["exposure_order"]) | {k for pair in pairs for k in pair}
        high={pair[1] for pair in pairs} | {labels[6],labels[7]}
        q={name:dict(count=100,quartiles=[105.,111. if name in high else 110.,118.]) for name in names}
        report["independent_repeats"]=dict(region="underEyeR",channel="R",pairs=pairs,
            frames={k:frames.get(k,support.stamp(k)) for k in names},
            receipts={k:support.stamp("receipt"+k) for k in names},
            anchors={"repeat":dict(rect=[0,0,10,10],samples=q)},
            cosmetic_hits={k:dict(pixels=100,hits=100,affected=0) for k in pairs[2]})
        return report, scene

    def test_strict_veto_and_explicit_review_are_separate(self):
        report,_=self.fixture()
        self.assertIsNone(support.lighting_choice(report))
        choice=support.lighting_choice(report,reviewed_token=report["token"])
        self.assertFalse(choice["numeric_acceptance"])
        self.assertEqual(choice["name"],"reduced")
        self.assertEqual(len(choice["strict_holds"]),2)
        self.assertEqual(len(choice["reviewed_frames"]),3)
        with self.assertRaises(ValueError):
            support.lighting_choice(report,reviewed_token="other")

    def test_every_registered_repeat_must_cross_the_same_midpoint(self):
        report,_=self.fixture()
        for change in ("boundary","coverage","cosmetics"):
            witness=deepcopy(report["independent_repeats"])
            station=witness["anchors"]["repeat"]["samples"]["support_repeat"]
            if change=="boundary":
                station["quartiles"][1]=110.
            elif change=="coverage":
                station["count"]-=1
            else:
                witness["cosmetic_hits"]["support_control"]["affected"]=1
            self.assertFalse(support.check_repeat_gate(dict(report,independent_repeats=witness)))

    def test_signed_review_cannot_hide_a_second_defect(self):
        report,_=self.fixture()
        patch=report["options"]["reduced"]["stations"]["control"]["nose"]
        patch["rgb"][2][0]=patch["rgb"][3][0]=130.
        patch["channels"]["R"]=support.compare_codes([10,10,30,30])
        patch["vs_original"]["R"]=support.compare_codes([15,15,30,30])
        with self.assertRaises(ValueError):
            support.lighting_choice(report,reviewed_token=report["token"])

    def test_reviewed_iris_is_the_only_allowed_row_change(self):
        report,scene=self.fixture()
        b=report["binding"]
        key="Iris Global Saturation"
        scene.iris=dict(variable=key,dna="child",version="v",proof=support.stamp("iris"),
                        original=1.120000004,value=1.21)
        scene.row["trial"]["eye_optics"][key]=1.21
        prior=deepcopy(scene.row)
        self.assertTrue(support.verified_row(scene,b))
        self.assertEqual(prior,scene.row)
        scene.row["raw"]["lid"]+=.01
        self.assertFalse(support.verified_row(scene,b))
        scene.row=deepcopy(prior)
        scene.iris["version"]="earlier"
        self.assertFalse(support.verified_row(scene,b))

    def test_camera_and_lamp_rollback_after_rejected_intensity(self):
        from types import SimpleNamespace
        report,scene=self.fixture()
        lamp=SimpleNamespace(intensity=2.,color=SimpleNamespace(r=1.,g=1.,b=1.))
        lamp.set_light_color=lambda v,srgb:setattr(lamp,"color",v)
        lamp.set_intensity=lambda v:setattr(lamp,"intensity",2. if v==2. else .01)
        lamp.get_light_color=lambda:lamp.color
        lamp.is_visible=lambda:True
        lamp.get_editor_property=lambda key:0.
        scene.lamps.append(SimpleNamespace(get_actor_label=lambda:"Portrait diffuse bounce",
                                           get_component_by_class=lambda cls:lamp))
        ue=SimpleNamespace(LinearColor=lambda r,g,b,a:SimpleNamespace(r=r,g=g,b=b),RectLightComponent=None)
        original=deepcopy(scene.row)
        weights=[]
        def adjust(controls):
            weights.append(controls)
            return report["binding"]["layers" if controls["lips"]==.9 else "reduced_layers"]
        choice=support.lighting_choice(report,reviewed_token=report["token"])
        with self.assertRaises(ValueError):
            support.preview_lighting(ue,scene,choice,report,adjust)
        self.assertEqual(scene.lease,{})
        self.assertEqual(scene.row,original)
        self.assertEqual(lamp.intensity,2.)
        self.assertEqual((lamp.color.r,lamp.color.g,lamp.color.b),(1.,1.,1.))
        self.assertEqual(weights,[dict(lips=.88),dict(lips=.9)])


class RegisteredPigment(unittest.TestCase):
    def fixture(self):
        import hashlib

        def stamp(item):
            return hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()

        before = dict(lipUpper=.8, lipLower=.9, linerL=.7)
        after = dict(before, lipUpper=.72, lipLower=.81)
        row = dict(view=dict(role="support"), makeup=dict(zones=before), dna="child")
        b = dict(row=stamp(row), camera=stamp(row["view"]), parent="source", dna="child",
                 index=1, source="ref", fields="v1", scale=.9, original=before, candidate=after)
        labels = ("control", "repeat", "candidate", "again", "restore")
        lips = ("lowerLip", "upperLip")
        targets = {k:dict(observed=True, reference=[115., 55., 45.]) for k in lips}
        paired = dict(reference="ref", camera=b["camera"], optical=dict(
            measured=dict(display_rgb=targets), camera=dict(matched=True, stable=dict(mouth=True))))
        fit = dict(parent="source", dna="child", materials=dict(version="v1"),
                   correctives=dict(registered=dict(support_1=paired)))
        groups = lips+("nose", "underEyeL", "underEyeR", "cheekL", "cheekR")
        source = {k:dict(hits=20, pixels=20, affected=20 if k in lips else 0) for k in groups}
        ctrl, change = [100., 30., 20.], [118., 45., 35.]
        station = {k:dict(rgb=[ctrl, ctrl, change, change, ctrl] if k in lips else [ctrl]*5) for k in groups}
        trial = dict(status="trial_only", geometry_change=False, binding=b, token=stamp(b),
                     observations=dict(control=deepcopy(source), repeat=deepcopy(source)))
        report = dict(trial=trial, dna="child", version="v1", restored=True, locked=True, applied=False,
                      frames={"lip_"+k:stamp(k) for k in labels}, captures=list(labels),
                      layers={k:dict(after if k in labels[2:4] else before) for k in labels},
                      stations=dict(control=deepcopy(station), repeat=deepcopy(station)))
        return fit, row, report

    def test_support_only_signed_pigment(self):
        fit, row, report = self.fixture()
        result = appearance.support_lips(fit, row, 1, report)
        self.assertEqual(result["controls"], {"lips":.9})
        self.assertIn("repeat/lowerLip/R", result["crossed"])
        self.assertIsNone(appearance.support_lips(fit, row, 0, report))
        report["layers"]["again"]["linerL"] = .6
        with self.assertRaises(ValueError):
            appearance.support_lips(fit, row, 1, report)

    def test_disagreeing_channel_spill_and_incomplete_restore(self):
        for region, frame in (("lowerLip", 2), ("cheekL", 3), ("upperLip", 4)):
            fit, row, report = self.fixture()
            report["stations"]["repeat"][region]["rgb"][frame] = [95., 42., 39.]
            self.assertIsNone(appearance.support_lips(fit, row, 1, report))
        fit, row, report = self.fixture()
        report["trial"]["observations"]["control"]["nose"]["affected"] = 1
        self.assertIsNone(appearance.support_lips(fit, row, 1, report))


class BrowRelease(unittest.TestCase):
    def request(self):
        name = "FACIAL_R_12IPV_ForeheadMid17"
        xyz = np.zeros((10, 3))
        motion = xyz.copy()
        motion[:6, 1] = -.1
        samples = {
            k: dict(indices=np.tile([j, j+1, j+2], (17, 1)),
                    weights=np.tile([.1, .2, .7], (17, 1)))
            for k, j in (("outer", 0), ("crest", 3), ("inner", 6))}
        return dict(side="R", camera=dict(camera(), trust=1.), vertices=xyz,
                    frames=[dict(id=str(j), axis=[0., 1.], hits=samples,
                                 heights=dict(outer=90.+.1*j, crest=91., inner=86.)) for j in (1, 2)],
                    reference=dict(outer=97., crest=97.), original={},
                    layer=dict(tag="brow.R", joint_offsets={name: [0., .1, 0.]}),
                    response={name: motion}, current={name: [0., .1, 0.]},
                    protect=[9], allowed={name})

    def test_only_protected_rollback_can_reach_trial(self):
        data = self.request()
        result = appearance.release_brow(**data)
        self.assertEqual(result["status"], "trial_only")
        self.assertEqual(result["joint_offsets"], {})
        self.assertFalse(result["native_verified"])
        self.assertEqual(len(data["current"]), 1)
        np.testing.assert_allclose(np.array(result["gain"])[:, 0], 4.)
        motion = next(iter(data["response"].values()))
        for i in (6, 9):
            motion[i, 0] = .005
            self.assertEqual(appearance.release_brow(**data)["status"], "held")
            motion[i, 0] = 0.
        data["allowed"] = set()
        self.assertEqual(appearance.release_brow(**data)["status"], "held")

    def test_infill_keeps_opposite_side_and_occupied_roots_untouched(self):
        # A low ridge with two usable adjacent fibres, one occluded and
        # one over the opposite brow, on both exposures.
        paths = np.array([[[.21, 97.], [0., 95.]], [[.54, 99.], [.18, 98.]],
                          [[.43, 97.], [0., 96.]], [[.41, 97.], [.09, 96.]],
                          [[.77, 97.], [.1, 96.]], [[.19, 97.], [.1, 96.]]])
        data = dict(side="R", sides=list("RRLRRR"), roots_cm=np.zeros((6, 3)),
                    traces=np.stack([paths, paths]), target=[97., 97.],
                    measured=[[91., 92.], [91.2, 91.8]],
                    blocked=np.array([False, False, False, True, False, False]))
        data["roots_cm"][1:5, 0] = [.15, .2, .4, .45]
        result = appearance.brow_infill(**data)
        self.assertEqual(result["indices"], [0, 1])
        self.assertFalse(result["shared"])
        self.assertEqual(appearance.brow_infill(**data, active=True)["status"], "held")
        data["traces"][1, 0, 1, 0] = .08
        self.assertEqual(appearance.brow_infill(**data)["status"], "held")
        data["measured"][1][1] = 100.
        self.assertEqual(appearance.brow_infill(**data)["status"], "held")

    def test_conflicting_repeat_or_changed_parent_cannot_release(self):
        data = self.request()
        data["frames"][1]["heights"]["outer"] = 98.
        self.assertEqual(appearance.release_brow(**data)["status"], "held")
        data["frames"][1]["heights"]["outer"] = 95.
        self.assertEqual(appearance.release_brow(**data)["status"], "held")
        data = self.request()
        next(iter(data["current"].values()))[1] = .09
        with self.assertRaises(ValueError):
            appearance.release_brow(**data)


class ProfileRegistration(unittest.TestCase):
    def fixture(self, side="R", mirrored=False):
        # Synthetic Y-up dimensions and independently specified pinhole camera.
        s = 1 if side == "L" else -1
        xyz = np.array([[7*s, -2, 1], [8*s, 1, -1], [7*s, 4, .4],
                        [4*s, 3.5, 8], [2*s, -2, 9], [0, .8, 11.5]])
        j = {side+"_Ear": [7*s, 1, 0], side+"_Eye": [3*s, 3, 8],
             "C_LipUpper": [0, -2., 10], "C_LipLower": [0, -2.4, 10]}
        mesh = "head_lod0_mesh"
        labels = {"crv_ear_outer_helix": dict(mesh=mesh, vIDs=[2, 1, 0]),
                  "pt_eye_corner_outer": dict(mesh=mesh, vID=3),
                  "pt_mouth_corner": dict(vID=4)}
        native = {k+"_"+side.lower(): value for k, value in labels.items()}
        yaw = -73*s
        angle = np.deg2rad(yaw)
        c, t = np.cos(angle), np.sin(angle)
        basis = np.array([[c, t, 0], [0, 0, -1], [t, -c, 0]])
        expected = {"Ear": j[side+"_Ear"], "Ear2": xyz[2], "EyeCornerOuter": xyz[3],
                    "tip": xyz[5], "LipCorner": xyz[4], "Ear4": xyz[0],
                    "pupil": [3*s, 3, 9.22], "lipSeam": [0, -2.2, 10.6]}
        observed = {}
        for name, pos in expected.items():
            q = basis@(np.asarray(pos)[[0, 2, 1]]-[0, 5, 1]) + [0, 0, 80]
            x, y = 210 + q[:2]*1120/q[2]
            observed[name] = [420-x if mirrored else x, y, 2.]
        landmarks = np.zeros((478, 2))
        landmarks[[33, 263, 1]] = [[160, 170], [240, 170], [200-60*s, 210]]
        if mirrored:
            landmarks[:, 0] = 420-landmarks[:, 0]
        return dict(vertices=xyz, joints=j, template=native, observations=observed,
                    landmarks=landmarks, yaw=-yaw if mirrored else yaw, roll=0.,
                    width=420, focal=1120., mirrored=mirrored, expected=side)

    def test_both_sides_and_mirrored_coordinates(self):
        for side in ("R", "L"):
            a = profile.register(**self.fixture(side))
            b = profile.register(**self.fixture(side, True))
            for row in (a, b):
                self.assertEqual(row["side"], side)
                self.assertTrue(row["registration_supported"], row["failures"])
                self.assertFalse(row["contour_approved"])
                self.assertLess(max(v["radial_px"] for v in row["anchors"].values()), .001)
            for key in ("right", "down", "ahead", "at", "focal"):
                np.testing.assert_allclose(a["camera"][key], b["camera"][key], atol=1e-6)

    def test_holdouts_cannot_steer_camera(self):
        clean = profile.register(**self.fixture())
        for key in ("Ear4", "pupil", "lipSeam"):
            trial = self.fixture()
            trial["observations"][key][0] += 18
            changed = profile.register(**trial)
            self.assertEqual(changed["camera"], clean["camera"])
            self.assertEqual(changed["failures"], [key])
            self.assertFalse(changed["registration_supported"])

    def test_ambiguous_mirror_and_crossed_ear_rejected(self):
        for invalid in (dict(mirrored=None), dict(expected="L"), dict(yaw=0), dict(yaw=-75)):
            with self.assertRaises(ValueError):
                profile.register(**dict(self.fixture(), **invalid))
        v = self.fixture()
        v["vertices"][:3, 0] *= -1
        with self.assertRaises(ValueError):
            profile.register(**v)


class Geometry(unittest.TestCase):
    def setUp(self):
        self.base = np.array([[-1.,0,0],[1.,0,0],[0.,1.,0],[0.,-1.,0]])
        self.tri = [[0,1,2],[0,3,1]]

    def test_native_and_maker_projection(self):
        p = [[1.,1.,10.]]
        np.testing.assert_allclose(fit.project(p,camera()),[[532.,532.]])
        np.testing.assert_allclose(fit.project(p,[0.,0.,0.,np.log(2.),-4.,1.]),[[-2.,3.]])
        with self.assertRaises(ValueError):
            fit.project([[1,1,-10]],camera())

    def test_pose_specific_throat_and_fold_leave_chin_fixed(self):
        views = []
        for role,tag,target in [('profile','throat',8.),('oblique','fold',-2.)]:
            v = view(self.base,{'chin':[0,1],tag:[2]},role)
            v.update(indices=[[0,1],[1,0],[2,3]],weights=[[1.,0],[1.,0],[.9,.1]],
                     normals=[[1.,0],[1.,0],[1.,0]])
            v['target'] = fit.project([self.base[0],self.base[1],[0.,.8,0.]],camera()).tolist()
            v['target'][2][0] += target
            v['controls'] = {tag:{'jaw':[0.,0.,1.,0.]}}
            views.append(v)
        request = dict(vertices=self.base.tolist(),views=views,triangles=self.tri)
        original = deepcopy(request)
        result = fit.refine(request)
        json.dumps(result,allow_nan=False)
        self.assertEqual(request,original)
        self.assertFalse(result['applied'])
        poses = result['candidate']['poses']
        for who,tag,sign in [('profile','throat',1),('oblique','fold',-1)]:
            layer = poses[who][tag]
            self.assertEqual(layer['indices'],[2])
            self.assertGreater(layer['joint_offsets']['jaw'][0]*sign,0)
            self.assertLess(layer['evidence'][who]['mesh']['max_edge_strain'],.22)
        views[0]['assisted'] = True
        self.assertNotIn('profile',fit.refine(request)['candidate']['poses'])
        views[1]['visible'] = [False,False,True]
        self.assertEqual(fit.refine(request)['status'],'hold')

    def test_existing_throat_budget_and_fixed_chin(self):
        baseline = np.array([[-1.,0,0],[1.,0,0],[1.,2.,0],[-1.,2.,0]])
        weights = {'throat':[0.,1.,1.,0.]}
        tri = [[0,1,2],[0,2,3]]
        contacts = [dict(edge=[1,2],fraction=f,ray=[1.,0.],error_px=-3.,target=True)
                    for f in (.2,.5,.75)]
        contacts.append(dict(edge=[0,3],fraction=.5,ray=[1.,0.],error_px=0.))
        def result(start):
            moved = baseline+np.outer(weights['throat'],[start,0.,0.])
            return surface.profile_offsets(moved,tri,camera(),1024,weights,
                                            {'throat':[start,0.,0.]},contacts)
        solved = result(.3)
        self.assertEqual(solved['status'],'projected')
        self.assertGreater(min(solved['gain_px']),2.)
        self.assertEqual(solved['protected_shift_px'],[0.])
        self.assertLessEqual(solved['maximum_cm'],.45)
        self.assertLess(solved['mesh']['max_edge_strain'],.22)
        with self.assertRaises(ValueError):
            result(.46)
        locked = deepcopy(contacts)
        locked[-1].update(edge=[1,2])
        constrained = surface.profile_offsets(baseline,tri,camera(),1024,weights,{},locked)
        self.assertLessEqual(max(constrained['gain_px']),.181)
        frozen = surface.profile_offsets(baseline,tri,camera(),1024,weights,{},contacts,
                                         fixed_vertices=[2])
        self.assertEqual(frozen['status'],'hold')
        self.assertNotIn('joint_offsets',frozen)

    def test_support_tail_filters_lids_and_inner_brow(self):
        v = view(self.base,{'brow.R':[0],'lid.R':[1],'brow_inner.R':[2]},'support')
        v['target'][0][1] += 4.
        controls = {'brow.R':{'lid-linked':[.6,.001,0.,0.],'inner':[.2,0.,.1,0.],
                              'isolated':[.5,0.,0.,0.]}}
        request = dict(vertices=self.base,views=[v],controls=controls)
        layer = fit.refine(request)['candidate']['poses']['support']['brow.R']
        self.assertEqual(set(layer['excluded']),{'lid-linked','inner'})
        self.assertEqual(layer['indices'],[0])
        self.assertGreater(layer['joint_offsets']['isolated'][1],0)
        self.assertLessEqual(layer['joint_offsets']['isolated'][1],.2)
        for key in ('hair_clear','camera_checked'):
            v[key] = False
            self.assertEqual(fit.refine(request)['status'],'hold')
            v[key] = True
        v['visible'] = [False,True,True,True]
        self.assertEqual(fit.refine(request)['status'],'hold')

    def test_lip_pair_projection_cannot_masquerade_as_joint_control(self):
        v = view(self.base,{'corner.L':[0],'lip':[2]})
        v['target'][0][1] -= 2.
        v['target'][1][1] -= 2.
        request = dict(vertices=self.base,views=[v],controls={'corner.L':{'corner':[1.,.5,0.,0.]}})
        self.assertEqual(fit.refine(request)['status'],'hold')
        request['seal'] = {'pairs':[[0,1]]}
        layer = fit.refine(request)['candidate']['poses']['primary']['corner.L']
        self.assertNotIn('joint_offsets',layer)
        self.assertEqual(layer['indices'],[0,1])
        np.testing.assert_allclose(layer['delta_cm'][0],layer['delta_cm'][1])
        self.assertLess(layer['delta_cm'][0][1],0)
        self.assertLessEqual(abs(layer['delta_cm'][0][1]),.10)

    def test_continuous_bridge_interval_preserves_all_window_extremes(self):
        views = dict(main=dict(length_error_px=[[-4,-2],[-5,-1]],px_per_mm=4.),
                     shoulder=dict(length_error_px=[[-6,-3]],px_per_mm=3.))
        steps = [-.5,-.4,0.,.1]
        check = surface.bridge_windows(views,steps)
        self.assertEqual(check['interval_mm'],[-.5,0.])
        self.assertEqual(check['supported_mm'],[-.4])
        self.assertEqual(check['worst_per_repeat_px']['-0.5']['main'],[2.,0.])
        views['shoulder']['length_error_px'].append([.01,2.])
        self.assertIsNone(surface.bridge_windows(views,steps)['interval_mm'])
        views['shoulder']['length_error_px'] = [[-1.,.01]]
        self.assertIsNone(surface.bridge_windows(views,steps)['interval_mm'])

    def test_bridge_veto_by_one_window_or_camera(self):
        views = [view(self.base,{'bridge':[0]},role) for role in ('primary','shoulder')]
        views[1]['camera']['at'][0] = 1.
        for v in views:
            v['target'] = fit.project(self.base,v['camera']).tolist()
            v['target'][0][0] += 3.
            receipt(v)
            v['tests'] = {t:paired() for t in ('pitch','clay','alar.L','alar.R','lower_nose',
                     'lid.L','lid.R','iris.L','iris.R','bridge_windows','tip_width')}
        request = dict(vertices=self.base,views=views,triangles=self.tri)
        self.assertIn('bridge',fit.refine(request)['candidate']['shared'])
        views[1]['tests']['bridge_windows']['candidate'][1] = 6.
        views[1]['tests']['bridge_windows']['again'][1] = 6.
        self.assertEqual(fit.refine(request)['status'],'hold')
        views[1]['tests']['bridge_windows'] = paired()
        views[1]['captures'][1]['camera']['focal'] += 1.
        self.assertEqual(fit.refine(request)['status'],'hold')

    def test_shared_delta_follows_both_poses_and_requires_exact_bind(self):
        requests = []
        goal = self.base.copy()
        goal[0,0] += .05
        for i,angle in enumerate([0.,.20]):
            basis = fit.photo.rotation([0.,0.,angle])
            posed = self.base@basis.T+[i,0.,0.]
            target = goal@basis.T+[i,0.,0.]
            v = view(posed,{'cheek.R':[0]},'primary' if not i else 'support')
            v['camera']['at'][0] = i*.3
            v.update(target=fit.project(target,v['camera']).tolist(),vertices=posed,
                     rest_to_pose=dict(linear=np.tile(basis,(4,1,1)),offset=np.tile([i,0.,0.],(4,1))),
                     hair_clear={'cheek.R':True},tests={'edge':paired()})
            receipt(v)
            requests.append(v)
        req = dict(vertices=self.base,views=requests,triangles=self.tri)
        layer = fit.refine(req)['candidate']['shared']['cheek.R']
        self.assertEqual(layer['source'],'bind_corrective')
        self.assertGreater(layer['evidence']['support']['gain_px'][0],1.9)
        requests[1]['rest_to_pose']['offset'][0,0] += 1
        with self.assertRaises(ValueError):
            fit.refine(req)


class Appearance(unittest.TestCase):
    def test_pupil_motion_and_colour_are_independent(self):
        points = np.zeros((478,2))
        points[133,0] = 100
        points[263,0] = 200
        points[362,0] = 100
        points[[144,145,153],1] = 30.
        def capture(offset):
            return dict(points=points,pupil=dict(R=dict(gate=[120.,100.+offset],resolved=True)),
                        lid_visible={'R':True},iris=dict(L=dict(depth=.4)))
        data = surface.image_evidence(capture(0.),capture(-2.),capture(-2.01))
        self.assertFalse(data['L']['pupil_px']['observed'])
        self.assertTrue(data['L']['iris_depth']['observed'])
        self.assertTrue(data['R']['aperture']['observed'])
        raw = {'eyeLookDownR':.3}
        def project(p):
            return dict(R=[120.,80.+60.*p['eyeLookDownR']],L=[200.,100.],lids=np.zeros((12,2)))
        proposal = surface.gaze_trial(data,raw,project,project(raw))
        self.assertEqual(proposal['L']['status'],'hold')
        self.assertAlmostEqual(proposal['R']['axes']['eyeLookDownR']['value'],1./3.)
        def coupled(p):
            return dict(project(p),lids=np.full((12,2),50.*(p['eyeLookDownR']-.3)))
        self.assertEqual(surface.gaze_trial(data,raw,coupled,project(raw))['R']['status'],'hold')

    def test_lower_strips_only_on_turned_guide(self):
        data = dict(points=[[[0,0,2],[0,0,1],[0,0,0],[0,0,-1],[0,0,-.8]]],
                    upper=[[False,True,False,False,False]],middle=[[False,False,False,True,False]],
                    lower=[[False,False,False,False,True]],samples=[
                    dict(strip=s,reference=[.7,.6,.5],control=[.5,.4,.3],repeat=[.51,.41,.31])
                    for s in ('middle','lower')])
        lock = surface.lock_colour(data)
        self.assertEqual(lock['weight'][0][:2],[0.,0.])
        self.assertEqual(lock['weight'][0][-2:],[1.,1.])
        self.assertGreater(min(lock['linear_gain']),0)
        data['samples'][0]['reference'][0] = .45
        with self.assertRaises(ValueError):
            surface.lock_colour(data)

    def test_guide_coverage_preserves_root_and_protected_prefix(self):
        guides = dict(points=[[[0,0,0],[0,1,0],[0,2,0],[0,3,0]]],target=[[517.,632.]],
                      protected=[[False,True,False,False]])
        out = surface.move_guides(guides,camera())
        np.testing.assert_array_equal(out['delta_cm'][0][:2],np.zeros((2,3)))
        np.testing.assert_allclose(out['after'],[[0.,0.]])

    def test_linear_separation_never_removes_dark_mark(self):
        y,x = np.indices((41,41))
        r = np.hypot(y-20,x-20)
        mark = r<2
        neutral = np.full((41,41,3),.4)
        neutral[(r<5)&~mark] = .55
        paint = neutral.copy()
        paint[mark] = .1
        maps = dict(neutral=neutral,painted=paint,lit=paint+.02,mark=mark,radius=6.)
        out = surface.separate_maps(maps)
        correction = np.asarray(out['neutral_delta'])
        self.assertTrue((correction[r==3]<0).all())
        # Radius is measured from the edge of the two-pixel mark.
        self.assertFalse(correction[mark|(r>=8)].any())
        np.testing.assert_allclose(out['cosmetic'],paint-neutral)
        np.testing.assert_allclose(out['highlights'],.02)

    def test_eye_observations_and_panel_controls(self):
        def iris(value):
            return dict(method='VISIBLE_IRIS_ANNULUS',
                        eyes=dict(image_left=dict(status='observed',srgb=[value]*3,
                                                 geometry=dict(aperture_over_width=.3))))
        out = surface.eyes(dict(reference=iris(.4),control=iris(.3),
                           glint=dict(image_left=dict(count=1,offset_iris_radii=[.2,.3]))))
        self.assertGreater(out['eyes']['image_left']['trial_iris_gain'],1.)
        self.assertEqual(out['eyes']['image_right']['status'],'unavailable')
        panel = dict(reference=[2.,3.],control=[5.,5.],repeat=[5.,5.],
                     panel=[1.,1.],panel_repeat=[1.,1.],trial_power=8.)
        self.assertEqual(surface.panel(panel)['power'],4.)
        panel['panel_repeat'][0] = 6.
        with self.assertRaises(ValueError):
            surface.panel(panel)

    def test_single_failed_repeated_station_vetoes_field(self):
        test = paired()
        self.assertEqual(surface.measure(test)['status'],'improved')
        test['candidate'][1] = test['again'][1] = 5.2
        self.assertEqual(surface.measure(test)['status'],'regressed')
        test['visible'] = False
        self.assertEqual(surface.measure(test)['status'],'unobserved')


if __name__=='__main__':
    unittest.main()
