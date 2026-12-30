"""End-to-end portrait worker checks. All data are synthetic and local."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "create_metahuman"))
import portrait_skin as skin
import portrait_makeup as makeup
import portrait_pipeline as pipeline
import skin_reconstruction_worker as worker
import unreal_portrait as shader
import unreal_portrait_render as render


def fixture(folder):
    h, w = 160, 96
    y, x = np.indices((h, w))
    source = np.stack([166 + x // 4, 110 + y // 6, 90 + (-1)**x], axis=-1).astype("uint8")
    inputs = {}

    def record(key, path):
        inputs[key] = dict(file=path.name, sha256=worker.digest(path))

    def put(key, values):
        path = folder / (key + ".png")
        Image.fromarray(values).save(path)
        record(key, path)

    put("albedo", source)
    put("normal", np.full(source.shape, [128,128,255], "uint8"))
    put("mask", ((x >= 12)*255).astype("uint8"))
    put("protect", (((x >= 40) & (x < 50))*255).astype("uint8"))
    for name in ("roughness","cavity"):
        packed = np.full((h,w,4), [120,61,108,222], "uint8")
        put("material_" + name, packed)
        put("region_" + name, packed)
    put("region_normal", np.full(source.shape, [128,128,255], "uint8"))
    faces = np.array([[0,1,2], [1,3,2]], np.int32)
    rest = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.], [1.,1.,0.]])
    weights = np.zeros((4,len(skin.REGIONS)), np.float32)
    weights[[0,2],skin.REGIONS.index('cheek')] = 1.
    weights[[1,3],skin.REGIONS.index('lips')] = 1.
    np.savez(folder/'valid.npz', points=rest*[1.15,1,1], faces=faces, triangles=rest[faces, :2],
             portrait_rest=rest, portrait_weights=weights)
    record('valid', folder/'valid.npz')
    return dict(schema=1, method='MATERIAL', color_cleanup=True, inputs=inputs, strength=.9,
                material_strength=.8, surface_balance=.65, relief_strength=.55,
                preserve_material_region=True,
                normal_steps=[dict(kind='HEIGHT',field='generated_height',quantize_after=True)],
                portrait_skin=dict(region='AUTO',weights=hashlib.sha256(weights.tobytes()).hexdigest(),
                                   strain=True,detail=.75,melanin=.3,haemoglobin=-.1,seed=127))


def solve(folder, request):
    path = folder / 'request.json'
    path.write_text(json.dumps(request), encoding='utf-8')
    worker.run(path)
    return json.loads((folder/'result.json').read_text(encoding='utf-8'))


class RegionalWorker(unittest.TestCase):
    def test_protected_map_job(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            job = fixture(folder)
            result = solve(folder, job)
            self.assertEqual(result['status'], 'ready')
            self.assertEqual(result['untouched_mask_max_delta'], 0)
            for name, digest in result['outputs'].items():
                self.assertEqual(worker.digest(folder/name), digest)
            self.assertIn('portrait-fields.npz', result['outputs'])
            self.assertFalse(result['portrait_skin']['physiological_recovery'])
            with np.load(folder/'portrait-fields.npz',allow_pickle=False) as fields:
                self.assertEqual(fields['support'].shape, (160,96))
                self.assertEqual(fields['support'][:,40:50].max(), 0.)
                self.assertTrue(np.isfinite(fields['bent']).all())
            for name in ('albedo', 'roughness', 'cavity', 'normal'):
                base = ('region_' if name != 'albedo' else '') + name
                with Image.open(folder/(base+'.png')) as original, Image.open(folder/('candidate-'+name+'.png')) as candidate:
                    a, b = np.asarray(original), np.asarray(candidate)
                    np.testing.assert_array_equal(a[:,:11], b[:,:11])
                    np.testing.assert_array_equal(a[:,41:49], b[:,41:49])
                    self.assertTrue(np.any(a[:,56:82]!=b[:,56:82]), name)
                    if a.shape[-1] == 4:
                        np.testing.assert_array_equal(a[...,1:],b[...,1:])
            first = result['outputs']['candidate-normal.png']
            job['inputs']['retained_normal'] = dict(file='normal.png',sha256=worker.digest(folder/'normal.png'))
            job['inputs']['accepted'] = job['inputs']['albedo']
            result = solve(folder, job)
            self.assertEqual(result['outputs']['candidate-normal.png'],first)
            job['portrait_skin']['weights'] = '0'*64
            with self.assertRaisesRegex(ValueError,'weights changed'):
                solve(folder,job)


class Material:
    def __init__(self, path, fail=False):
        self.path, self.fail = path,fail
        self.values = {k: .5 for group in shader.SCALARS.values() for names in group.values() for k in names}

    def get_path_name(self):
        return self.path

    def get_scalar_parameter_value(self, key):
        return self.values[key]

    def set_scalar_parameter_value(self, key, value):
        if self.fail and key=='Pupil Dilation' and value!=.5:
            return
        self.values[key] = value


class Face:
    def __init__(self):
        self.slots = list(shader.SLOTS)[::-1]
        self.mats = [Material(name) for name in self.slots]

    def get_material_slot_names(self):
        return self.slots

    def get_material(self,index):
        return self.mats[index]


class Engine:
    MaterialInstanceDynamic = Material

    class MaterialEditingLibrary:
        @staticmethod
        def get_scalar_parameter_names(mat):
            return list(mat.values)

        @staticmethod
        def get_vector_parameter_names(mat):
            return []


class NativePortrait(unittest.TestCase):
    def test_batch_uses_authored_values_and_reordered_slots(self):
        cache = {}
        face = Face()
        values = dict(wet=2.,depth=1.1,shadow=.8,pupil=1.1,tear=.7,lip=.83)
        first = shader.apply(Engine,face,values,cache)
        self.assertEqual(first,shader.apply(Engine,face,values,cache))
        for eye in ('left','right'):
            self.assertAlmostEqual(first[eye]['Refraction Depth Scale'],.55)
            self.assertAlmostEqual(first[eye]['Cornea Roughness'],.5/np.sqrt(2))
        self.assertAlmostEqual(first['shell']['ShadowMultiply'],.4)
        self.assertAlmostEqual(first['tear']['Opacity'],.35)
        self.assertEqual(len(first['head']),2)

    def test_bad_eye_rolls_back_both(self):
        face = Face()
        face.get_material(face.slots.index('eyeLeft_shader_shader')).fail = True
        cache = {}
        with self.assertRaises(RuntimeError):
            shader.apply(Engine,face,dict(pupil=1.2,iris=.89),cache)
        self.assertFalse(cache)
        self.assertTrue(all(v==.5 for mat in face.mats for v in mat.values.values()))
        with self.assertRaises(ValueError):
            shader.apply(Engine,face,dict(pupil=float('nan')),cache)
        face.slots.remove('eyeRight_shader_shader')
        with self.assertRaises(ValueError):
            shader.apply(Engine,face,dict(iris=.9),cache)

    def test_makeup_preserves_later_contact_edits(self):
        class Skin:
            @staticmethod
            def get_texture_parameter_value(k):
                return k
        key = ('','Basecolor')
        live = dict(maps={},corrections={'contact':.6},targets={key:'Basecolor'},previous={})
        def redraw():
            live['previous'][key] = list(live['corrections'].items())
        entries = {'linerL':('A',1),'linerR':('B',2)}
        enabled = dict(linerL=.8,linerR=.72)
        makeup.install(live,entries,enabled,redraw,Skin)
        self.assertEqual(enabled,makeup.readback(live,Skin))
        del live['previous'][key][-1]
        with self.assertRaises(RuntimeError):
            makeup.readback(live,Skin)
        live['corrections']['contact'] = .7
        makeup.install(live,{},{},redraw,Skin)
        self.assertEqual(live['corrections'],{'contact':.7})
        self.assertFalse(live['maps'])

    def test_one_stage_checks_field_owner_rig_and_actual_capture(self):
        parent, child, version, layout, mesh = (letter * 64 for letter in 'abcde')
        plan = dict(kind='maker', parent=parent, sha256=child, lods=8)
        check = dict(plan, actual_mesh=mesh, source_mesh='9'*64, layout_sha256=layout,
                     vertices=24049, moved_over_0_01_mm=8, source_error_mm=0.,
                     maximum_roundtrip_mm=.0001, collar_change_mm=0.)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/version
            path.mkdir()
            def store(name, data):
                (path/name).write_bytes(data)
                return dict(file=name, sha256=hashlib.sha256(data).hexdigest())
            fields = {k:store(k+'.exr', k.encode()) for k in ('lip_wet','lip_dry','iris_normal.L','iris_normal.R','bent')}
            sources = dict(parent=parent, dna=child, layout=layout)
            receipt = dict(inputs=sources, optics=dict(store('eyes',b'e'), eyes={'L':dict(donor=0)}),
                           skin=store('skin',b's'), fields=fields)
            sha = store('receipt.json', json.dumps(receipt).encode())['sha256']
            maps = dict(root=str(path), fields=fields, manifest=sha, dna=child, version=version)
            shape = dict(parent=parent, sha256=child, native_mesh=mesh, applied=False,
                         fit=dict(held={'chin':'missing angle'}))
            diagnostics = {k:dict(dna=parent,pending=['transfer']) for k in ('runtime','anatomy')}
            def stage():
                return pipeline.prepare(plan,check,maps=lambda:maps,correctives=lambda:shape,
                                        runtime=lambda:diagnostics)
            fit = stage()
            self.assertEqual(fit['pending']['features'],shape['fit']['held'])
            self.assertNotIn('iris',fit['pending']['optics']['L'])
            self.assertIn('iris',fit['pending']['optics']['R'])
            mounted = dict(version=version, source=sha, installed=sorted(set(fields)-{'bent'}))
            frame = dict(dna=child,source=parent,fields=mounted,sha256='1'*64,makeup={},grooms={})
            self.assertEqual(pipeline.verify_capture(fit,frame)['prepared_only'],['bent'])
            mounted['installed'].remove('iris_normal.R')
            with self.assertRaises(ValueError):
                pipeline.verify_capture(fit,frame)
            diagnostics['runtime']['dna'] = child
            with self.assertRaises(ValueError):
                stage()
            diagnostics['runtime']['dna'] = parent
            shape['native_mesh'] = '8'*64
            with self.assertRaises(ValueError):
                stage()
            shape['native_mesh'] = mesh
            (path/'skin').write_bytes(b'different')
            with self.assertRaises(ValueError):
                stage()
            check['source_error_mm'] = float('nan')
            with self.assertRaises(ValueError):
                pipeline.verify_geometry(plan,check)

    def test_grounded_full_length_camera(self):
        bones = dict(head=[0,0,157],pelvis=[0,0,88],hand_l=[63,4,91],hand_r=[-47,5,85],
                     foot_l=[12,0,8],foot_r=[-12,0,8],ball_l=[13,15,2],ball_r=[-13,15,2])
        camera = render.frame(bones, dict(ahead=[.25,-.9,.13]),1408,2048)
        basis = np.array([camera[k] for k in ('right','down','ahead')])
        np.testing.assert_allclose(basis@basis.T,np.eye(3),atol=1.e-7)
        for value in bones.values():
            x,y,z = basis@(np.array(value)-camera['at'])
            self.assertLess(abs(x*camera['focal']/z),352.)
            self.assertLess(abs(y*camera['focal']/z),512.)
        with self.assertRaises(ValueError):
            render.frame({},camera,1408,2048)


if __name__ == '__main__':
    unittest.main()
