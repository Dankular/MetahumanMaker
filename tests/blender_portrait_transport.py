"""CPU Cycles transport regressions on a UV plane and a closed slab.

Run with Blender --background --factory-startup --disable-autoexec
--python-exit-code 1 --python tests/blender_portrait_transport.py.
The images are linear float EXRs in a temporary directory.
"""
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from create_metahuman import portrait_transport_nodes as transport


def fixture(slab):
    if not bpy.app.background or bpy.data.filepath:
        raise RuntimeError('Use a clean headless Blender process')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 18 if slab else 6
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 2
    scene.render.resolution_x = scene.render.resolution_y = 48
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_depth = '32'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.view_settings.view_transform = 'Standard'
    bpy.ops.object.camera_add(location=(0,0,4))
    scene.camera = bpy.context.object
    scene.camera.data.type = 'ORTHO'
    scene.camera.data.ortho_scale = .5
    bpy.ops.object.light_add(type='POINT',location=(1,0,2.4))
    lamp = bpy.context.object
    lamp.data.energy = 100
    lamp.data.shadow_soft_size = .01
    if slab:
        bpy.ops.mesh.primitive_cube_add()
        bpy.context.object.scale.z = .05
    else:
        bpy.ops.mesh.primitive_plane_add()
    obj = bpy.context.object
    material = bpy.data.materials.new('Transport test')
    material.use_nodes = True
    obj.data.materials.append(material)
    shader = next(n for n in material.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    shader.inputs['Base Color'].default_value = (.5,.5,.5,1.)
    shader.inputs['Roughness'].default_value = .4
    if slab:
        # The older random-walk path can leave the entire capped backlit
        # patch black. Keep both controls above its sampling floor, preserving
        # the same geometry, signs and independent repeat-noise gate.
        if bpy.app.version < (5,0,0):
            scene.cycles.samples = 36
            shader.inputs['Base Color'].default_value = (.85,.85,.85,1.)
        shader.inputs['Subsurface Weight'].default_value = 1.
        shader.inputs['Subsurface Scale'].default_value = .20
        shader.inputs['Subsurface Radius'].default_value = (1.,.51,.34)
    else:
        # Isolate the directional specular lobe from diffuse reflectance.
        shader.inputs['Metallic'].default_value = 1.

    def mount(angle,token):
        mask = np.ones((32,32),np.float32)
        axis = np.stack((np.cos(angle)*mask,np.sin(angle)*mask,(0. if slab else .25)*mask),-1)
        fields = dict(support=mask,confidence=mask,thickness=.1*mask,curvature=0.*mask,tangent=axis)
        transport.bind(material,fields,token,uv_map=obj.data.uv_layers.active.name)

    def sample(position):
        lamp.location = position
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'sample.exr'
            bpy.ops.render.render(write_still=False)
            bpy.data.images['Render Result'].save_render(str(path))
            image = bpy.data.images.load(str(path),check_existing=False)
            try:
                roi = np.array(image.pixels).reshape(48,48,4)[12:36,12:36,:3]
                assert np.isfinite(roi).all() and roi.max()>0.
                return float(roi.mean())
            finally:
                bpy.data.images.remove(image)

    def pair(seed=0):
        scene.cycles.seed = seed
        lights = ((.3,0,1.2),(.3,0,-1.2)) if slab else ((1,0,2.4),(0,1,2.4))
        return np.array([sample(p) for p in lights])

    return mount,pair,lambda token:transport.unbind(material,token)


def directional():
    mount,pair,release = fixture(False)
    neutral = pair()
    mount(0.,'horizontal')
    first = pair()
    mount(np.pi/2,'vertical')
    second = pair()
    release('vertical')
    release('horizontal')
    restored = pair()
    print('Orthogonal keys',neutral,first,second,restored)
    # A default generated tangent may flip a tiny amount without following UVs.
    # Demand a large, signed reversal and preserve total response on a rotation.
    assert abs(neutral[0]-neutral[1])<.01*neutral.mean()
    assert first[0]-first[1]>.10*neutral.mean()
    assert second[1]-second[0]>.10*neutral.mean()
    np.testing.assert_allclose(first,second[::-1],rtol=.02)
    np.testing.assert_allclose(restored,neutral,atol=1.e-5)


def scattering():
    mount,pair,release = fixture(True)
    control,repeat = pair(18),pair(29)
    mount(0.,'bounded')
    first,second = pair(18),pair(29)
    release('bounded')
    restored = pair(18)
    print('Front and back keys',control,repeat,first,second,restored)
    noise = np.maximum(abs(control-repeat),abs(first-second))
    for delta in (first-control,second-repeat):
        assert delta[0]>max(.01,3*noise[0])
        assert delta[1]<-max(.01,3*noise[1])
    np.testing.assert_allclose(restored,control,atol=1.e-5)


if __name__=='__main__':
    directional()
    scattering()
    print('Cycles portrait transport passed',bpy.app.version_string)
