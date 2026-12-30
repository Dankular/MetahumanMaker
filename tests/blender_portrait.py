"""Headless Blender registration, rest/posed export and reversible eye nodes."""
from pathlib import Path
import hashlib
import sys
import tempfile
from types import SimpleNamespace

import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import create_metahuman as maker
from create_metahuman import eye_appearance, portrait_optics_nodes, portrait_transport_nodes, skin_uv


def check_transport(obj, directory):
    material = bpy.data.materials.new('Prepared skin')
    material.use_nodes = True
    obj.data.materials.append(material)
    tree = material.node_tree
    shader = next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
    shader.inputs['Subsurface Weight'].default_value = .06
    shader.inputs['Subsurface Scale'].default_value = .025
    color = tree.nodes.new('ShaderNodeTexImage')
    color.image = bpy.data.images.new('Authored skin',width=16,height=16)
    tree.links.new(color.outputs[0],shader.inputs['Base Color'])
    normal = tree.nodes.new('ShaderNodeNormalMap')
    tree.links.new(normal.outputs[0],shader.inputs['Normal'])
    original = len(tree.nodes)
    mask = np.ones((24,32),np.float32)
    mask[:4] = 0.
    direction = np.stack((mask,mask,.2*mask),-1)
    path = directory/'portrait-fields.npz'
    np.savez(path,support=mask,tangent=direction,confidence=mask,
             curvature=mask*0.,thickness=mask*.01)
    result = dict(portrait_skin=dict(fields=dict(file=path.name)),
                  outputs={path.name:hashlib.sha256(path.read_bytes()).hexdigest()})
    scene = SimpleNamespace(cm_settings=SimpleNamespace(result=obj,detail=None,part='HEAD'),cm_features=None)
    def mount():
        state = dict(stamp=dict(role='HEAD'))
        portrait_transport_nodes.install(scene,state,directory,result,color.image)
        assert state['portrait_transport']['count']==1,state['portrait_transport']
        assert shader.inputs['Normal'].links[0].from_node==normal
        assert shader.inputs['Base Color'].links[0].from_node==color
        for key in portrait_transport_nodes._outputs(shader):
            assert shader.inputs[key].is_linked
        tangent = shader.inputs['Tangent'].links[0].from_node
        assert tangent.direction_type=='UV_MAP' and tangent.uv_map==obj.data.uv_layers.active.name
        image = portrait_transport_nodes._texture(tree).image
        assert image.packed_file and image.alpha_mode=='CHANNEL_PACKED'
        pixels = np.array(image.pixels).reshape(24,32,4)
        assert np.isclose(pixels[1,2,2],.2) and pixels[1,2,3]<1.
        assert pixels[-1,2,2]==0. and pixels[-1,2,3]==1.
        return state,image
    one,first = mount()
    count = len(tree.nodes)
    two,second = mount()
    assert first!=second and len(tree.nodes)==count
    portrait_transport_nodes.restore(scene,two,validate=True)
    portrait_transport_nodes.restore(scene,two)
    assert portrait_transport_nodes._texture(tree).image==first
    portrait_transport_nodes.restore(scene,one)
    assert not shader.inputs['Subsurface Scale'].is_linked
    assert not shader.inputs['Anisotropic Rotation'].is_linked
    assert not shader.inputs['Tangent'].is_linked
    assert len(tree.nodes)==original
    source = tree.nodes.new('ShaderNodeValue')
    tree.links.new(source.outputs[0],shader.inputs['Subsurface Scale'])
    shader.inputs[portrait_transport_nodes._outputs(shader)[0]].default_value = .1
    state = dict(stamp=dict(role='HEAD'))
    portrait_transport_nodes.install(scene,state,directory,result,color.image)
    assert state['portrait_transport']['count']==0
    assert shader.inputs['Subsurface Scale'].links[0].from_node==source


def prepared_eye():
    material = bpy.data.materials.new('Prepared Test')
    material.use_nodes = True
    tree = material.node_tree
    def node(name, operation=None):
        n = tree.nodes.new('ShaderNode'+name)
        if operation:
            n.operation = operation
        return n
    link = tree.links.new
    shader = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
    mix = node('MixRGB')
    link(mix.outputs[0],shader.inputs['Base Color'])
    uv = node('TexCoord').outputs['UV']
    distance = node('VectorMath','DISTANCE')
    subtract = node('VectorMath','SUBTRACT')
    scale = node('VectorMath','SCALE')
    offset = node('VectorMath','ADD')
    for n in (distance,subtract,offset):
        n.inputs[1].default_value = (.5,.5,0.)
    link(uv,distance.inputs[0])
    link(uv,subtract.inputs[0])
    link(subtract.outputs[0],scale.inputs[0])
    scale.inputs['Scale'].default_value = 1.
    link(scale.outputs[0],offset.inputs[0])
    mask = node('Math','LESS_THAN')
    link(distance.outputs['Value'], mask.inputs[0])
    mask.inputs[1].default_value = .16
    link(mask.outputs[0],mix.inputs[0])
    for i in (1,2):
        tex = node('TexImage')
        tex.image = bpy.data.images.new('Fixture',width=16,height=16)
        link(offset.outputs[0] if i==2 else uv,tex.inputs['Vector'])
        link(tex.outputs['Color'],mix.inputs[i])
    return material,shader


def check(directory):
    scene = bpy.context.scene
    assert scene.cm_features.portrait_region == 'AUTO'
    assert scene.cm_features.photo_fit_makeup
    assert scene.cm_face_review.portrait_depth == 1.
    assert not scene.cm_face_review.look_portrait
    from create_metahuman import native_face_review as review
    look = scene.cm_face_review
    assert not look.look_makeup
    look.look_enabled = True
    look.look_makeup = True
    recipe = directory/'maker.json'
    recipe.write_bytes(b'{}')
    look.makeup_fit = str(recipe)
    look.makeup_liner = .25
    look.makeup_lower = 0.
    options = review.look_values(look)['makeup']
    assert Path(options['file']) == recipe.resolve()
    assert options['sha256'] == hashlib.sha256(b'{}').hexdigest()
    assert options['controls']['liner'] == .25 and options['controls']['lower'] == 0.
    assert sorted(options['controls']) == sorted(review.TINTS)
    look.look_makeup = False
    assert 'makeup' not in review.look_values(look)
    look.look_enabled = False
    assert review.look_values(look) is None
    bpy.ops.mesh.primitive_plane_add()
    obj = bpy.context.object
    group = obj.vertex_groups.new(name='FACIAL_L_Cheek')
    group.add(list(range(4)),1.,'REPLACE')
    obj.shape_key_add(name='Basis')
    key = obj.shape_key_add(name='Stretch')
    key.data[1].co.x += .25
    key.value = 1.
    bpy.context.view_layer.update()
    uv_path = directory/'layout.npz'
    skin_uv.write(obj,uv_path,bpy.context,portrait={'strain':True,'region':'AUTO'})
    with np.load(uv_path, allow_pickle=False) as data:
        assert data['portrait_weights'][:,skin_uv.PORTRAIT_ZONES.index('cheek')].min() == 1.
        assert np.isclose(np.max(np.abs(data['points']-data['portrait_rest'])), .25)
    normal = np.zeros((64,64,3),np.float32)
    normal[...,2] = 1.
    path = directory/'portrait-optics.npz'
    np.savez(path,L_iris_normal=normal,R_iris_normal=normal.copy())
    for side in 'LR':
        material, shader = prepared_eye()
        tree = material.node_tree
        base = len(tree.nodes)
        original = shader.inputs['Coat Weight'].default_value
        portrait_optics_nodes.apply(material,path,side,.6)
        assert shader.inputs['Normal'].is_linked
        assert shader.inputs['Coat Weight'].default_value > 0
        after = len(tree.nodes)
        assert after > base
        portrait_optics_nodes.apply(material,path,side,.4)
        assert len(tree.nodes) == after
        eye_appearance.graph(material)
        portrait_optics_nodes.apply(material,None,side,0.)
        assert len(tree.nodes) == base
        assert shader.inputs['Coat Weight'].default_value == original
        assert not shader.inputs['Normal'].is_linked
    check_transport(obj,directory)
    print('Portrait integration passed',bpy.app.version_string)


if __name__ == '__main__':
    maker.register()
    try:
        with tempfile.TemporaryDirectory() as temp:
            check(Path(temp))
    finally:
        maker.unregister()
