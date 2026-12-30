"""Opt-in iris shading for a private copy of Maker's prepared eye material.

Use the actual iris centre and radius from Eye Appearance. The coat receives
the smooth geometry normal independently of the inner fibre normal. Screen
space lid masks must never be attached to a rotating globe.
"""
from pathlib import Path
import hashlib

import numpy as np


def normal_pixels(path, side):
    """Load one validated map as bottom-up, Y-up non-colour data for Blender."""
    if side not in ('L','R'):
        raise ValueError('Expected anatomical eye side L or R')
    name = side+'_iris_normal'
    import zipfile
    with zipfile.ZipFile(path) as archive:
        if name+'.npy' not in archive.namelist():
            raise ValueError('No supported iris observation for '+side)
        if archive.getinfo(name+'.npy').file_size > 512*512*3*4+1024:
            raise ValueError('Unexpected optical map size')
    with np.load(path, allow_pickle=False) as data:
        raw = data[name]
    if (raw.ndim != 3 or raw.shape[1:] != (len(raw),3) or not 48 <= len(raw) <= 512
            or raw.dtype.kind != 'f' or not np.isfinite(raw).all()
            or np.min(raw[..., 2]) <= 0 or np.max(np.abs(np.linalg.norm(raw,axis=2)-1.)) > .002):
        raise ValueError('Expected normalized forward iris normals')
    packed = np.ones(raw.shape[:2]+(4,),np.float32)
    packed[..., :3] = .5+.5*raw[::-1]*[1.,-1.,1.]
    return packed


def _image(bpy, path, side):
    pixels = normal_pixels(path, side)
    key = hashlib.sha256(pixels.tobytes()).hexdigest()
    for image in bpy.data.images:
        if (image.get('cm_optics') == key and tuple(image.size) == pixels.shape[:2]
                and image.colorspace_settings.name == 'Non-Color'):
            return image
    image = bpy.data.images.new('Portrait Iris '+side, width=len(pixels), height=len(pixels),
                                alpha=False, float_buffer=True, is_data=True)
    try:
        image.colorspace_settings.name = 'Non-Color'
        image.pixels.foreach_set(pixels.ravel())
        image.update()
        image.pack()
        image['cm_optics'] = key
    except BaseException:
        bpy.data.images.remove(image)
        raise
    return image


def apply(material, npz_path, side, strength):
    """Apply to an unpublished copy. The caller commits both eyes together or discards both."""
    if type(strength) not in (int,float) or not 0 <= strength <= 1:
        raise ValueError('Expected fibre strength from zero to one')
    if not strength and not material.get('cm_portrait_coat'):
        return False
    import bpy
    from . import eye_appearance as eyes
    if material.users > 0:
        raise ValueError('Apply iris relief only on a private material copy before assignment')
    _, mask, _ = eyes.graph(material)
    tree = material.node_tree
    output = next(n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output)
    shader = eyes.linked(output.inputs['Surface'])
    for socket in ('Normal','Coat Normal','Coat Weight','Coat Roughness'):
        if shader.inputs.get(socket) is None:
            raise ValueError('Prepared eye needs a Principled coat')
        node = eyes.linked(shader.inputs[socket])
        if node and not node.get('cm_portrait_optics'):
            raise ValueError('Preserve the custom eye normal or coat in the material editor')
    distance = eyes.linked(mask.inputs[0])
    centre = tuple(distance.inputs[1].default_value)
    radius = float(mask.inputs[1].default_value)
    if not .001 < radius < 1. or not np.isfinite(centre).all():
        raise ValueError('Invalid iris UV transform')
    image = _image(bpy, Path(npz_path), side) if strength else None
    for node in list(tree.nodes):
        if node.get('cm_portrait_optics'):
            tree.nodes.remove(node)
    if not strength:
        original = material['cm_portrait_coat']
        for key, value in zip(('Coat Weight','Coat Roughness'), original, strict=True):
            shader.inputs[key].default_value = float(value)
        del material['cm_portrait_coat']
        return False

    def add(kind, label, x, y):
        node = tree.nodes.new(kind)
        node['cm_portrait_optics'] = True
        node.label = label
        node.location = (shader.location.x+x, shader.location.y+y)
        return node

    # UV transform is independent of the source image's own offset and scale.
    vector = distance.inputs[0].links[0].from_socket
    for i, (op,value) in enumerate((('SUBTRACT',centre), ('SCALE',.5/radius), ('ADD',(.5,.5,0.)))):
        stage = add('ShaderNodeVectorMath','Iris '+op.title(),-1110+190*i,-520)
        stage.operation = op
        stage.inputs['Scale' if op=='SCALE' else 1].default_value = value
        tree.links.new(vector,stage.inputs[0])
        vector = stage.outputs['Vector']
    source = add('ShaderNodeTexImage','Iris fibres '+side,-535,-520)
    source.image = image
    source.extension = 'EXTEND'
    source.interpolation = 'Linear'
    tree.links.new(vector,source.inputs['Vector'])
    normal = add('ShaderNodeNormalMap','Iris detail',-210,-520)
    normal.space = 'TANGENT'
    normal.inputs['Strength'].default_value = strength
    tree.links.new(source.outputs['Color'], normal.inputs['Color'])
    tree.links.new(normal.outputs['Normal'], shader.inputs['Normal'])
    geometry = add('ShaderNodeNewGeometry','Smooth corneal reflection',-210,-830)
    tree.links.new(geometry.outputs['Normal'], shader.inputs['Coat Normal'])
    if 'cm_portrait_coat' not in material:
        material['cm_portrait_coat'] = [float(shader.inputs[k].default_value)
                                        for k in ('Coat Weight','Coat Roughness')]
    prior, roughness = material['cm_portrait_coat']
    shader.inputs['Coat Weight'].default_value = max(prior, .28*strength)
    shader.inputs['Coat Roughness'].default_value = min(roughness, .075) if prior else .075
    return True
