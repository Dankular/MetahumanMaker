"""Reversible Principled transport for managed, UV-matched skin materials."""
import hashlib
from pathlib import Path
import uuid

import numpy as np

from . import portrait_transport

_TAG = 'cm_portrait_transport'
_PREVIOUS = 'cm_transport_previous'

def _outputs(shader):
    lobe = 'Anisotropic IOR Level' if shader.inputs.get('Anisotropic IOR Level') else 'Anisotropic'
    return lobe,'Anisotropic Rotation','Subsurface Scale'


def _target(material):
    tree = material.node_tree
    output = next((node for node in tree.nodes if node.type=='OUTPUT_MATERIAL' and node.is_active_output),None)
    if output and output.inputs['Surface'].links:
        node = output.inputs['Surface'].links[0].from_node
        if node.type=='BSDF_PRINCIPLED':
            return node
    return None


def _texture(tree):
    found = [n for n in tree.nodes if n.type=='TEX_IMAGE' and n.get(_TAG)]
    if len(found)>1:
        raise ValueError('Multiple skin transport graphs on one material')
    return found[0] if found else None


def _verify(tree,shader,texture):
    owned = [n for n in tree.nodes if n.get(_TAG)]
    if not owned:
        return
    if not texture or not texture.image or not texture.image.get(_TAG):
        raise ValueError('The retained skin field changed')
    if not shader or any(n.get(_TAG)!=texture.get(_TAG) for n in owned):
        raise ValueError('The retained skin graph changed')
    attached = {link.to_socket.name for n in owned for output in n.outputs for link in output.links
                if link.to_node==shader}
    if attached!=set(texture.get('cm_transport_outputs','').split('|')):
        raise ValueError('A skin response input has been edited')
    if any(link.to_node not in owned and link.to_node!=shader
           for n in owned for output in n.outputs for link in output.links):
        raise ValueError('An external node uses a retained transport output')


def _release(tree):
    for node in list(tree.nodes):
        if node.get(_TAG):
            tree.nodes.remove(node)


def _image(texels, token, prior):
    import bpy
    h,w,_ = texels.shape
    image = bpy.data.images.new('Portrait transport',width=w,height=h,alpha=True,float_buffer=True,is_data=True)
    try:
        image.alpha_mode = 'CHANNEL_PACKED'
        image.colorspace_settings.name = 'Non-Color'
        image.pixels.foreach_set(np.ascontiguousarray(texels[::-1]).ravel())
        image.update()
        image.pack()
        image[_TAG] = token
        if prior is not None:
            image[_PREVIOUS] = prior
        return image
    except BaseException:
        bpy.data.images.remove(image)
        raise


def _connect(tree,shader,image,channels,uv_map):
    strength,angle_input,distance = _outputs(shader)
    def node(kind,label,x,y):
        item = tree.nodes.new('ShaderNode'+kind)
        item[_TAG] = image[_TAG]
        item.label = label
        item.location = shader.location.x+x,shader.location.y+y
        return item
    def math(operation,socket,amount,x,y):
        item = node('Math',operation.title(),x,y)
        item.operation = operation
        tree.links.new(socket,item.inputs[0])
        if isinstance(amount,float):
            item.inputs[1].default_value = amount
        else:
            tree.links.new(amount,item.inputs[1])
        return item.outputs[0]
    source = node('TexImage','Skin direction / bounded scattering',-1440,-900)
    source.image = image
    # The worker localizes a single UV tile, which may have a nonzero origin.
    source.extension = 'REPEAT'
    source.interpolation = 'Linear'
    source['cm_transport_outputs'] = '|'.join(channels)
    coordinates = node('UVMap','Skin atlas UV',-1660,-900)
    coordinates.uv_map = uv_map
    tree.links.new(coordinates.outputs['UV'],source.inputs['Vector'])
    if strength in channels:
        # Cycles otherwise follows a generated tangent that can vary across
        # one flat patch independently of the measured UV direction.
        tangent = node('Tangent','Skin UV tangent',-300,-1430)
        tangent.direction_type = 'UV_MAP'
        tangent.uv_map = uv_map
        tree.links.new(tangent.outputs['Tangent'],shader.inputs['Tangent'])
        separate = node('SeparateColor','Directional finish',-1100,-900)
        tree.links.new(source.outputs['Color'],separate.inputs[0])
        x = math('SUBTRACT',separate.outputs['Red'],.5,-900,-850)
        y = math('SUBTRACT',separate.outputs['Green'],.5,-900,-1060)
        angle = math('ARCTAN2',y,x,-705,-950)
        # atan2 recovers twice the angle. A half-turn is optically identical.
        turns = math('MULTIPLY',angle,float(1./(4*np.pi)),-500,-950)
        rotation = math('ADD',turns,.5,-290,-950)
        tree.links.new(rotation,shader.inputs[angle_input])
        tree.links.new(separate.outputs['Blue'],shader.inputs[strength])
    if distance in channels:
        target = shader.inputs[distance]
        scale = math('MULTIPLY',source.outputs['Alpha'],float(target.default_value),-290,-1220)
        tree.links.new(scale,target)


def bind(material, fields, token, *, uv_map=''):
    """Use only previously empty inputs. Keep links, authored SSS weight, hue and normals."""
    import bpy
    if not material.use_nodes or material.library:
        return dict(held='not a local node material')
    tree = material.node_tree
    shader = _target(material)
    texture = _texture(tree)
    _verify(tree,shader,texture)
    if not shader or not all(shader.inputs.get(k) for k in (*_outputs(shader),'Subsurface Radius','Subsurface Weight','Tangent')):
        return dict(held='requires a Principled skin shader')
    i = shader.inputs
    names = _outputs(shader)
    def owned(name):
        return not i[name].is_linked or bool(i[name].links[0].from_node.get(_TAG))
    channels = []
    if (all(owned(k) and i[k].default_value==0 for k in names[:2]) and
            owned('Tangent')):
        channels.extend(names[:2])
        channels.append('Tangent')
    if (owned(names[2]) and not i['Subsurface Radius'].is_linked and
            (i['Subsurface Weight'].is_linked or i['Subsurface Weight'].default_value>0.)
            and i[names[2]].default_value>0.):
        channels.append(names[2])
    if texture and channels!=texture['cm_transport_outputs'].split('|'):
        raise ValueError('Revert the previous transport before changing its shader controls')
    if texture and texture.inputs['Vector'].links[0].from_node.uv_map!=uv_map:
        raise ValueError('Revert the previous transport before changing skin UVs')
    if not channels:
        return dict(held='preserved custom shader inputs')
    field = portrait_transport.principled(fields,i[names[2]].default_value,i['Subsurface Radius'].default_value)
    prior = texture.image if texture else None
    if prior and prior[_TAG]==token:
        raise ValueError('This solve is already active')
    image = _image(field,token,prior)
    try:
        if texture:
            texture.image = image
        else:
            _connect(tree,shader,image,channels,uv_map)
        _verify(tree,shader,_texture(tree))
    except BaseException:
        if texture:
            texture.image = prior
        else:
            _release(tree)
        bpy.data.images.remove(image)
        raise
    return dict(channels=channels,directional_texels=int((field[...,2]>1.e-5).sum()),
                limited_scatter_texels=int((field[...,3]<.99999).sum()),calibrated=False)


def unbind(material, token, *, validate=False):
    """Restore the exact prior packed atlas or unlink only the channels we added."""
    import bpy
    tree = material.node_tree
    texture = _texture(tree)
    _verify(tree,_target(material),texture)
    if not texture or texture.image.get(_TAG)!=token:
        raise ValueError('Skin transport belongs to a different solve')
    if validate:
        return
    image = texture.image
    previous = image.get(_PREVIOUS)
    if previous is not None:
        texture.image = previous
    else:
        _release(tree)
    if not image.users:
        bpy.data.images.remove(image)


def _materials(scene,state):
    import bpy
    s,f = scene.cm_settings,scene.cm_features
    objects = ((f.body_result,f.body_detail) if state['stamp']['role']=='BODY' and s.part=='FULL_BODY'
               else (s.result,s.detail))
    unique = {mat.as_pointer():mat for obj in objects if obj for mat in obj.data.materials if mat and mat.use_nodes}
    for mat in unique.values():
        shared = any(obj not in objects and mat in obj.data.materials[:] for obj in bpy.data.objects
                     if getattr(obj.data,'materials',None))
        active = [obj.data.uv_layers.active for obj in objects if obj and mat in obj.data.materials[:]]
        uv_maps = {u.name if u else None for u in active}
        yield mat,shared,next(iter(uv_maps)) if len(uv_maps)==1 else None


def install(scene,state,folder,result,albedo):
    """Last step of the existing map transaction. A failed layer leaves no graph behind."""
    info = result.get('portrait_skin',{}).get('fields')
    if not info:
        return
    path = Path(folder)/'portrait-fields.npz'
    if (info['file']!=path.name or path.resolve().parent!=Path(folder).resolve()
            or hashlib.sha256(path.read_bytes()).hexdigest()!=result['outputs'][path.name]):
        raise ValueError('Changed portrait transport fields')
    token = uuid.uuid4().hex
    applied = []
    details = []
    try:
        with np.load(path,allow_pickle=False) as fields:
            for material,shared,uv_map in _materials(scene,state):
                if not any(n.type=='TEX_IMAGE' and n.image==albedo for n in material.node_tree.nodes):
                    continue
                if shared:
                    details.append(dict(held='shared with another mesh'))
                    continue
                if not uv_map:
                    details.append(dict(held='no common active UV layout'))
                    continue
                row = bind(material,fields,token,uv_map=uv_map)
                details.append(row)
                if row.get('channels'):
                    applied.append(material)
        state['portrait_transport'] = dict(token=token,count=len(applied),materials=details)
    except BaseException:
        for material in reversed(applied):
            unbind(material,token)
        raise


def restore(scene,state,*,validate=False):
    info = state.get('portrait_transport')
    if not info or not info['count']:
        return
    token = info['token']
    matches = []
    for material,shared,_ in _materials(scene,state):
        texture = _texture(material.node_tree)
        if texture and texture.image and texture.image.get(_TAG)==token:
            if shared:
                raise ValueError('The applied skin is now shared with another mesh')
            unbind(material,token,validate=True)
            matches.append(material)
    if len(matches)!=info['count']:
        raise ValueError('The applied transport materials have changed')
    if not validate:
        for material in matches:
            unbind(material,token)
