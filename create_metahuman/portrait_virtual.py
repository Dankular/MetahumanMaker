"""Paired resident and virtual versions of the same fitted head in a live Unreal editor.

Only a private preview copy can receive the snapshot. All transient objects are
kept alive by the caller until the renderer has finished the paired comparison.
"""
import json
import math
import re

try:
    from . import portrait_surface_scatter as skin
except ImportError:
    import portrait_surface_scatter as skin


SWITCH = 'Use Virtual Texture'
DYNAMIC = ('Basecolor','Normal','Roughness','Cavity')
STATIC = ('Wet Mask',)
MODES = ('resident','virtual')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def permutation(ue,source):
    """Clone static switches, changing only the native virtual texture route."""
    parent = source.get_editor_property('parent')
    check(isinstance(source,ue.MaterialInstanceDynamic) and isinstance(parent,ue.MaterialInstanceConstant),
          'Require a live head material with a constant parent')
    before = skin.switches(ue,parent)
    check(before.get(SWITCH) is False and before.get('IsBody') is False and
          before.get('Use Baked Material') is False, 'An unbaked resident head is required')
    copy = ue.new_object(ue.MaterialInstanceConstant)
    check(copy!=parent and copy.get_path_name().startswith('/Engine/Transient.'),'Expected a transient material')
    lib=ue.MaterialEditingLibrary
    lib.set_material_instance_parent(copy,parent)
    check(copy.get_editor_property('parent')==parent and skin.switches(ue,copy)==before,
          'Failed to inherit the active skin')
    check(lib.set_material_instance_static_switch_parameter_value(copy,SWITCH,True) and
          skin.switches(ue,copy)==dict(before,**{SWITCH:True}) and skin.switches(ue,parent)==before,
          'Unable to enable only the virtual texture route')
    return copy


def verify_pair(pair):
    """Require the same raw source pixels, format, effective dimensions and sampler."""
    check(set(pair)==set(MODES),'Incomplete texture pair')
    a,b=pair['resident'],pair['virtual']
    check(a['virtual'] is False and b['virtual'] is True and
          all(a[key]==b[key] for key in ('source','source_format','width','height','compression','srgb')) and
          re.fullmatch('[a-fA-F0-9]{40}',a['source']),'Different fitted surfaces or sampler settings')
    check(a['width']>=1 and a['height']>=1 and a['mips']>=1 and b['mips']>=1 and
          a['resident']==a['mips'] and a['bytes']>0,'Control mip chain is not fully resident')
    return dict(width=a['width'],height=a['height'],source=a['source'],resident_bytes=a['bytes'],
                formats=[a['pixel_format'],b['pixel_format']],levels=[a['mips'],b['mips']])


def snapshot(ue,source,slot):
    """Both variants use the exact same top mip from one frozen state."""
    check(slot in DYNAMIC+STATIC,'Unexpected snapshot slot')
    probe=ue.CreateMHTextureProbe
    value=source.get_texture_parameter_value(slot)
    parent=source.get_editor_property('parent')
    expected=ue.MaterialEditingLibrary.get_material_instance_texture_parameter_value(parent,slot)
    check(isinstance(expected,ue.Texture2D) and isinstance(value,
          ue.TextureRenderTarget2D if slot in DYNAMIC else ue.Texture2D),
          'Unrecognised sampler or source for '+slot)
    resident=probe.freeze_portrait_texture(value,expected,False)
    check(resident and resident!=value, 'Failed to freeze resident '+slot)
    virtual=probe.freeze_portrait_texture(resident,expected,True)
    check(virtual and virtual!=resident, 'Failed to freeze virtual '+slot)
    textures=dict(resident=resident,virtual=virtual)
    readback={k:json.loads(probe.read_portrait_texture(v)) for k,v in textures.items()}
    verify_pair(readback)
    return textures,readback


def build(ue,world,source,child,textures):
    """Verify inherited shader values and bind only tested maps on two transient instances."""
    parent=source.get_editor_property('parent')
    before=skin.parameters(ue,source)
    check(child.get_editor_property('parent')==parent and
          child.get_path_name().startswith('/Engine/Transient.') and
          skin.switches(ue,child)==dict(skin.switches(ue,parent),**{SWITCH:True}),
          'Unknown virtual skin permutation')
    check(set(textures)==set(DYNAMIC+STATIC) and all(set(pair)==set(MODES) for pair in textures.values()),
          'Missing pairs of frozen maps')
    controls={}
    for mode in MODES:
        active=child if mode=='virtual' else parent
        mid=ue.MaterialLibrary.create_dynamic_material_instance(
            world,active,creation_flags=ue.MIDCreationFlags.TRANSIENT)
        check(mid and mid!=source and mid.get_editor_property('parent')==active,
              'Failed to create a private material')
        mid.copy_parameter_overrides(source)
        check(skin.parameters(ue,mid)==before,'Different inherited skin, eye or makeup values')
        if source.get_editor_property('override_subsurface_profile'):
            mid.set_editor_property('subsurface_profile',source.get_editor_property('subsurface_profile'))
            mid.set_editor_property('override_subsurface_profile',True)
        changed=dict(before['texture'])
        # Install both sets of snapshots on both materials. The static switch alone
        # decides whether the resident or virtual slots are sampled.
        for slot,pair in textures.items():
            for kind,texture in pair.items():
                target=slot+(' VT' if kind=='virtual' else '')
                check(target in before['texture'] and texture.get_path_name().startswith('/Engine/Transient.'),
                      'Unexpected frozen input '+target)
                mid.set_texture_parameter_value(target,texture)
                changed[target]=texture.get_path_name()
        check(skin.parameters(ue,mid)==dict(before,texture=changed),'Unexpected fitted parameter change')
        controls[mode]=mid
    check(skin.parameters(ue,source)==before,'Source mutated by preview')
    return controls


def counters(data,*,minimum=2):
    """Align engine statistics by explicit sample markers. Preserve absent counters as absent."""
    marks=data['samples']
    counts={}
    for row in data['counters']:
        k=str(row['STAT_MakerSample'])
        check(k in marks and k not in counts,'Unpaired or repeated engine sample')
        counts[k]=row
    check(len(marks)>=minimum and set(counts)==set(marks),'Missing engine frames')
    items=[]
    for i,k in enumerate(sorted(marks,key=int)):
        frame=marks[k]
        stats=counts[k]
        check(int(k)==i+1 and frame['frame']==marks['1']['frame']+i and
              stats['stats_frame']==counts['1']['stats_frame']+i,'Non-contiguous engine marker')
        item=dict(sample=int(k),frame=frame['frame'],stats_frame=stats['stats_frame'],
                  frame_ms=frame['delta_ms'])
        if 'gpu_ms' in frame:
            item['gpu_ms']=frame['gpu_ms']
        for field,name in [('NumPageVisible','pages'),('NumPageVisibleResident','available'),
                           ('NumPageVisibleNotResident','misses'),('NumPagesProduced','produced'),
                           ('NumPagePrefetch','prefetch'),('NumPagesPending','pending'),
                           ('TotalPhysicalMemory','pool_bytes'),('TotalPagetableMemory','table_bytes'),
                           ('TotalGPUUploadSize','gpu_upload_bytes')]:
            key='STAT_'+field
            if key in stats:
                value=stats[key]
                check(type(value) is int and value>=0, 'Invalid '+name)
                item[name]=value
        check(all(math.isfinite(v) and v>=0 for v in item.values()),'Invalid editor measurements')
        items.append(item)
    return items
