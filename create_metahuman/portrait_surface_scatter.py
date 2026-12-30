"""Regional Subsurface Profile fitting and reversible Unreal editor preview.

The scatter distance coefficient is a projection of the fitted geometric
bound onto the native face masks. The two sides are checked separately.
Only the reduction both can support is proposed. Unobserved cells keep the
source target. Use portrait_lobes for the directional slope map. It does not expose a tangent BRDF on a shading model
that lacks one.
"""
from contextlib import contextmanager
import math


_SWITCH = 'Scatter Region Adjustments'
_BASE = {'Use Region Adjustments':True, 'Use Face Region Masks':True,
         'Use Virtual Texture':False, 'Use Baked Material':False,
         'Scatter Extra Region Adjustments':False, 'IsBody':False,
         'Roughness Region Adjustments':True, 'Use Roughness Map as Base':False}


def _array(x, shape=None, low=0., high=1.):
    import numpy as np
    a = np.asarray(x,np.float32)
    if ((shape is not None and a.shape!=shape) or not np.isfinite(a).all()
            or a.size==0 or a.min()<low or a.max()>high):
        raise ValueError('Invalid native input, support or regional mask')
    return a


def project(bound, confidence, masks, left, *, wet=None, dry=None, minimum=64):
    """Project relative distance and signed lip roughness deltas.

    The caller supplies linear masks from the actual registered material and
    a per-texel upper bound (e.g. portrait_transport.principled alpha). Use
    disjoint tile partitions. An unsupported side or disagreement in sign
    leaves that control at its authored value. The output distance values
    multiply the original parameters. Roughness values are additive.
    """
    import numpy as np
    cap = _array(bound)
    size = cap.shape
    if len(size)!=2 or not masks or minimum<1 or (wet is None)!=(dry is None):
        raise ValueError('Expected native region masks and paired wet/dry deltas')
    trusted = _array(confidence,size)>=.6
    side = _array(left,size)>.5
    change = np.where(trusted,cap-1.,0.)
    if wet is not None:
        rough = _array(wet,size,-.15,0.)+_array(dry,size,0.,.15)
    y,x = np.ogrid[:size[0],:size[1]]
    folds = (x//5+y//5)%2
    result = dict(distance={},roughness={},checks={})
    for name,value in masks.items():
        if not name.startswith('Face '):
            raise ValueError('Require native face region names')
        mat = _array(value,size)
        targets = {'distance':change}
        if wet is not None and name in ('Face Oral Lip Upper','Face Oral Lip Lower'):
            targets['roughness'] = rough
        rec = result['checks'][name] = {}
        for tag,pred in targets.items():
            tests = rec[tag] = {}
            for s,where in [('L',side),('R',~side)]:
                for f in (0,1):
                    sample = where&(folds==f)&(mat>0.)
                    valid = sample&(mat>=.5)
                    good = valid&trusted if tag=='distance' else valid
                    t = tests[s+str(f)] = dict(cells=int(valid.sum()),supported=int(good.sum()))
                    if t['supported']<minimum:
                        continue
                    w = mat[sample].astype(float)
                    t['delta'] = float(w@pred[sample]/w.sum())
            data = [v['delta'] for v in tests.values() if 'delta' in v]
            if len(data)!=4 or min(data)*max(data)<=0.:
                continue
            delta = min(data,key=abs)
            if abs(delta)>=1.e-4:
                result[tag][name] = 1.+delta if tag=='distance' else delta
    return result


def flags(direct, component):
    """Isolate a lobe on a single diagnostic camera, never on a viewport."""
    if (component not in ('diffuse','bypass','specular','dark') or not direct.get('DirectLighting')
            or any(direct.get(k,True) for k in ('SkyLighting','GlobalIllumination',
                  'ReflectionEnvironment','AntiAliasing','TemporalAA'))):
        raise ValueError('Require a registered isolated direct capture')
    return dict(direct,Diffuse=component in ('diffuse','bypass'),Specular=component=='specular',
                SubsurfaceScattering=component=='diffuse',MegaLights=False)


def switches(ue,parent):
    lib = ue.MaterialEditingLibrary
    return {str(k):bool(lib.get_material_instance_static_switch_parameter_value(parent,k))
            for k in lib.get_static_switch_parameter_names(parent)}


def child(ue,source):
    """Create one transient editor-only permutation. Never edit the original."""
    if not isinstance(source,ue.MaterialInstanceDynamic):
        raise TypeError('Expected an active dynamic face material')
    parent = source.get_editor_property('parent')
    if not isinstance(parent,ue.MaterialInstanceConstant):
        raise ValueError('Require a direct Material Instance Constant parent')
    before = switches(ue,parent)
    if before.get(_SWITCH) is not False or any(before.get(k)!=v for k,v in _BASE.items()):
        raise ValueError('Unsupported native permutation')
    copy = ue.new_object(ue.MaterialInstanceConstant)
    if not copy.get_path_name().startswith('/Engine/Transient.') or copy==parent:
        raise RuntimeError('Expected isolated transient child')
    lib = ue.MaterialEditingLibrary
    lib.set_material_instance_parent(copy,parent)
    if copy.get_editor_property('parent')!=parent or switches(ue,copy)!=before:
        raise RuntimeError('Transient skin did not inherit exact parent')
    if (not lib.set_material_instance_static_switch_parameter_value(copy,_SWITCH,True)
            or switches(ue,copy)!={**before,_SWITCH:True} or switches(ue,parent)!=before):
        raise RuntimeError('Unverified static scatter permutation')
    return copy


def parameters(ue,mid):
    """Resolved values, excluding ephemeral Python wrapper addresses."""
    lib = ue.MaterialEditingLibrary
    def normalise(value):
        if value is None or isinstance(value,float):
            return value
        if isinstance(value,ue.LinearColor):
            return [value.r,value.g,value.b,value.a]
        return value.get_path_name()
    return {kind:{str(k):normalise(getattr(mid,'get_'+kind+'_parameter_value')(k))
                 for k in getattr(lib,'get_'+kind+'_parameter_names')(mid)}
            for kind in ('scalar','vector','texture')}


def clone(ue,world,source,permutation=None):
    """Make an independently adjustable dynamic child. Check all exposed inputs."""
    if not isinstance(source,ue.MaterialInstanceDynamic):
        raise TypeError('Require a dynamic source')
    parent = source.get_editor_property('parent')
    if permutation is not None:
        if (not permutation.get_path_name().startswith('/Engine/Transient.')
                or permutation.get_editor_property('parent')!=parent
                or switches(ue,permutation)!={**switches(ue,parent),_SWITCH:True}):
            raise ValueError('Unverified child material')
        parent = permutation
    mid = ue.MaterialLibrary.create_dynamic_material_instance(
        world,parent,creation_flags=ue.MIDCreationFlags.TRANSIENT)
    if not mid or mid==source or mid.get_editor_property('parent')!=parent:
        raise RuntimeError('Dynamic parent mismatch')
    mid.copy_parameter_overrides(source)
    if parameters(ue,mid)!=parameters(ue,source):
        raise RuntimeError('Failed to preserve fitted skin inputs')
    return mid


def adjust(ue,mid,original,*,distance=None,roughness=None):
    """Apply relative changes only to an independent preview. Verify every slot."""
    if not isinstance(mid,ue.MaterialInstanceDynamic) or mid==original:
        raise ValueError('Require independent preview')
    before = parameters(ue,original)
    if parameters(ue,mid)!=before:
        raise ValueError('Unregistered preview inputs')
    parent = mid.get_editor_property('parent')
    source = original.get_editor_property('parent')
    if parent!=source and (not parent.get_path_name().startswith('/Engine/Transient.')
                            or parent.get_editor_property('parent')!=source):
        raise ValueError('Unexpected material lineage')
    mode = switches(ue,parent)
    if (any(mode.get(k)!=v for k,v in _BASE.items()) or (distance and not mode.get(_SWITCH))):
        raise ValueError('Requested inputs are not active')
    changed = {}
    for prefix,values in [('Scatter Distance ',distance),('Roughness ',roughness)]:
        for name,value in (values or {}).items():
            key = prefix+name
            if (not name.startswith('Face ') or key not in before['scalar'] or not math.isfinite(value)
                    or (not 0.<value<=1. if prefix=='Scatter Distance ' else abs(value)>.15)):
                raise ValueError('Unknown or invalid regional adjustment')
            prior = before['scalar'][key]
            new = prior*value if prefix=='Scatter Distance ' else prior+value
            if not 0.<new<=1.:
                raise ValueError('Out of range regional target')
            changed[key] = new
    for key,value in changed.items():
        mid.set_scalar_parameter_value(key,value)
    current = parameters(ue,mid)
    for key,value in changed.items():
        got = current['scalar'][key]
        if abs(got-value)>1.e-6:
            raise RuntimeError('Failed native readback')
        changed[key] = got
        before['scalar'][key] = got
    if current!=before:
        raise RuntimeError('Unrelated material channel changed')
    return changed


@contextmanager
def mount(component,index,source,trial):
    """The host owns the preview component. Restore even on capture failure."""
    if not trial or source==trial or component.get_material(index)!=source:
        raise ValueError('Unexpected source material')
    try:
        component.set_material(index,trial)
        if component.get_material(index)!=trial:
            raise RuntimeError('Unverified mounted slot')
        yield trial
    finally:
        component.set_material(index,source)
        if component.get_material(index)!=source:
            raise RuntimeError('Unverified original slot')
