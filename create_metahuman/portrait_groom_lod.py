"""Compare actual renderer-selected groom levels on the same posed mesh and light.

The host captures independently registered frames, with no change to the authored asset.
"""
import json
import math

try:
    from .portrait_vellus import _check, measure
except ImportError:
    from portrait_vellus import _check, measure


# Leave the supplemental coverage active while the stock groom changes detail.
# Go both ways, so level-specific changes can be distinguished from delayed streaming.
SEQUENCE = (
    ('home', 'both', None), ('off', 'off', None), ('extra', 'added', None),
    ('near', 'both', 0), ('next', 'both', 1), ('far', 'both', 2),
    ('back', 'both', 1), ('return', 'both', 0), ('release', 'both', None),
)


def observe(bridge, added, stock):
    """Call directly after the last camera draw, on the same game tick."""
    out = {}
    for key, component in (('added',added),('stock',stock)):
        data = json.loads(bridge.capture_groom_representation_state(component))
        out[key] = {k:data[k] for k in ('requested_lod','component_visible','groups')}
        validate(out[key])
    return out


def validate(record):
    groups = record['groups']
    for group in groups:
        counters={'auto_lod','active_curves','active_points','screen_size'}
        if counters.intersection(group):
            _check(counters<=group.keys() and type(group['auto_lod']) is bool and
                   type(group['active_curves']) is type(group['active_points']) is int
                   and 0<=group['active_curves']<=group['active_points'] and
                   math.isfinite(group['screen_size']) and group['screen_size']>=0,
                   'Invalid continuous groom measurement')
    _check(isinstance(groups,list) and groups and
           {g['group'] for g in groups}==set(range(len(groups))) and
           all(g['geometry'] in {'STRANDS','CARDS','MESHES','NONE'} and
               type(g['instance_available']) is type(g['lod_visible']) is bool and
               math.isfinite(g['selected_lod']) and g['selected_lod']>=-1 for g in groups) and
           type(record['component_visible']) is bool and type(record['requested_lod']) is int and
           record['requested_lod']>=-1, 'Invalid groom representation state')


def request(bridge, component, level):
    """Use a component request. Readback, and only readback, establishes selection."""
    _check(type(level) is int and level>=-1 and
           bridge.request_portrait_groom_lod(component,level),'Could not request groom detail')


def visibility(data):
    validate(data)
    drawn=[g for g in data['groups'] if g['instance_available'] and
           g['lod_visible'] and g['selected_lod']>=0 and g['geometry']=='STRANDS']
    return bool(data['component_visible'] and drawn)


def transitions(start, controls):
    """Record actual group decisions. Invisible groups can retain a previous LOD.

    A renderer reporting an inactive group at the last successful level is recorded
    as hidden. It cannot certify which level it would use if re-enabled.
    """
    _check(set(controls)=={label for label,_,_ in SEQUENCE}, 'Incomplete transition sweep')
    original = start['stock']['requested_lod']
    _check(all(len(rows)>=2 for rows in controls.values()),'Missing repeated readback')
    result={}
    for label,mode,request_level in SEQUENCE:
        want=original if request_level is None else request_level
        observed=controls[label]
        for pair in observed:
            for key, expected in (('added',mode!='off'),('stock',mode=='both')):
                item=pair[key]
                validate(item)
                _check(item['component_visible']==expected and
                       item['requested_lod']==(want if key=='stock' else start[key]['requested_lod']),
                       'Different request or component state')
        if mode!='both':
            continue
        def keys(row):
            return [[g['group'],g['selected_lod'],g['lod_visible'],g['geometry'],g['instance_available']]
                    for g in row['stock']['groups']]
        states=[keys(row) for row in observed]
        steady=all(state==states[0] for state in states)
        selected=steady and all(group[4] and group[1]>=0 and
                                (want<0 or int(group[1])==want) for group in states[0])
        # A renderer can use level 0 as a continuous strand representation while
        # reducing the draw count. Preserve both repetitions, including any
        # differences in curve count. Never call this an exact discrete level.
        counts={key:[[dict(g) for g in row[key]['groups']] for row in observed]
                for key in ('stock','added')}
        def represented(g):
            if not g['instance_available'] or g['selected_lod']<0:
                return False
            if g['geometry']=='NONE':
                return not g['lod_visible']
            if g['geometry']=='STRANDS' and g['lod_visible'] and g.get('auto_lod'):
                return g['active_curves']>0 and g['active_points']>=g['active_curves']
            return True
        confirmed=steady and all(represented(g) for rows in counts.values()
                                 for groups in rows for g in groups)
        result[label]=dict(steady=steady,requested=want,groups=states[0],readings=counts,
                           resolved=confirmed,
                           selected=bool(selected),stock=all(visibility(v['stock']) for v in observed),
                           extra=all(visibility(v['added']) for v in observed))
    retrace=all(result[a]['groups']==result[b]['groups'] for a,b in (
        ('near','return'),('next','back'),('home','release')))
    return dict(levels=result,retrace=retrace,selected=all(v['selected'] for v in result.values()),
                resolved=all(v['resolved'] for v in result.values()),
                maintained=all(v['extra'] for v in result.values()))


def compare(frames, tips):
    """Measure absolute changes at each level, transitions and return hysteresis."""
    _check(set(frames)=={item[0] for item in SEQUENCE},'Incomplete transition frames')
    def pair(a,b):
        values=measure(dict(added=frames[a],off=frames[b]),tips)
        if not values['edge']['pixels'] or not values['control']['pixels']:
            return dict(local=False,pixels=0)
        edge=values['edge']['added']
        ctrl=values['control']['added']
        return dict(pixels=values['edge']['pixels'],neighbour=ctrl['fraction'],**edge,
                    local=bool(edge['stable']>=16 and edge['fraction']>1.5*ctrl['fraction']
                               and edge['fraction']-ctrl['fraction']>.02))
    seen={name:pair(name,'off') for name in frames if name!='off'}
    steps={a+'_'+b:pair(a,b) for a,b in (
        ('near','next'),('next','far'),('far','back'),('back','return'),
        ('near','return'),('next','back'),('home','release'))}
    return dict(coverage=seen,steps=steps,maintained=all(v['local'] for v in seen.values()),
                retrace=all(not steps[k]['local'] for k in ('home_release','near_return','next_back')))
