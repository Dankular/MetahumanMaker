"""Keep per-region edge evidence independent across lights, distances and visibility controls."""
try:
    from .portrait_vellus import REGIONS, _check
except ImportError:
    from portrait_vellus import REGIONS, _check

def coverage(cases, observed):
    """Report one station at a time. Do not equate screen size with an observed runtime LOD."""
    _check(set(cases)==set(observed) and cases,'Missing visibility angle')
    result={k:{} for k in REGIONS}
    for key,case in cases.items():
        row=observed[key]
        _check(row.keys()==set(case['regions']),'Different edge gate')
        for zone,data in row.items():
            track=result[zone].setdefault(case['light'],{})
            _check(str(case['span']) not in track, 'Duplicate camera step')
            edge=data['edge']
            control=data['control']
            point=dict(tips=data['tips'],pixels=edge['pixels'],control_pixels=control['pixels'])
            for layer in ('stock','added','extra_over_stock','stock_over_extra','combined'):
                if not edge['pixels'] or not control['pixels'] or layer not in edge:
                    continue
                a=edge[layer]
                b=control[layer]
                # Score localization at the surface edge independently of the sign of a highlight.
                point[layer]=dict(signal=a['fraction'],neighbour=b['fraction'],p95=a['p95'],
                                  repeat=a['p95_noise'],stable=a['stable'],
                                  local=bool(a['stable']>=16 and a['fraction']>1.5*b['fraction']
                                             and a['fraction']-b['fraction']>.02))
            track[str(case['span'])]=point
    return result
