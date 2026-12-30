"""Verify a private surface proposal on a calibrated rig before photographing it.

This comparison is LOD0 only. Native assembly can propagate a high-resolution
head change to other levels even if the input DNA has identical lower meshes.
"""
from pathlib import Path
import hashlib
import json


def _stamp(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def validate(plan, source, candidate, assembly, confirmation, *, face, levels, seam_mm):
    """Check all rigid components against the base. Reject unexpected head movement."""
    if (plan['active'] or plan['visual_verified'] or plan['lods']!=[0] or plan['changed_bones']
            or plan['source']['full_dna']!=plan['parent'] or plan['sha256']==plan['parent']
            or plan['locked_welds']!=92 or plan['layout']!=source['bound_layout']
            or source['matched']!=92 or source['max_weld_mm']>.005 or not 0<=seam_mm<=.005
            or source['face']==face or any(source[k]!=v for k,v in plan['source'].items())):
        raise ValueError('Different source geometry or collar')
    if (candidate['sha256']!=plan['sha256'] or confirmation['imported']!=plan['sha256']
            or candidate['binding']['bound_parent']!=plan['parent'] or candidate['binding']['profile_trial']!=_stamp(plan)
            or candidate['binding']['layout']!=plan['layout'] or 'SUCCESS' not in confirmation['import']
            or candidate['targets']!=confirmation['active']['target'] or candidate['dna']!=source['dna']
            or candidate['parent']!=source['parent'] or assembly['full_dna']!=plan['parent']):
        raise ValueError('Unverified shape or assembly')
    if (len(levels)!=8 or [v['index'] for v in levels]!=list(range(8))
            or any(not 0<=row['motion_mm']<=plan['maximum_mm']+.01 for row in levels)
            or not 0<=levels[0]['import_mm']<=.001
            or not 0<=levels[0]['delta_error_mm']<=.001 or levels[0]['changed']<=0
            or abs(levels[0]['motion_mm']-plan['maximum_mm'])>.001):
        raise ValueError('Unverified native deltas')
    release = plan['checks']['release']
    guards = {k:v for k,v in plan['checks'].items() if k!='release'}
    if (not release['surface']['passed'] or release['contacts']['introduced'] or
            not guards['profile']['surface']['passed']):
        raise ValueError('Unsafe profile or release')
    if (set(guards)!=set(plan['views']) or not {'profile','support','primary','oblique'}<=set(guards)
            # Moving the target contour changes which triangles face the
            # profile camera. Preserve winding in the three protected images
            # and check actual 3D normals and intersections in all four.
            or any(v['contacts']['introduced'] or not v['mesh']['tested'] or v['mesh'].get('blocked')
                   or v['mesh']['max_edge_strain']>.22 for v in guards.values())
            or any(guards[k]['winding_changes'] or guards[k]['contour_px']>.01 for k in ('primary','support','oblique'))):
        raise ValueError('Unprotected silhouette or unsafe mesh')
    return dict(status='trial_only',source=source['full_dna'],applied=plan['sha256'],
                trial=_stamp(plan),parent_assembly=_stamp(source),layout=source['bound_layout'],
                face=face,reference_face=source['face'],source_pose=plan['views'],version=plan['version'],
                key=plan['key'],approval=plan['approval'],levels=levels,seam_mm=seam_mm,
                verified_lods=[0],selected=False)


def bind_trial(proof, baseline, current, registration, layer):
    """A distinct assembly stamp prevents mixing baseline and candidate images."""
    source = _stamp(baseline)
    updated = _stamp(current)
    if (proof['status']!='trial_only' or proof['selected'] or proof['verified_lods']!=[0]
            or proof['parent_assembly']!=source or registration['assembly']!=source
            or proof['applied']!=current['full_dna'] or proof['source']!=baseline['full_dna']
            or proof['face']!=current['face'] or proof['reference_face']!=baseline['face']
            or proof['layout']!=current['bound_layout'] or current['max_weld_mm']!=proof['seam_mm']
            or proof['version']!=current['version'] or source==updated
            or any(current[k]!=baseline[k] for k in (
                'dna','parent','body','skeleton','version','bound_layout','matched','layout'))):
        raise ValueError('Different native actor in the profile trial')
    views=proof['source_pose']
    if (set(registration['views'])!=set(views) or layer['assembly']!=source or layer['key']!=proof['key']
            or layer['approval']!=proof['approval'] or layer['camera']!=views['profile']['registered']
            or layer['pose']!=views['profile']['pose'] or layer['role']!='profile'
            or any(views[k]['pose']!=v['pose'] or views[k]['camera']!=v['source']
                   for k,v in registration['views'].items())):
        raise ValueError('Different registered portrait poses')
    return dict(registration,assembly=updated,baseline=source,trial=proof['trial']), dict(
        layer,assembly=updated,trial=proof['trial'],baseline=source)


def export_face(editor, worker, face, output, observed):
    """Check the actual actor and archive its native LOD0, independent of the importer."""
    if face.get_predicted_lod_level()!=0 or face.get_editor_property('forced_lod_model')!=1:
        raise ValueError('Use forced LOD0 for the profile trial')
    from array import array
    points=editor.get_mesh_data_for_conforming(face.get_editor_property('skeletal_mesh_asset'))[0]
    if len(points)!=33845:
        raise ValueError('Different face topology')
    values=[(p.x,p.y,p.z) for p in points[:24049]]
    if worker.surface_hash(values,24049)!=observed:
        raise ValueError('Different posed actor')
    path=Path(output)
    if not path.exists():
        with path.open('xb') as f:
            array('f',(x for pt in values for x in pt)).tofile(f)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=observed:
        raise ValueError('Different archived actor geometry')
    return observed
