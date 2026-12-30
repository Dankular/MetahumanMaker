"""Opt-in UE Python commandlet adapter for an isolated, content-only project.

stage_chaos(job) expects a project file, a 32 hex 'run' ID, a DNA fingerprint,
and a list of layers. Each layer has 'name', 'kind' (muscle or fat), 'mesh'
(a copied skeletal mesh package), 'mesh_hash', 'anchors' (joint name to radius
in cm) and 'density_kg_cm3'. Muscle layers also need 'bone' and 'bone_hash'.
Package names omit the object suffix. No materials, scene, original packages,
or plugin templates are saved. The graph for activation remains unevaluated.
"""
from hashlib import sha256
import math
from pathlib import Path
import re


def _validate(job):
    if not re.fullmatch('[a-f0-9]{64}', job['dna']) or not re.fullmatch('[a-f0-9]{32}', job['run']):
        raise ValueError('Missing rig fingerprint or run identifier')
    folder = '/Game/PortraitLab/' + job['run']
    names = set()
    for layer in job['layers']:
        name = layer['name']
        if not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,40}', name) or name.lower() in names:
            raise ValueError('Missing or repeated simulation layer')
        names.add(name.lower())
        if layer['kind'] not in ('muscle', 'fat') or (layer['kind'] == 'fat' and 'bone' in layer):
            raise ValueError('Only muscle layers take an activation graph')
        for field in ('mesh', 'bone') if layer['kind'] == 'muscle' else ('mesh',):
            package = layer[field]
            if (not re.fullmatch(r'/Game/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+', package)
                    or package.startswith(folder + '/')
                    or not re.fullmatch('[a-f0-9]{64}', layer[field + '_hash'])):
                raise ValueError('Expected a checked local package')
        density = float(layer['density_kg_cm3'])
        if not math.isfinite(density) or density <= 0. or not layer['anchors']:
            raise ValueError('Missing density or explicit anchors')
        for key, radius in layer['anchors'].items():
            if not re.fullmatch(r'[A-Za-z0-9_]+', key) or not math.isfinite(radius) or radius <= 0.:
                raise ValueError('Invalid native anchor')
    if not names:
        raise ValueError('Empty simulation job')
    return folder


def _tet(u, graph, mesh, layer):
    """Build the stock tetrahedral graph with explicit native bone constraints."""
    ed = u.DataflowEditorBlueprintLibrary
    def prop(node, key, value):
        if not ed.set_dataflow_node_property(graph, node, key, str(value)):
            raise ValueError('Dataflow property rejected ' + str(key))
    def connect(from_node, output, to_node, pin):
        if not ed.connect_dataflow_nodes(graph, from_node, output, to_node, pin):
            raise ValueError('Dataflow connection rejected ' + str(pin))
    def add(kind, label, slot, y=700):
        return ed.add_dataflow_node(graph, kind, label, u.Vector2D(650 + slot * 320, y))
    start = 'InputSkeletalMesh'
    prop(start, 'SkeletalMesh', mesh.get_path_name())
    previous = 'CreateTetrahedron (Isostuffing)'
    prop(previous, 'Method', 'TetWild')
    prop(previous, 'IdealEdgeLengthRel', .06)
    prop(previous, 'MaxIterations', 30)
    for i, (bone, radius) in enumerate(layer['anchors'].items()):
        joint = add('FSkeletalMeshBoneDataflowNode', 'Bone_' + bone, i, 1080)
        anchor = add('FKinematicInitializationDataflowNode', 'Pin_' + bone, i)
        prop(joint, 'BoneName', bone)
        prop(anchor, 'Radius', radius)
        connect(start, 'SkeletalMesh', joint, 'SkeletalMesh')
        connect(start, 'SkeletalMesh', anchor, 'SkeletalMeshIn')
        connect(joint, 'BoneIndexOut', anchor, 'BoneIndexIn')
        connect(previous, 'Collection', anchor, 'Collection')
        previous = anchor
    n = len(layer['anchors'])
    tissue = add('FSetFleshDefaultPropertiesNode', 'ElasticProperties', n)
    prop(tissue, 'Density', layer['density_kg_cm3'])
    prop(tissue, 'VertexDamping', .1)
    bind = add('FGenerateSurfaceBindings', 'BoundSurface', n + 1)
    connect(previous, 'Collection', tissue, 'Collection')
    connect(tissue, 'Collection', bind, 'Collection')
    connect(start, 'SkeletalMesh', bind, 'SkeletalMeshIn')
    connect(bind, 'Collection', 'FleshAssetTerminal', 'Collection')


def _activation(u, obj, graph, mesh, bone, tet):
    script = u.get_editor_subsystem(u.DataflowScriptingSubsystem)
    inputs = {'MuscleSkeletalMesh': mesh, 'BoneSkeletalMesh': bone}
    for key, asset in inputs.items():
        script.set_variable_override(obj, key, asset.get_path_name())
    info = script.get_dataflow_instance_info(obj)
    values = {row.name: row.value for row in info.variable_overrides}
    node = script.set_node_properties(graph, 'MuscleFleshAsset', {'FleshAsset': tet.get_path_name()})
    reference = {p.name: p.value for p in node.properties}
    if (any(asset.get_path_name() not in values.get(key, '') for key, asset in inputs.items())
            or tet.get_path_name() not in reference.get('FleshAsset', '')):
        raise ValueError('Unverified muscle graph references')


def stage_chaos(job):
    """Explicit commandlet call only. Always allocate fresh package names."""
    folder = _validate(job)
    import unreal as u
    project = Path(job['project']).resolve(strict=True)
    live = Path(u.Paths.convert_relative_path_to_full(u.Paths.get_project_file_path())).resolve(strict=True)
    flags = u.SystemLibrary.get_command_line().lower().split()
    if (project != live or project.suffix.lower() != '.uproject' or
            not {'-run=pythonscript', '-nullrhi', '-unattended'} <= set(flags)):
        raise ValueError('Run in an explicitly selected unattended NullRHI commandlet')
    content = (project.parent / 'Content').resolve(strict=True)
    if content.parent != project.parent or (content / folder[6:]).exists():
        raise ValueError('Project must have a fresh, private destination')
    def file(package):
        path = (content / (package[6:] + '.uasset')).resolve(strict=True)
        if not path.is_relative_to(content) or path.stat().st_nlink != 1:
            raise ValueError('Package is outside the private project or hard linked')
        return path
    def load(layer, field):
        path = layer[field]
        if sha256(file(path).read_bytes()).hexdigest() != layer[field + '_hash']:
            raise ValueError('Copied skeletal package changed')
        obj = u.load_asset(path)
        if not isinstance(obj, u.SkeletalMesh) or obj.get_path_name().partition('.')[0] != path:
            raise ValueError('Missing or redirected skeletal input')
        return obj
    meshes = []
    for layer in job['layers']:
        mesh = load(layer, 'mesh')
        skeleton = mesh.get_editor_property('skeleton')
        bone = load(layer, 'bone') if layer['kind'] == 'muscle' else None
        if not skeleton or (bone and skeleton != bone.get_editor_property('skeleton')):
            raise ValueError('Different native skeletons')
        meshes.append((mesh, bone, skeleton))
    def create(name, template, mesh, skeleton):
        asset = u.AssetToolsHelpers.get_asset_tools().create_asset(
            name, folder, u.FleshAsset, u.FleshAssetFactory())
        if not asset or asset.get_path_name().partition('.')[0] != folder + '/' + name:
            raise ValueError('Unexpected output destination')
        source = u.load_asset('/ChaosFlesh/Templates/' + template)
        if not source or not u.DataflowEditorBlueprintLibrary.set_dataflow_from_template(source, asset):
            raise ValueError('Stock Chaos Flesh template unavailable')
        graph = asset.get_dataflow_asset()
        if not graph or graph == source:
            raise ValueError('Missing private Dataflow graph')
        asset.set_editor_property('skeletal_mesh', mesh)
        asset.set_editor_property('skeleton', skeleton)
        return asset, graph
    def save(obj):
        if str(obj.get_dataflow_terminal()) != 'FleshAssetTerminal':
            raise ValueError('Unexpected Dataflow terminal')
        if not u.EditorAssetLibrary.save_loaded_asset(obj, False):
            raise RuntimeError('Private simulation package could not be saved')
        path = obj.get_path_name().partition('.')[0]
        return dict(package=path, sha256=sha256(file(path).read_bytes()).hexdigest())
    results = {}
    for layer, (mesh, bone, skeleton) in zip(job['layers'], meshes, strict=True):
        name = layer['name']
        tet, graph = create('Tet_' + name, 'DF_SkeletalToTetMesh', mesh, skeleton)
        _tet(u, graph, mesh, layer)
        if not u.DataflowBlueprintLibrary.evaluate_dataflow(graph, tet):
            raise RuntimeError('Native tetrahedralization failed')
        result = results[name] = dict(tet=save(tet))
        if bone:
            muscle, graph = create('Activation_' + name, 'DF_Muscle', mesh, skeleton)
            _activation(u, muscle, graph, mesh, bone, tet)
            result['muscle'] = save(muscle)
    return dict(dna=job['dna'], layers=results, solver_run=False, activation_evaluated=False,
                pending=['Validate mass, bindings, gravity and coupled motion.',
                         'Paint and verify individual muscle origins and insertions before activation.'])
