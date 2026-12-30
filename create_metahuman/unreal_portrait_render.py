"""Reusable studio camera and one-shot Unreal capture for a fitted character."""
import math

SIZE = 1024


def arm_fit(articulation, observations):
    """Select a complete, relaxed arm observation independently of the leg pose."""
    valid = []
    for i, row in enumerate(articulation['views']):
        proof = observations['shots'][i].get('articulated') or {}
        if not proof.get('accepted') or not proof.get('clothing') or row.get('holds'):
            continue
        joints = row['joints']
        keys = [k+'_'+side for side in 'lr' for k in ('upperarm', 'hand')]
        if not all(k in joints for k in keys):
            continue
        # Both wrists must be down. One plausible arm cannot hide the other arm.
        drop = min(joints['upperarm_'+side][2] - joints['hand_'+side][2] for side in 'lr')
        if drop > 0:
            valid.append((drop, i))
    return max(valid)[1] if valid else None


def frame(points, reference, width, height):
    """Fit the head, feet and both hands in a vertical frame with a level horizon.

    Input world coordinates use centimeters and Z up. Focal length stays in the
    1024 pixel calibration grid regardless of target resolution.
    """
    if not (0 < width <= height <= 8192):
        raise ValueError('Expected portrait dimensions')
    required = {'head','hand_l','hand_r','ball_l','ball_r','foot_l','foot_r'}
    if not required <= points.keys() or not all(
            len(p)==3 and all(math.isfinite(x) for x in p) for p in points.values()):
        raise ValueError('Missing or invalid body measurements')
    x, y = reference['ahead'][:2]
    norm = math.hypot(x, y)
    if not math.isfinite(norm) or norm < .01:
        raise ValueError('A level studio camera needs a horizontal direction')
    x, y = x/norm, y/norm
    slope = .133
    cos, sin = math.cos(slope), math.sin(slope)
    ahead, right, down = [x*cos,y*cos,-sin], [-y,x,0.], [-x*sin,-y*sin,-cos]
    def dot(v, axis):
        return sum(a*b for a,b in zip(v, axis, strict=True))
    z0 = min(p[2] for p in points.values())-4
    z1 = points['head'][2]+19
    span = z1-z0
    if not 50 <= span <= 300:
        raise ValueError('Check rest units and the foot pose')
    center = [*points['pelvis'][:2], (z0+z1)/2] if 'pelvis' in points else [*points['head'][:2], (z0+z1)/2]
    distance = 2.45 * span
    at = [c-distance*d for c,d in zip(center,ahead,strict=True)]
    scale = 0.
    for name,p in points.items():
        v = [a-b for a,b in zip(p,at,strict=True)]
        depth = dot(v,ahead)
        if depth <= 0:
            raise ValueError('Body crosses the camera plane')
        margin = 21 if name=='head' else 16 if name.startswith('hand') else 6
        extent = max(abs(dot(v,down))+margin,(abs(dot(v,right))+margin)*height/width)
        scale = max(scale, extent/depth)
    return dict(at=at, ahead=ahead, right=right, down=down, focal=.46*SIZE/scale)


def _expose(lens, bias=2.4):
    import unreal
    post = lens.post_process_settings
    for key, value in (("override_auto_exposure_method", True), ("auto_exposure_method", unreal.AutoExposureMethod.AEM_MANUAL),
                       ("override_auto_exposure_bias", True), ("auto_exposure_bias", bias),
                       ("override_auto_exposure_apply_physical_camera_exposure", True),
                       ("auto_exposure_apply_physical_camera_exposure", False),
                       ("override_vignette_intensity", True), ("vignette_intensity", 0.0)):
        post.set_editor_property(key, value)
    lens.post_process_settings = post
    lens.post_process_blend_weight = 1.0


def refresh_face(unreal, face):
    """Refresh the dynamic face proxy in the capture tick without changing its final slots.

    An editable head can keep alternating between two cached eye tangent
    streams even with identical poses. Re-register one *existing* transient
    override, before any render command, to rebuild the face proxy. Never
    flip global skin-cache or ray-tracing switches, touch an asset, or
    resize the override list of a face that has no dynamic eye overrides.
    """
    if face is None:
        return False
    names = list(map(str, face.get_material_slot_names()))
    if names.count('eyeLeft_shader_shader')!=1 or names.count('eyeRight_shader_shader')!=1:
        return False
    slots = [names.index('eye'+side+'_shader_shader') for side in ('Left','Right')]
    before = list(face.get_editor_property('override_materials'))
    if any(i>=len(before) or not isinstance(before[i],unreal.MaterialInstanceDynamic)
           or face.get_material(i)!=before[i] for i in slots):
        return False
    if before[slots[0]] == before[slots[1]]:
        raise ValueError('The eye materials must be independent')
    index = slots[0]
    try:
        face.set_material(index,None)
    finally:
        face.set_material(index,before[index])
    if (list(face.get_editor_property('override_materials'))!=before or
            any(face.get_material(i)!=before[i] for i in slots)):
        raise RuntimeError('Face changed while refreshing the capture')
    return True


def from_camera(path, at, ahead, down, focal, bias=1.7, hidden=(), ray_tracing=False, persist=False,
                resolution=SIZE, history=3, width=None):
    """One picture from a solved camera: where it was, which way it looked, focal length in pixels of a SIZE picture."""
    import unreal
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    target = unreal.RenderingLibrary.create_render_target2d(world, width or resolution, resolution, unreal.TextureRenderTargetFormat.RTF_RGBA8)
    turned = unreal.MathLibrary.make_rot_from_xz(unreal.Vector(*ahead), unreal.Vector(*[-v for v in down]))
    shot = None
    selected = actors.get_selected_level_actors()
    try:
        shot = actors.spawn_actor_from_class(unreal.SceneCapture2D, unreal.Vector(*at), turned, True)
        lens = shot.capture_component2d
        lens.use_ray_tracing_if_enabled = ray_tracing
        for actor in hidden:
            lens.hide_actor_components(actor)
        lens.texture_target = target
        # Focal length stays in the calibration grid even at a larger output size.
        if resolution!=SIZE:lens.ignore_screen_percentage=True
        lens.fov_angle = 2 * math.degrees(math.atan(SIZE * (width or resolution) / resolution / 2 / focal))
        lens.capture_source = unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR
        lens.capture_every_frame = False
        lens.capture_on_movement = False
        # UE does not apply the eye-adaptation exposure bias without a view state.
        lens.always_persist_rendering_state = persist
        _expose(lens, bias)
        for _ in range(history):
            lens.capture_scene()
        folder, name = path.rsplit("/", 1)
        unreal.RenderingLibrary.export_render_target(world, target, folder, name)
        return path
    finally:
        if shot:
            shot.capture_component2d.texture_target = None
            actors.destroy_actor(shot)
        unreal.RenderingLibrary.release_render_target2d(target)
        if selected:
            actors.set_selected_level_actors(selected)

def set_studio(unreal, actors, camera, center, material, spawned):
    """Build a transient seamless sweep. The caller owns the returned actors."""
    u = unreal
    right = u.Vector(*camera['right'])
    forward = u.Vector(right.y, -right.x, 0)
    origin = u.Vector(center[0], center[1], center[2])
    def add(cls, point, rotation, label):
        actor = actors.spawn_actor_from_class(cls, point, rotation, True)
        if not actor:
            raise RuntimeError('Could not create ' + label)
        spawned.append(actor)
        actor.set_actor_label(label)
        return actor
    sweep = add(u.DynamicMeshActor, origin, u.Rotator(), 'Maker studio sweep')
    component = sweep.get_dynamic_mesh_component()
    component.set_collision_enabled(u.CollisionEnabled.NO_COLLISION)
    vertices, triangles, normals = [], [], []
    rows = [(-420., -.16, 0.)]
    for i in range(41):
        t = i*math.pi/80.
        rows.append((78.+84.*math.sin(t), -.16+84.*(1.-math.cos(t)), t))
    rows.append((162., 430., math.pi/2.))
    for distance, z, t in rows:
        index = len(vertices)
        for side in (-1, 1):
            vertices.append(forward*distance + right*(520.*side) + u.Vector(0,0,z))
            normals.append(forward*(-math.sin(t)) + u.Vector(0,0,math.cos(t)))
        if index:
            triangles.extend([u.IntVector(index-2,index-1,index), u.IntVector(index,index-1,index+1)])
    buffers = u.GeometryScriptSimpleMeshBuffers()
    buffers.vertices, buffers.triangles, buffers.normals = vertices, triangles, normals
    u.GeometryScript_MeshEdits.append_buffers_to_mesh(component.get_dynamic_mesh(), buffers)
    component.set_material(0, material)
    component.set_cast_shadow(False)

    def panel(label, lateral, depth, z, height, width, intensity, color, shadows):
        at = origin + right*lateral - forward*depth + u.Vector(0,0,z)
        goal = origin + u.Vector(0,0,62.)
        actor = add(u.RectLight, at, u.MathLibrary.find_look_at_rotation(at, goal), label)
        light = actor.get_component_by_class(u.RectLightComponent)
        light.set_mobility(u.ComponentMobility.MOVABLE)
        light.set_source_width(width)
        light.set_source_height(height)
        light.set_attenuation_radius(440.)
        light.set_cast_shadows(shadows)
        light.set_light_color(u.LinearColor(*color,1.), False)
        light.set_intensity_units(u.LightUnits.CANDELAS)
        light.set_intensity(intensity)
        light.set_specular_scale(.14 if shadows else 0.)
    panel('Maker full length key', -100., 160., 117., 198., 112., 22., (1.,.945,.89), True)
    panel('Maker full length fill', 130., 98., 70., 154., 125., 9., (.73,.84,1.), False)
    return len(triangles)


def dressed_body(u, actor):
    """Locate a clothed Body component and check both garment regions."""
    body, = [c for c in actor.get_components_by_class(u.SkeletalMeshComponent)
             if c.get_name() == 'Body' and c.is_visible()]
    clothing = []
    for c in actor.get_components_by_class(u.MeshComponent):
        if not c.is_visible() or c == body:
            continue
        if not ('Cloth' in c.get_class().get_name() or any(
                n in c.get_name().lower() for n in ('garment','outfit','top','bottom','pants','shirt','dress'))):
            continue
        names = [m.get_name().lower() for m in c.get_materials() if m]
        if names:
            clothing.extend([c.get_name().lower(), *names])
    if not any(k in name for name in clothing for k in ('outfit','dress','jumpsuit','coverall')):
        for zone in (('shirt','top','jacket','blouse','sweater'),('short','trouser','pants','jean','skirt','bottom')):
            if not any(k in name for name in clothing for k in zone):
                raise ValueError('Load a visible outfit or both top and bottom garments for the full-body render')
    return body


def capture_actor(unreal, actor, file, *, bias=0., width=1408, height=2048):
    """One full-length still from the current actor, with no asset or camera edits."""
    from pathlib import Path
    u = unreal
    destination = Path(file)
    if destination.exists() or destination.suffix.lower() != '.png':
        raise ValueError('Choose a new PNG file for the fitted character')
    body = dressed_body(u,actor)
    points = {}
    for key in ('pelvis','hand_l','hand_r','head','foot_l','foot_r','ball_l','ball_r',
                'lowerarm_l','lowerarm_r','upperarm_l','upperarm_r'):
        if body.get_bone_index(key) < 0:
            raise ValueError('Missing body joint ' + key)
        v = body.get_bone_transform(key).translation
        points[key] = [v.x,v.y,v.z]
    _, rotation = u.get_editor_subsystem(u.UnrealEditorSubsystem).get_level_viewport_camera_info()
    direction = u.MathLibrary.get_forward_vector(rotation)
    camera = frame(points,dict(ahead=[direction.x,direction.y,direction.z]),width,height)
    rt = u.SystemLibrary.get_console_variable_int_value('r.RayTracing') > 0
    selected = u.get_editor_subsystem(u.EditorActorSubsystem).get_selected_level_actors()
    try:
        faces = [f for f in actor.get_components_by_class(u.SkeletalMeshComponent) if f.get_name()=='Face']
        if len(faces)==1:
            refresh_face(u,faces[0])
        from_camera(destination.as_posix(),camera['at'],camera['ahead'],camera['down'],camera['focal'],
                    bias=bias,ray_tracing=rt,persist=True,resolution=height,width=width,history=16)
    finally:
        u.get_editor_subsystem(u.EditorActorSubsystem).set_selected_level_actors(selected)
    with destination.open('rb') as stream:
        header = stream.read(24)
    if (header[:8] != bytes.fromhex('89504e470d0a1a0a') or int.from_bytes(header[16:20],'big') != width
            or int.from_bytes(header[20:24],'big') != height):
        raise RuntimeError('Unreal failed to export the fitted PNG at the requested size')
    return dict(file=str(destination), camera=camera, width=width, height=height,
                exposure=bias, ray_tracing=rt, history=16)


def key_position(center, position, camera, azimuth):
    """Rotate a temporary panel around the gaze midpoint at constant distance."""
    if not math.isfinite(azimuth) or abs(azimuth)>155:
        raise ValueError('Key angle out of range')
    front, right, down = [camera[k] for k in ('ahead','right','down')]
    if (not all(len(a)==3 and abs(math.hypot(*a)-1.)<.001 for a in (front,right,down))
            or max(abs(sum(x*y for x,y in zip(a,b))) for a,b in
                   [(front,right),(front,down),(right,down)])>.001):
        raise ValueError('A calibrated camera basis is required')
    d = math.dist(center,position)
    if not 10.<d<1000.:
        raise ValueError('Verify the panel position in centimetres')
    angle = math.radians(azimuth)
    axis = [-a*math.cos(angle)+b*math.sin(angle)-.12*c for a,b,c in zip(front,right,down)]
    return [x+y*d/math.hypot(*axis) for x,y in zip(center,axis,strict=True)]


def move_key(unreal, face, actor, camera, azimuth):
    """Return a restore handle for a private movable rectangle. Does not change power."""
    if not actor.get_component_by_class(unreal.RectLightComponent):
        raise ValueError('Expected the temporary soft key')
    start = actor.get_actor_location()
    rotation = actor.get_actor_rotation()
    xyz = lambda v:[v.x,v.y,v.z]
    pivots = [xyz(face.get_bone_transform('FACIAL_'+s+'_Eye').translation) for s in 'LR']
    center = [(x+y)*.5 for x,y in zip(*pivots)]
    target = unreal.Vector(*key_position(center,xyz(start),camera,azimuth))
    turn = unreal.MathLibrary.find_look_at_rotation(target,unreal.Vector(*center))
    try:
        actor.set_actor_location_and_rotation(target,turn,False,True)
        if (actor.get_actor_location()-target).length()>.001:
            raise RuntimeError('The key did not move to its registered position')
    except BaseException:
        actor.set_actor_location_and_rotation(start,rotation,False,True)
        raise
    return actor,start,rotation


def hand_pose(fitted, evidence, *, isolated_trial=False):
    """Allow a palm/forearm candidate only on its own calibrated body and camera.

    Contact trials may be read back on a throwaway sequence before review.
    Production requires a measured native release and separate registration.
    """
    if not fitted.get('body') or evidence.get('source') != fitted.get('source') or not fitted.get('source'):
        raise ValueError('Different hand reference')
    changes = {}
    for side, data in evidence['sides'].items():
        if side not in ('l','r'):
            raise ValueError('Different hand side')
        arm = {'lowerarm_'+side,'hand_'+side}
        digits = {d+'_%02d_'%j+side for d in ('thumb','index','middle','ring','pinky') for j in (1,2,3)}
        release = data.get('release') or {}
        pose = release if release.get('tracks') else data.get('fingers') or {}
        tracks = pose.get('tracks')
        if not tracks:
            continue
        if not isolated_trial and (pose.get('holds') or not pose.get('native_contacts_verified')
                                   or not pose.get('registered')):
            continue
        expected = arm if pose is release else arm|digits
        correction = pose.get('contact_adjustment',{})
        if correction.get('tracks'):
            support = correction['elbow']
            if support not in ('fixed','visible','occluded') or (
                    support=='occluded' and 'lowerarm_'+side not in fitted.get('missing',())):
                raise ValueError('Different elbow observation')
            if support!='fixed':
                expected=expected|{'upperarm_'+side}
            if set(correction['tracks'])!=expected-digits:
                raise ValueError('Unexpected contact correction')
            tracks = dict(tracks,**correction['tracks'])
        if set(tracks)!=expected or any(len(q)!=4 or not math.isclose(math.hypot(*q),1.,abs_tol=1.e-6)
                                        for q in tracks.values()):
            raise ValueError('Unverified hand keys')
        changes.update(tracks)
    return changes


def read_hand_pose(component, names):
    """Return world transforms from the evaluated animation, including corrective joints."""
    if len(names)!=component.get_num_bones() or any(
            component.get_bone_index(k)!=i for i,k in enumerate(names)):
        raise ValueError('Different body skeleton')
    values = []
    for key in names:
        t = component.get_bone_transform(key)
        p,q,s = t.translation,t.rotation,t.scale3d
        row = [p.x,p.y,p.z,q.x,q.y,q.z,q.w,s.x,s.y,s.z]
        if not all(map(math.isfinite,row)) or min(row[7:])<=0:
            raise ValueError('Invalid native body transform')
        values.append(row)
    return values
