"""Check identity reuse, per-view locks and portable fitted cosmetics."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'create_metahuman'))
import portrait_makeup as mu
import portrait_pigment as pigment
import portrait_pipeline as pipeline
import portrait_dna_writer as writer
import portrait_measurements as measurements
import portrait_queue as queue
from unreal_portrait_render import refresh_face


def digest(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()


class FitStage(unittest.TestCase):
    def test_registered_stack_checks_all_eyes_poses_and_repeats(self):
        group=dict(role='primary',assembly='body',camera='camera',
                   tail=dict(label='Brow',token='roots'),
                   temple=dict(label='Lock',mode='fitted',donor='Long',roots=30,approval='accepted'))
        choices=dict(appearance=dict(primary=group))
        readback=dict(role='primary',assembly='body',camera='camera',signature=digest(group),
                      tail=dict(label='Brow',token='roots',curves=4),temple=group['temple'].copy())
        source=dict(optics={side:dict(material=dict(roughness=.1)) for side in 'LR'},
                    motion='rig',light_review=False,makeup='face',strands=['Vellus'])
        reg=dict(camera='camera',body='applied',pose='tracked')
        evidence=dict(aligned_checks=dict(views=dict(primary=reg),assembly='body'),
                      selected_views=dict(readback=dict(primary=source)))
        eye={side:dict(material=dict(roughness=.1)) for side in 'LR'}
        frames={key:dict(metadata=digest(key),frame=digest('pixels')) for key in ('control','repeat')}
        view=dict(reg,readback=readback,motion='rig',light_review=False,makeup='face',optics=dict(eyes=eye),
                  layers=['Vellus','Brow','Lock'],frames=frames)
        proof=dict(roles=dict(primary=view),assembly='body',signature=digest(choices))
        def verify():
            queue.check_appearance_pairs(choices,evidence,proof)
        verify()
        for row,key,replacement in ((eye['R']['material'],'roughness',.17),(view,'pose','other'),
                                    (view,'layers',['Vellus','Brow','Brow']),(readback['temple'],'mode','hidden'),
                                    (view,'makeup','default'),(readback['tail'],'token','new'),
                                    (frames,'repeat',frames['control'])):
            old=row[key]
            row[key]=replacement
            with self.assertRaises(ValueError):
                verify()
            row[key]=old
        verify()

    def test_independent_hdr_iris_relief_sclera_glints_and_heldout_arc(self):
        import portrait_iris_sensor as sensor
        y,x=np.indices((128,128))
        r=np.hypot(x-64,y-64)
        gate=dict(iris=r<48,fibres=(r<42)&(r>20),sclera=r>54,radius=48.)
        def pair(px=64):
            sample=np.full((2,128,128,3),.2,dtype=np.float32)
            sample[:,63:66,px-1:px+2,:]=2.
            return sample
        native=pair()
        active=pair()
        active[:,gate['fibres'],:]+=.025*np.cos(x[gate['fibres']][:,None]*1.3)
        check=sensor.normal_response(gate,fitted=active,zero=native,native=native,restored=active)
        self.assertEqual(check['status'],'isolated')
        leaked=active.copy()
        leaked[:,gate['sclera'],:]+=.02
        self.assertEqual(sensor.normal_response(gate,fitted=leaked,zero=native,native=native,
                                                restored=leaked)['status'],'held')
        offsets=[-8,-4,0,4,8]
        expected=np.array([[64.5+p,64.5] for p in offsets])
        results=sensor.reflection_arc(gate,offsets,[pair(64+p) for p in offsets],expected)
        self.assertEqual(results['trajectory']['status'],'smooth')
        frames=[pair(64+p) for p in offsets]
        frames[1]=pair(56)
        self.assertNotEqual(sensor.reflection_arc(gate,offsets,frames,expected)['trajectory']['status'],'smooth')
        with self.assertRaises(ValueError):
            sensor.normal_response(gate,fitted=active[0],zero=native,native=native,restored=active)

    def test_native_iris_requires_both_shader_and_real_held_out_response(self):
        import unreal_iris_response as iris
        config={'r.IrisNormal':1,'r.ClearCoatNormal':0,'r.Substrate':0,'r.RayTracing':1}
        eye=dict(strength=1.26,map=True,baked=False,custom=True,master=iris.MASTER)
        self.assertEqual(iris.route(config,1,eye),'enabled')
        self.assertEqual(iris.route(config,3,dict(eye,map=False)),'inactive_input')
        self.assertEqual(iris.route(config,3,dict(eye,strength=0)),'inactive_input')
        self.assertEqual(iris.route(dict(config,**{'r.IrisNormal':0}),1,eye),'requires_restart')
        self.assertEqual(iris.route(dict(config,**{'r.Substrate':1}),1,eye),'unverified_renderer')
        self.assertEqual(iris.route(config,1,dict(eye,baked=True)),'unverified_branch')
        region=dict(fibres='broad',short_band='broad',sclera='hold')
        result=dict(enabled=dict(stock=region,zero=region,glints='stable'),disabled_null=True,
                    isolated=True,disabled_glints='stable')
        check=dict(verified=True,motion='smooth',lights=dict(primary=result,oblique=result))
        receipt=dict(renderer=config,checks=dict(L=check,R=check),
                     coverage=dict(frames=84,eyes=2,lights=2,positions=5,returns=3))
        receipt['digest']=digest(receipt)
        live=dict(renderer=config,material_quality=1,matching_camera=True,matching_measured_setup=True,
                  proof=receipt['digest'],eyes={k:dict(matching_material=True,verified=True,strength=1.26)
                                                   for k in 'LR'})
        snap=dict(renderer=config,material_quality=1,eyes={k:dict(eye,status='enabled') for k in 'LR'})
        self.assertTrue(iris.checked(snap,receipt,live)['eyes']['L']['tested_setup'])
        live['matching_camera']=False
        live['eyes']['R']['strength']=0.
        actual=iris.checked(snap,receipt,live)['eyes']
        self.assertTrue(actual['L']['active'])
        self.assertFalse(actual['L']['tested_setup'])
        self.assertFalse(actual['R']['active'])
        receipt['coverage']['frames']=0
        with self.assertRaises(ValueError):
            iris.checked(snap,receipt,live)
        del receipt['digest']
        live['proof']=receipt['digest']=digest(receipt)
        self.assertFalse(iris.checked(snap,receipt,live)['eyes']['L']['active'])

    def test_surface_trial_has_a_distinct_stamp_and_never_switches_a_protected_camera(self):
        import unreal_profile_shape as api
        base=dict(full_dna='a',dna='h',face='a0',layout='u',bound_layout='v',matched=92,
                  parent='p',skeleton='bones',body='mesh',max_weld_mm=.0001,version='x')
        new=dict(base,full_dna='b',face='b0')
        fixed=dict(pose='raw',camera='cam',registered='mounted')
        plan=dict(status='trial_only',selected=False,verified_lods=[0],parent_assembly=digest(base),
                  applied='b',source='a',reference_face='a0',face='b0',seam_mm=.0001,layout='v',
                  version='x',trial='trial',key='k',approval='ok',source_pose=dict(profile=fixed))
        reg=dict(assembly=digest(base),views=dict(profile=dict(source='cam',pose='raw')))
        layer=dict(assembly=digest(base),key='k',approval='ok',camera='mounted',pose='raw',role='profile')
        bound,pose=api.bind_trial(plan,base,new,reg,layer)
        self.assertEqual(bound['assembly'],digest(new))
        self.assertEqual(pose['baseline'],reg['assembly'])
        self.assertEqual(layer['assembly'],digest(base))
        for changed in (dict(new,body='other'),dict(new,face='a0'),dict(new,matched=91)):
            with self.assertRaises(ValueError):
                api.bind_trial(plan,base,changed,reg,layer)
        with self.assertRaises(ValueError):
            api.bind_trial(plan,base,new,reg,dict(layer,camera='changed'))

    def test_jaw_decision_requires_signed_assembly_and_protects_the_other_views(self):
        import copy
        full=dict(dna='child',full_dna='body')
        views={k:dict(pose='raw-'+k,body='standing',camera=k) for k in ('primary','support','profile')}
        checks=dict(assembly=digest(full),views=views,registration=digest(views))
        item=dict(key='0'*64,role='profile',locked=True,restored=True,visual_review=True,applied=False,
                  blocked=[],assembly='body',version='map',dna='child',release_stations={},tests={},inputs={})
        for zone in ('throat','neck','lip','fold','tip','chin'):
            name=zone+'/0'
            target=zone=='chin'
            item['release_stations'][name]=True
            item['inputs'][name]=dict(target=target)
            item['tests'][name]=dict(status='improved' if target else 'protected',passed=target,regressed=False,
                                     gain=1. if target else 0.,repeat_noise=.25)
        item['approval']=digest(item)
        trial=dict(key=item['key'],assembly='body',dna='child',version='map',applied=False,profile=item,
                   protected=dict(primary='raw-primary',support='raw-support'))
        evidence=dict(jaw=trial,standing=dict(assembly=full),mounted_views=views,aligned_checks=checks)
        fit=dict(dna='child',materials=dict(version='map'),evidence=evidence)
        review=dict(dna='child',version='map',items=dict(jaw_profile=dict(report=item['approval'],keep=True)))
        self.assertEqual(queue.profile_choice(fit,review)['role'],'profile')
        self.assertIsNone(queue.profile_choice(fit,dict(review,items={})))
        self.assertIsNone(queue.profile_choice(fit,dict(review,version='old')))
        other=copy.deepcopy(fit)
        other['evidence']['standing']['assembly']['full_dna']='another'
        with self.assertRaises(ValueError):
            queue.profile_choice(other,review)
        item['tests']['lip/0']['regressed']=True
        with self.assertRaises(ValueError):
            queue.profile_choice(fit,review)
        del item['approval']
        item['approval']=review['items']['jaw_profile']['report']=digest(item)
        with self.assertRaises(ValueError):
            queue.profile_choice(fit,review)

    def test_patch_registration_shows_motion_and_rejects_flat_areas(self):
        import unreal_portrait_assembly as native
        frame=np.zeros((100,200),np.uint8)
        frame[:,:95]=np.random.default_rng(42).integers(0,200,(100,95),np.uint8)
        test=np.roll(frame,(3,-2),axis=(0,1))
        checks=native.patch_motion(frame,test,test,dict(eyes=(40,46),flat=(140,63),edge=(1,1)),radius=16,travel=9)
        self.assertTrue(checks['eyes']['observed'])
        self.assertAlmostEqual(checks['eyes']['first']['dx'],-2,delta=.03)
        self.assertAlmostEqual(checks['eyes']['first']['dy'],3,delta=.03)
        self.assertLess(checks['eyes']['noise']['shift_px'],.04)
        self.assertFalse(checks['flat']['observed'])
        self.assertFalse(checks['edge']['observed'])

    def test_move_each_camera_without_changing_lens_or_pose(self):
        import copy
        import unreal_portrait_assembly as native
        import portrait_support as support
        vector = [0,-.25,.73]
        positions = {'L':[3,8,161],'R':[-3,8,161]}
        label='Portrait eye reflection'
        def shift(p):
            return [x+y for x,y in zip(p,vector)]
        eyes = {s:dict(translation=p,rotation=[0.,0.,0.,1.]) for s,p in positions.items()}
        second = {s:dict(translation=shift(p),rotation=[0.,0.,0.,1.]) for s,p in positions.items()}
        base = dict(pose='raw',optics=eyes,lights={label:dict(position=[20,71,146])})
        assembly = dict(matched=92,dna='d',version='v',max_weld_mm=.0001)
        source = dict(choices=digest({}),dna='d',version='v',readback=dict(primary=base))
        camera = dict(role='primary',at=[34,76,148],focal=1450)
        lamps = {label:dict(position=shift([20,71,146]))}
        capture = dict(pose='raw',body='still',optics=second,camera=camera,lights=lamps)
        pair = dict(control=capture,repeat=copy.deepcopy(capture))
        proof = dict(source=digest(source),choices=digest({}),views=dict(primary=pair),assembly=assembly)
        def align(d):
            return native.bind_views(source,d,assembly,choices={},shift_cm=vector)
        out = align(proof)
        station = out['views']['primary']
        np.testing.assert_allclose(station['at'],shift(camera['at']),atol=1.e-10)
        self.assertEqual(station['source'],digest(camera))
        self.assertEqual(camera['at'],[34,76,148])
        # Moving one eye or changing a lamp is not camera motion.
        for change in ('pose','gaze','eye','lamp'):
            bad = copy.deepcopy(proof)
            for row in bad['views']['primary'].values():
                if change=='pose': row['pose']='new'
                if change=='gaze': row['optics']['R']['rotation'][1]=.003
                if change=='eye': row['optics']['R']['translation'][1]+=.15
                if change=='lamp': row['lights'][label]['position'][2]-=.15
            with self.assertRaises(ValueError):
                align(bad)
        bad = copy.deepcopy(proof)
        bad['views']['primary']['repeat']['camera']['focal']+=1
        with self.assertRaises(ValueError):
            align(bad)
        # Keep the original nose-mount tolerance when rebasing the support key.
        p,q=[50,82,143],[54,25,123]
        binding=dict(camera='c',pose='b',light=dict(position=q),
                     panel=dict(centre=[0,12,153],original=dict(position=p),candidate=dict(position=[51,82,143])))
        mount=dict(source='c',body='b',relative={'Portrait diffuse bounce':q,'Portrait soft key':p},
                   shift_cm=vector)
        with self.assertRaises(ValueError):
            support.mounted_panel(binding,shift(q))
        rebased=support.mounted_panel(binding,shift(q),mount=mount)
        np.testing.assert_allclose(rebased['original']['position'],shift(p))
        with self.assertRaises(ValueError):
            support.mounted_panel(binding,shift([54,25,123.01]),mount=mount)
        with self.assertRaises(ValueError):
            support.mounted_panel(binding,shift(q),mount=dict(mount,body='other'))

    def test_eye_pose_and_liner_need_two_independent_responses(self):
        row=dict(dna='child',view=dict(role='primary'),joint_offsets={},raw=dict(eyeUpperLidUpL=.5,eyeLookLeftR=.25))
        candidate=dict(eyeUpperLidUpL=.4,eyeLookLeftR=.28)
        channels={'eye specular':.58,'eye radius':3.}
        test=dict(inputs=dict(raw=candidate,liner=.5),
                  L=dict(closer=['gap'],further=[],unresolved=['edge']),
                  R=dict(closer=['gaze'],further=[],unresolved=[]))
        base=dict(dna='child',version='maps')
        review=dict(keep=True,report='1'*64,film='2'*64,film_support='3'*64,test='candidate')
        evidence=dict(eye_alignment=dict(**base,sha256=review['report'],checks=dict(candidate=test),
                                         camera=digest(row['view'])))
        for k,setting in [('film','optical'),('film_support','settings')]:
            evidence[k]=dict(**base,sha256=review[k],checks={s:dict(softspot={setting:channels}) for s in 'LR'})
        fit=dict(dna='child',materials=dict(version='maps'),evidence=evidence)
        optics=dict(lights={'Portrait eye reflection':dict(specular=.58,radius=3.)})
        capture=dict(dna='child',label='e0_candidate_0',offsets={},camera=row['view'],optical=optics,
                     makeup=dict(linerR=.36,linerL=.32),eye_pose=candidate,base=digest(dict(dna='child',raw=candidate)))
        decision=pipeline.eye_choice(fit,row,review,capture)
        self.assertEqual(decision['unresolved']['L'],['edge'])
        pose=pipeline.reviewed_eyes(row,decision,'maps')
        self.assertEqual(pose['raw'],candidate)
        with self.assertRaises(ValueError):
            pipeline.reviewed_eyes(pose,decision,'maps')
        with self.assertRaises(ValueError):
            pipeline.reviewed_eyes(dict(row,view=dict(role='support')),decision,'maps')
        pipeline.verify_eyes(decision,capture['makeup'],optics)
        with self.assertRaises(ValueError):
            pipeline.verify_eyes(decision,dict(linerR=.35,linerL=.32),optics)
        self.assertIsNone(pipeline.eye_choice(fit,row,dict(review,film='0'*64),capture))
        test['R']['further']=['margin']
        self.assertIsNone(pipeline.eye_choice(fit,row,review,capture))

    def test_iris_adjustment_requires_both_views_and_preserves_pose(self):
        key='Iris Global Saturation'
        info = dict(variable=key,original=1.2,value=1.,eyes={
            s:{'iris.saturation':{'status':'closer'}} for s in 'LR'})
        fit = dict(dna='child',materials=dict(version='maps'))
        report = dict(dna='child',version='maps',applied=False,views={
            name:dict(index=i,series={'control':dict(frames=list('abcdef'),tests={'trial':info})})
            for i,name in enumerate(('front','support'))})
        rule=pipeline.iris_colour(fit,report)
        self.assertEqual(rule['resolved'],{'0':['L','R'],'1':['L','R']})
        row=dict(dna='child',view=dict(role='primary'),trial=dict(eye_optics={key:1.2}),joint_offsets={})
        choices=dict(iris=dict(rule,dna='child',version='maps'))
        selected,layers=pipeline.reviewed_pose(row,choices,'maps')
        self.assertEqual(layers,['iris'])
        self.assertEqual(row['trial']['eye_optics'][key],1.2)
        self.assertEqual(selected['trial']['eye_optics'][key],1.)
        with self.assertRaises(ValueError):
            pipeline.reviewed_pose(selected,choices,'maps')
        with self.assertRaises(ValueError):
            pipeline.reviewed_pose(row,choices,'other')
        info['eyes']['L']['iris.saturation']['status']='further'
        self.assertIsNone(pipeline.iris_colour(fit,report))
        info['eyes']['L']['iris.saturation']['status']='closer'
        report['views'].pop('support')
        self.assertIsNone(pipeline.iris_colour(fit,report))

    def test_published_frame_checks_the_selected_head_and_both_irises(self):
        base=dict(source='parent',dna='child',sha256='d'*64,makeup={},grooms={},
                  fields=dict(version='maps',source='source',installed=['lip_wet','lip_dry']),
                  pose_input='a'*64,view_role='primary',eye_settings=dict(eyes={
                      side:dict(material={'Iris Global Saturation':1.2}) for side in 'LR'}))
        fit=dict(parent='parent',dna='child',
            materials=dict(fields={'lip_wet':{},'lip_dry':{}},manifest='source',version='maps'),
            view_choices=dict(primary=dict(name='cheek',combined='a'*64),
                iris=dict(variable='Iris Global Saturation',value=1.2,version='maps',dna='child')))
        self.assertEqual(pipeline.verify_capture(fit,base)['reviewed'],['iris','cheek'])
        with self.assertRaises(ValueError):
            pipeline.verify_capture(fit,dict(base,pose_input='b'*64))
        base['eye_settings']['eyes']['L']['material']['Iris Global Saturation']=1.
        with self.assertRaises(ValueError):
            pipeline.verify_capture(fit,base)

    def test_projected_lids_independent_of_vertex_order_and_redetection(self):
        a = np.array([[x,y] for y in (40,58) for x in (0,20,40)],float)
        b = a.copy()
        b[3:,1]+=2
        template = {'crv_eyelid_'+name+'_'+s:dict(mesh='head_lod0_mesh',vIDs=ids)
                    for name,ids in [('upper',[1,2,0]),('lower',[5,3,4])] for s in 'lr'}
        marks = {name+'_'+k:[x,y] for name,y in [('top',40),('low',58)]
                 for k,x in [('left',0),('mid',20),('right',40)]}
        controls = {s:dict(width_px=54,down=[0,1],tracking=marks) for s in 'LR'}
        tracked = {s:dict(status='tracking_only',disagreement=['center'],stations={
            k:dict(gap_px=[1.9,2.1],target_px=[3.5,4.],threshold_px=.5)
            for k in ('left','center','right')}) for s in 'LR'}
        def run():
            return pipeline.lid_geometry(a,b,template,controls,tracked)
        ok=run()['L']
        self.assertEqual(ok['status'],'geometry_and_tracking')
        self.assertEqual(ok['redetection_conflicts'],['center'])
        self.assertEqual(ok['stations']['center']['lower']['vertex'],4)
        b[1,0]+=1
        self.assertEqual(run()['L']['status'],'held')
        b[1]=a[1]
        tracked['R']['stations']['center']['gap_px']=[-2.1,-2.]
        self.assertEqual(run()['R']['status'],'held')
        template['crv_eyelid_lower_l']['vIDs'][0]=-1
        with self.assertRaises(ValueError):
            run()

    def test_registered_profile_locks_source_and_rejects_mixed_views(self):
        row=dict(dna='child',view=dict(role='profile',at=[1,2,3]),raw={'jaw':.23})
        fit=dict(parent='parent',dna='child',geometry=dict(actual_mesh='native'),materials=dict(version='maps'))
        binding=dict(row=digest(row),original=row['view'],fields='maps',mesh='native',parent='parent',dna='child',
                     candidate=dict(row['view'],at=[1,2,4]))
        tests={name+'/0':dict(status='improved') for name in ('lip','chin','throat','fold','tip')}
        tests.update({'neck/'+str(i):dict(status='unresolved') for i in range(3)})
        proof=dict(tests=tests,variable='camera',locked_except_camera=True,version='maps',applied=False,
                   frames=dict.fromkeys('abcd'),dna='child',binding=binding,token=digest(binding),
                   held_out=list(tests),registration=dict(registration_supported=True))
        fit['evidence']=dict(constrained=proof)
        result,key=pipeline.guarded_view(fit,row,2)
        self.assertEqual(key,'constrained')
        self.assertEqual(result['raw'],row['raw'])
        self.assertEqual(result['view'],binding['candidate'])
        with self.assertRaises(ValueError):
            pipeline.guarded_view(fit,result,2)
        tests['neck/1']['status']='regressed'
        self.assertEqual(pipeline.guarded_view(fit,row,2),(row,None))
        tests['neck/1']['status']='unresolved'
        proof['held_out'].remove('neck/0')
        self.assertEqual(pipeline.guarded_view(fit,row,2),(row,None))

    def test_receipt_bound_queue_and_cross_character_rejection(self):
        a,b,v = 'c'*64,'b'*64,'a'*64
        frame = b'rendered image data'
        h = hashlib.sha256(frame).hexdigest()
        fit = dict(schema='maker-portrait-1',dna=a,parent=b,geometry=dict(sha256=a,parent=b),
                   materials=dict(version=v,inputs=dict(dna=a,parent=b)),
                   runtime=dict(dna=b),anatomy=dict(dna=b),
                   render=dict(frame=h,mounted=['iris_normal.R'],makeup=['lipUpper']))
        replay = dict(status='verified',identical=True,dna='d'*64,files=12,selected=False)
        profile = dict(dna=a,version=v,locked=True,applied=False,tests={})
        assembled = queue.attach(fit,dict(clean=replay,profile=profile))
        tasks = assembled['queue']
        self.assertEqual(list(tasks),['L%02d'%i for i in range(1,31)])
        self.assertEqual(tasks['L09']['state'],'partial')
        self.assertIn('iris_normal.L',tasks['L09']['missing'])
        self.assertEqual(tasks['L20']['scope'],'fresh identity')
        self.assertEqual(tasks['L22']['state'],'missing')
        self.assertEqual(tasks['L29']['state'],'missing')
        self.assertNotIn('queue',fit)
        for changes in (dict(dna=b),dict(version='e'*64),dict(locked=False),dict(applied=True)):
            with self.assertRaises(ValueError):
                queue.attach(fit,dict(profile=dict(profile,**changes)))
        with self.assertRaises(ValueError):
            queue.attach(fit,dict(clean=dict(replay,selected=True)))
        with self.assertRaises(ValueError):
            queue.attach(fit,dict(profile=profile),unavailable=dict(profile='unavailable'))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'fit.json'
            marker = path.with_name('receipt.json')
            image = path.with_name('current.png')
            image.write_bytes(frame)
            def publish():
                path.write_text(json.dumps(assembled),encoding='utf-8')
                receipt = dict(fit_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               source=b,dna=a,sha256=h,makeup=['lipUpper'],
                               fields=dict(version=v,installed=['iris_normal.R']))
                marker.write_text(json.dumps(receipt),encoding='utf-8')
            publish()
            summary = queue.load(path)
            self.assertEqual(summary['items'],tasks)
            report = summary['report']
            page = queue.details(path,report,'L20',limit=2,page=1)
            self.assertEqual(len(page['rows']),2)
            self.assertEqual(page['page'],1)
            selected = queue.details(path,report,'L20',search='FILEs 12')
            self.assertEqual(selected['rows'],[['files','12']])
            for bad in [dict(source=-1),dict(source=12),dict(page=-1),dict(limit=10000)]:
                with self.assertRaises(ValueError):
                    queue.details(path,report,'L20',**bad)
            with self.assertRaisesRegex(ValueError,'Fit changed'):
                queue.details(path,'0'*64,'L20')
            image.write_bytes(b'other image')
            with self.assertRaisesRegex(ValueError,'image'):
                queue.load(path)
            image.write_bytes(frame)
            path.write_bytes(path.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'report'):
                queue.load(path)
            tasks['L09']['state']='mounted'
            publish()
            with self.assertRaisesRegex(ValueError,'Refresh'):
                queue.load(path)

    def test_registration_respects_neck_and_keeps_projection_centre(self):
        camera = dict(role='profile',at=[0,5,0],right=[1,0,0],down=[0,0,-1],ahead=[0,-1,0],
                      focal=3520.,f=1760.,centre=[256.,256.])
        anchors = dict(tip=dict(error_px=[0.,0.],sigma_px=3.),
                       ear=dict(error_px=[0.,0.],sigma_px=8.))
        prior = dict(camera=camera,anchors=anchors,registration_supported=True,mirrored_input=False)
        observations = dict(tip=[311.,244.],ear=[154.,296.])
        rows = [dict(y=y,reference=312.,control=312.1,repeat=312.15,
                     candidate=315.,again=315.05) for y in (414.,423.)]
        args = [prior,observations,rows,camera]
        result = pipeline.neck_registration(*args)
        new = result['candidate']
        check = result['registration']
        for k in ('at','focal','f'):
            self.assertEqual(camera[k],new[k])
        self.assertAlmostEqual(check['anchors']['tip']['radial_px'],0.)
        self.assertLess(check['worst_constraint_delta_px'],.25)
        self.assertFalse(check['contour_approved'])
        self.assertFalse('angles' in camera)
        self.assertNotEqual(camera['down'],new['down'])
        with self.assertRaisesRegex(ValueError,'bounded'):
            pipeline.neck_registration(*args,maximum_deg=.45)
        for option in (dict(again=290.),dict(y=414.),dict(control=float('nan'))):
            with self.assertRaises(ValueError):
                pipeline.neck_registration(prior,observations,[rows[0],dict(rows[1],**option)],camera)

    def test_hidden_and_malformed_eyes_do_not_supply_pigment(self):
        from PIL import Image
        frame = Image.new('RGB',(128,128))
        self.assertEqual(pigment.observe(frame,np.zeros((478,2)))['status'],'held')
        self.assertEqual(pigment.observe(frame,np.zeros((68,2)))['status'],'held')
        with self.assertRaises(ValueError):
            pigment.native_curves(np.zeros((400,2)),{})
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/'signed.exr'
            data = np.full((16,16,3),[-.1,.07,.35],dtype=float)
            pigment.field_file(target,data)
            self.assertEqual(target.read_bytes()[:4],bytes.fromhex('762f3101'))
            data[0,0,1] = np.nan
            with self.assertRaises(ValueError):
                pigment.field_file(target,data)

    def test_eye_capture_refresh_preserves_reordered_overrides(self):
        class Engine:
            class MaterialInstanceDynamic:
                pass
        class Head:
            def __init__(self):
                self.values=[Engine.MaterialInstanceDynamic(),None,Engine.MaterialInstanceDynamic()]
                self.log=[]
            def get_material_slot_names(self):
                return ['eyeRight_shader_shader','head_shader_shader','eyeLeft_shader_shader']
            def get_material(self,i):
                return self.values[i]
            def get_editor_property(self,key):
                assert key=='override_materials'
                return self.values
            def set_material(self,i,value):
                self.values[i]=value
                self.log.append(i)
        f=Head()
        before=list(f.values)
        self.assertTrue(refresh_face(Engine,f))
        self.assertEqual(f.values,before)
        self.assertEqual(f.log,[2,2])
        f.values.pop()
        self.assertFalse(refresh_face(Engine,f))
        self.assertEqual(f.log,[2,2])

    def test_cross_stream_timing(self):
        src = b'Application,ProcessID,SwapChainAddress,MsBetweenPresents,MsGPUTime\n'
        src += b'UnrealEditor.exe,75,A,9,7\nUnrealEditor.exe,75,B,32,14\n'
        src += b'UnrealEditor.exe,75,A,11,8\nUnrealEditor.exe,75,B,36,NA\n'
        a,b = measurements.present_trace(src,75,budget_ms=33.)['streams']
        self.assertEqual(a['metrics']['gpu_ms']['maximum'],8.)
        self.assertEqual(b['unavailable']['gpu_ms'],[1])
        self.assertNotIn('gpu_ms',b['metrics'])
        self.assertEqual(b['missed_budget'],[1])
        with self.assertRaises(ValueError):
            measurements.present_trace(src,74,budget_ms=33.)

    def test_visibility_uses_both_exposures(self):
        p=np.full((478,2),128.)
        p[33,0],p[263,0]=48.,205.
        frame=np.full((256,256),117,np.uint8)
        pair=[frame,frame,frame-3,frame-3]
        row=measurements.visibility_regions(pair,p)['regions']['nose']
        self.assertEqual(row['darker'],row['pixels'])
        pair[3]=frame
        self.assertEqual(measurements.visibility_regions(pair,p)['regions']['nose']['darker'],0)

    def test_patch_layout_limits(self):
        layout = [22.]
        for k in range(22):
            n = 54 + int(k < 10)
            layout.extend([1.,0.,0.,0.,1.,0.,0.,0.,n]+[0.]*n)
        base = np.array(layout)
        indices,groups = writer.columns(base)
        self.assertEqual(len(indices),22*27)
        self.assertEqual((groups == 'position').sum(),22*3)
        self.assertEqual(indices[:4].tolist(),[6,7,8,10])
        for column, v in [(0,21.), (1, np.nan), (5,0.), (9,0.), (9,1400.)]:
            invalid = base.copy()
            invalid[column] = v
            with self.assertRaises(ValueError):
                writer.columns(invalid)

    def test_rounding_is_not_a_new_fit(self):
        columns = np.array([3,5])
        base = np.zeros(7)
        solver = dict(basis='a',method='b',revision=1,columns=2,vertices=3,target=4)
        old = dict(solver=solver,coefficients={'3':.12,'5':-.3})
        def reuse(step,prior=old):
            return writer.reusable_step(base,base,columns,np.array(['position','shape']),
                                        np.array(step),solver,prior)
        self.assertEqual(reuse([.12+1.e-10,-.3])[0].tolist(),[.12,-.3])
        self.assertIsNone(reuse([.12,-.3000002]))
        self.assertIsNone(reuse([.12,-.3],dict(old,solver=dict(solver,target=5))))
        self.assertIsNone(reuse([.12,-.3],dict(old,coefficients={'4':0.})))
        self.assertIsNone(reuse([.12,-.3],None))
        self.assertIsNone(reuse([.12,np.nan]))

    def test_profile_only(self):
        camera = {'role':'profile'}
        row = {k:[.1,0.,0.] for k in pipeline.THROAT}
        locked = sorted(row)[0]
        changed = dict(row)
        changed.update({k:[.04,0.,0.] for k in pipeline.SUPPORT})
        support = dict(absolute=True,neutral=dict(passed=True),mesh=dict(tested=True,min_normal_cosine=.99),
                       collar_motion_mm=0,added_controls=sorted(pipeline.SUPPORT),replacement=changed,
                       frozen=[locked],retraced_gain_px=[1.,.7,.6])
        profile = dict(camera=digest(camera),trial=dict(additional_skin_support=support))
        fit = dict(correctives=dict(side_projections=dict(profile=profile)))
        self.assertEqual(pipeline.profile_trial(fit,camera,row),changed)
        self.assertFalse(pipeline.SUPPORT.intersection(row))
        with self.assertRaises(ValueError):
            pipeline.profile_trial(fit,dict(camera,yaw=2),row)
        support['replacement'][locked] = [.13,0.,0.]
        with self.assertRaises(ValueError):
            pipeline.profile_trial(fit,camera,row)

    def test_cheek_isolated_from_other_poses(self):
        joint = 'FACIAL_R_12IPV_CheekL2'
        row = dict(dna='a',view=dict(role='main'),joint_offsets={joint:[.04,0.,0.]})
        one = dict(status='trial_only',units='cm delta',tag='cheek.R',staged_row=digest(row),
                   check=dict(improved=True,blocked=[]),mesh=dict(tested=True),
                   joint_offsets={joint:[.04,0.,0.]})
        checked = dict(main_0=dict(optical=dict(cheek_trial=dict(R=one))))
        fit = dict(dna='a',correctives=dict(registered=checked))
        result = pipeline.cheek_trial(fit,row,0,'R')
        self.assertEqual(result[joint],[.08,0.,0.])
        with self.assertRaises(ValueError):
            pipeline.cheek_trial(fit,dict(row,joint_offsets=result),0,'R')
        for change in [{},{'FACIAL_L_12IPV_CheekL2':[.05,0.,0.]},{joint:[.14,0.,0.]}]:
            one['joint_offsets'] = change
            with self.assertRaises(ValueError):
                pipeline.cheek_trial(fit,row,0,'R')

    def test_no_lid_average_or_wrong_camera(self):
        def sample(low, top=-.18):
            arc = dict(top=top,low=low,gap=low-top)
            return dict(status='measured',arcs={k:dict(arc) for k in ('left','center','right')},width_px=260.)
        records = {k:dict(L=sample(v),R=sample(v)) for k,v in
                   [('reference',.19),('control',.13),('repeat',.129)]}
        records['reference']['R']['arcs']['left'] = dict(top=-.18,low=.08,gap=.26)
        trials = pipeline.lid_proposal(records)
        self.assertEqual(trials['L']['status'],'trial_only')
        self.assertEqual(trials['R']['status'],'held')
        row = dict(raw=dict(eyeLowerLidUpL=.08,eyeUpperLidUpR=.2),dna='d')
        view = dict(index=1,frames=dict(reference='r',control='f'*64,repeat='e'*64),
                    staged_row=digest(row),measurements=records,lids=trials)
        proof = dict(dna='d',version='v',views=dict(support=view),gate=2048)
        fit = dict(dna='d',materials=dict(version='v',inputs=dict(photos=['x','r'])))
        result = pipeline.lid_trial(fit,row,1,proof)
        self.assertEqual(result['eyeUpperLidUpR'],.2)
        self.assertEqual(result['eyeLowerLidUpL'],0.)
        self.assertNotIn('eyeLowerLidDownR',result)
        self.assertEqual(result['eyeLowerLidDownL'],.24)
        with self.assertRaises(ValueError):
            pipeline.lid_trial(fit,row,0,proof)
        with self.assertRaises(ValueError):
            pipeline.lid_trial(fit,dict(row,raw=result),1,proof)
        records['repeat']['L'] = sample(.21)
        with self.assertRaises(ValueError):
            pipeline.lid_trial(fit,row,1,proof)
        self.assertEqual(pipeline.lid_proposal(records)['L']['status'],'held')

    def test_side_specific_makeup_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            plan = dict(schema='native-makeup-v4',regions={})
            fitted = {}
            for k,v in [('lipUpper',3),('linerL',3),('lowerR',4)]:
                target = root/f'v{v}'/(k+'.exr')
                target.parent.mkdir(exist_ok=True)
                payload = k.encode()
                target.write_bytes(payload)
                sha = hashlib.sha256(payload).hexdigest()
                fitted[k] = (sha,.6)
                plan['regions'][k] = dict(sha256=sha)
            recipe = mu.recipe(root,plan,fitted,native_mesh='a'*64)
            self.assertEqual(mu.fields(root,recipe)['lowerR'],target)
            self.assertEqual(mu.adjust({'lipUpper':.6,'linerL':.8},{'lips':.5,'liner':0.}),{'lipUpper':.3})
            for bad in [dict(lips=1.1),dict(sweep=0.),dict(lower=float('nan'))]:
                with self.assertRaises(ValueError):
                    mu.adjust({},bad)
            target.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                mu.fields(root,recipe)
            recipe['layers']['lowerR']['file'] = '../other.exr'
            with self.assertRaises(ValueError):
                mu.fields(root,recipe)


class EyeReflectionTargets(unittest.TestCase):
    def test_registered_original_sensor_and_split_reflection(self):
        import portrait_reflections as rf
        # Analytic annulus, aperture and two distinct reflections.
        y,x = np.indices((120,180))
        radius = np.hypot(x-90,y-60)
        patch = np.full((120,180,3),170,np.uint8)
        patch[radius<=28] = [65,38,19]
        patch[radius<9] = 8
        patch[(x-90)**2+(y-55)**2<=4] = 246
        patch[(x-78)**2+(y-55)**2<=4] = 217
        record = dict(status='measured',sensor_scale=2.,width_px=280.,iris_center=[191.,126.],
                      radius_px=56.,canthus_midpoint=[191.,126.],down=[0.,1.],iris={'valid':True})
        record['tracking'] = {a+'_'+k:[191.+d,h] for a,h in [('top',77.),('low',175.)]
                              for k,d in [('left',-80.),('mid',0.),('right',80.)]}
        row = rf.measure(patch,record,shift=(10.,5.))
        self.assertEqual(len(rf.compact(row)),2)
        self.assertEqual(row['bands']['iris']['rgb'],[65.,38.,19.])
        self.assertEqual(row['bands']['sclera']['rgb'],[170.,170.,170.])
        for side in ('left','right'):
            self.assertTrue(row['edges'][side]['resolved'])
            self.assertAlmostEqual(row['edges'][side]['gate_px'],56.,delta=2.)
        self.assertEqual(rf.measure(patch,dict(record,sensor_scale=8.))['status'],'resolution_limit')
        with self.assertRaises(ValueError):
            rf.measure(patch,dict(record,down=[1.,1.]))

    def test_incremental_color_and_repeat_release_guards(self):
        import portrait_reflections as rf
        def eye(s):
            return dict(reliable_color=True,bands={'iris':{'saturation':s}})
        catalogue = {slot:dict(scalars={'Iris Global Saturation':1.2},switches={'Is Right Eye':slot=='4'})
                     for slot in ('3','4')}
        samples = {k:{side:eye(.61) for side in 'LR'} for k in ('control','repeat')}
        samples['reference'] = dict(L=eye(.48),R=eye(.68))
        self.assertEqual(rf.proposal(samples,catalogue,{})['individual_trials'],[])
        samples['reference']['R'] = eye(.47)
        self.assertEqual(rf.proposal(samples,catalogue,{})['individual_trials'],
                         [{'Iris Global Saturation':1.12}])
        def result(release):
            return rf.response(eye(.45),[eye(.6)]*2,[eye(.5)]*2,release)['iris.saturation']['status']
        self.assertEqual(result([eye(.6)]*2),'closer')
        self.assertEqual(result([eye(.6),eye(.49)]),'hold')
        with self.assertRaises(ValueError):
            result([eye(.6)])


class SignedMotion(unittest.TestCase):
    def test_native_mouth_calibration(self):
        from unreal_portrait import motion_profile,motion_weights
        import copy
        dna,version = 'b'*64,'c'*64
        child = dict(dna=dna,materials=dict(version=version))
        self.assertEqual(motion_profile(child),{})
        self.assertEqual(motion_weights({'jawOpen':.5},{}),{})
        side = dict(native=2,heldout=['0.375','0.625'])
        row = dict(status='closer',before=.025,after=.018,release=0.)
        checks = {k:{angle:dict(row) for angle in ('direct','angled')} for k in 'LR'}
        motion = dict(dna=dna,version=version,source='d'*64,status='measured',
                      calibrated=dict(L=1.1,R=1.08),coverage=dict(L=side,R=side),checks=checks)
        child['evidence'] = dict(motion_response=motion)
        profile = motion_profile(child)
        for letter in 'LR':
            keys = ('mouthCornerPull'+letter,'mouthDimple'+letter,'pullDimple'+letter)
            for t in (0.,.25,.375,.5,.625,.75,1.):
                raw = {keys[0]:.48*t,keys[1]:.38*t,'eyeBlinkL':.5,'jawOpen':.2}
                result = motion_weights(raw,profile)
                if .25<t<.75:
                    self.assertEqual(set(result),set(keys))
                    for value in result.values():
                        self.assertAlmostEqual(value,1.+(1. if t==.5 else .5)*(profile['gains'][letter]-1.))
                else:
                    self.assertEqual(result,{})
            self.assertEqual(motion_weights({keys[0]:.24},profile),{})
        self.assertEqual(len(motion_weights(dict(mouthCornerPullL=.24,mouthDimpleL=.19,
            mouthCornerPullR=.24,mouthDimpleR=.19),profile)),6)
        with self.assertRaises(ValueError):
            motion_profile(dict(child,dna='a'*64))
        for invalid in (dict(release=.1),dict(before=.01),dict(after=float('nan')),dict(status='hold')):
            source = copy.deepcopy(child)
            source['evidence']['motion_response']['checks']['L']['angled'].update(invalid)
            with self.assertRaises(ValueError):
                motion_profile(source)
        with self.assertRaises(ValueError):
            motion_weights({'mouthDimpleR':float('nan')},profile)
        with self.assertRaises(ValueError):
            motion_weights({},dict(profile,gains={'L':1.2}))

    def test_shear_directions_mirror_and_return(self):
        import portrait_motion as motion
        rng = np.random.default_rng(101)
        mask = np.ones((64,64),bool)
        for side in (-1.,1.):
            major = np.array([1.,side])/np.sqrt(2.)
            minor = np.array([-side,1.])/np.sqrt(2.)
            tensor = np.zeros(mask.shape+(3,))
            tensor[...,2] = .12*side
            start = rng.normal(size=mask.shape+(2,))
            change = .13*((start@minor)[...,None]*minor-(start@major)[...,None]*major)
            raw = change*[-1.,1.]
            encoded = start*[-1.,1.]
            fixed = motion.slopes(raw)
            actual = dict(change=fixed,repeat=fixed,release=np.zeros_like(fixed))
            seen = motion.review(motion.slopes(encoded),fixed,1.07*fixed,tensor,mask,actual)
            wrong = motion.fixture(encoded,raw,change,tensor,mask)
            for name in ('stretch','compression'):
                self.assertFalse(wrong[name]['expected']['applied'])
                self.assertEqual(seen['principal'][name]['status'],'supported')
                self.assertEqual(motion.paired(seen,seen)[name]['status'],'under')
            actual['release'] = fixed
            bad = motion.review(motion.slopes(encoded),fixed,fixed,tensor,mask,actual)
            self.assertEqual(bad['registration']['status'],'hold')
            self.assertEqual(motion.paired(seen,bad)['stretch']['status'],'hold')
            actual.update(change=np.roll(fixed,1,axis=0),repeat=np.roll(fixed,1,axis=0),
                          release=np.zeros_like(fixed))
            bad = motion.review(motion.slopes(encoded),fixed,fixed,tensor,mask,actual)
            self.assertEqual(bad['registration']['status'],'hold')


class EyeAlignment(unittest.TestCase):
    def test_signed_wing_uses_own_camera_and_protects_lid_root(self):
        import portrait_wing as worker
        record = dict(status='measured',canthus_midpoint=[500.,500.],down=[0.,1.],width_px=200.)
        x = np.arange(1024, dtype='f4')+.5
        source = np.zeros((1024,1024,3),dtype='f4')
        source[480:490,590:660] = [-.52,-.30,-.18]
        neutral = np.full_like(source,[.60,.36,.25])
        projected = np.empty((1024,1024,2),dtype='f4')
        projected[...,0],projected[...,1] = x,x[:,None]

        def observed(heights,widths):
            return dict(wing={str(k):dict(height_px=h,width_px=w,black=20.,skin=150.)
                             for k,h,w in zip((104,110,115,119,122),heights,widths,strict=True)})
        photo = observed([13,9,12,16,19],[38,27,22,17,14])
        base = observed([15,17,15,12,10],[22,14,10,7,5])
        sweep = observed([15,19,17,15,13],[22,15,11,8,6])
        plan = worker.plan(record,'L',photo,[base]*2,[sweep]*2,[base]*2)
        self.assertLess(plan['stations']['110']['height'],17.)
        self.assertGreater(plan['stations']['122']['height'],10.)
        curves={'outerL':np.array([[600,485],[601,490]])}
        result,coverage = worker.field(source,neutral,projected,curves,record,plan)
        self.assertTrue(coverage['unchanged_root'])
        self.assertTrue(np.array_equal(result[:,:602],source[:,:602]))
        self.assertGreater(coverage['changed_texels'],100)
        self.assertTrue(np.all(result<=0.))
        self.assertTrue(np.all(result+neutral>=0.))
        with self.assertRaises(ValueError):
            worker.plan(record,'R',dict(wing={}),[base]*2,[sweep]*2,[base]*2)
        with self.assertRaises(ValueError):
            worker.plan(record,'L',photo,[base]*2,[base]*2,[base]*2)
        with self.assertRaises(ValueError):
            worker.field(source,neutral,projected+500.,curves,record,plan)

    def test_sensor_scale_pupil_edges_liner_and_missing_evidence(self):
        import portrait_eye_alignment as worker
        record = dict(status="measured",canthus_midpoint=[328.,320.],
                      pupil=dict(gate=[356.,320.]),down=[0.,1.],width_px=200.,radius_px=46.)

        def image(scale, offset, delta, gap, paint=10):
            y,x = (np.indices((640//scale,)*2)+.5)*scale+offset
            rgb = np.full(y.shape+(3,),[201,140,130],np.uint8)
            rgb[(x>224)&(x<430)&(y>320-gap)&(y<355)] = [180,176,168]
            rgb[(x>224)&(x<430)&(y<=320-gap)&(y>300-gap)] = paint
            d = np.hypot(x-356-delta,y-320)
            rgb[d<46] = [92,65,41]
            rgb[d<10] = 4
            return worker.measure(rgb,record,'L',scale=scale,shift=(offset,offset))

        target = image(2,7,0,45)
        old = image(1,0,5,55)
        new = image(1,0,1,46)
        self.assertAlmostEqual(target['pupil']['center'][0],356.,delta=.6)
        for key,x in (('left',310.),('right',402.)):
            self.assertAlmostEqual(target['edges'][key]['x_px'],x,delta=2.)
        review = worker.response(target,[old,old],[new,new],[old,old],scale=2)
        self.assertEqual(review['pupil_x']['status'],'closer')
        self.assertEqual(review['limbus_left']['status'],'closer')
        self.assertEqual(review['margin.31.top']['status'],'closer')
        self.assertEqual(review['margin.31.lower']['status'],'hold')
        unstable = worker.response(target,[old,old],[new,new],[old,new],scale=2)
        self.assertEqual(unstable['pupil_x']['status'],'hold')
        blank = worker.measure(np.zeros((640,640,3),np.uint8),record,'L')
        self.assertNotEqual(blank['pupil']['status'],'resolved')
        absent = worker.response(target,[old,old],[new,blank],[old,old],scale=2)
        self.assertEqual(absent['limbus_left']['status'],'unresolved')
        with self.assertRaises(ValueError):
            worker.measure(np.zeros((64,64,3),np.uint8),record,'L')


if __name__ == '__main__':
    unittest.main()
