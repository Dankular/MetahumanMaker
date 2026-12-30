# Fitting a portrait

Use this fork's source for the portrait tools. The upstream release predates these changes. Build the Alembic helper with `python tools/build_groom_alembic.py --engine <Unreal-root>` using the Visual Studio C++ tools. Build the add-on with `python tools/build.py --addon-only` and install the ZIP from `dist` in Blender. For a live Unreal preview, use the matching editor bridge in the [installation guide](installation.md).

## Blender and Unreal

1. Set one real primary photo. Add separate support views in Photo Fit. Keep **Fit Iris & Tear Film** and **Measure Makeup** enabled. The Photo Fit report stores lip, brow, liner and wing measurements under `portrait_makeup.views`. Generated views cannot provide makeup measurements. When both eyes have usable observations the worker creates a layered eye atlas with independent left and right donors. Adjust **Iris Relief** in the eye controls. Generated views cannot provide iris observations.
2. In Skin Reconstruction, choose the material or generative method, enable colour reconstruction and turn on **Regional Portrait Skin**. Review the region assignment and protect already authored paint. **Filter by Current Deformation** compares the current evaluated mesh with the rest mesh. Keep vertex correspondence. A bake represents that pose. Use another sample to test the return to neutral.
3. Start a live facial review of an assembled character. Enable skin tuning and **Preview Skin & Eyes** to change the current dynamic materials. Check the readback on both eyes and restore the preview before saving permanent skin tuning.
4. Under **Fitted Makeup**, select the local `maker.json` for this head. The nine controls adjust the recorded liner, lower liner, wings, brows, lip colour, cheek colour, eye wash, face marks and edge cleanup. Each side retains its fitted strength. Each update starts from the original base colour. Use a neutral source to avoid applying existing paint twice. These are private material previews. The editable skin shader supports temporary adjustments. Save normal tuning on an assembled head.
5. Use **Render Fitted Person** for the visible clothed actor. The camera fits the current skeleton. The captured image is independent of the upstream character assets.

A local host with calibrated DNA, native groom archives, cosmetic masks and simulation caches can use the same workers for the full portrait stage. A base Blender installation has no access to another project's private fitting records. A missing measurement remains open.

## Inspect a published fit

Open **Review Unreal Face → Portrait Fit Report**. Choose the published `fit.json` beside `current.png` and `receipt.json`. Click **Read Fit Report** and select any item from L01 through L30. This works without an active Unreal connection. Reread the report after rendering. The panel verifies the image, fit, DNA, mounted layers and receipt before displaying a snapshot.

Click a measurement group to inspect the actual values in pages of eight. Enter words in the search box and click **Find**. For example, on L21 select `evidence/mounted_pose` and enter `collar maximum_mm` to see the largest gap after posing. Each read checks the image and receipt again. Reread the report if the render has changed. Only the displayed page is held with the panel.

Each item shows the source of the evidence. A measured result may include a failed trial. A mounted result identifies the part actually read back on the character. Neither is automatic visual approval. Compare the indicated stations against their repeat captures. Original character regressions, fresh stock builds, measurements on the current face and tests on the source body have different identities.

`portrait_queue.attach` joins validated host reports with the fitted stage. Provide only current exposures and their measurements. List missing or stale reports in `unavailable`. Keep rejected results for diagnosis. Recompute the item display after `verify_capture`. Keep raw images and mesh caches in the character workspace.

`portrait_pipeline.reviewed_pose` replays inspected choices against the exact original camera and pose. It can combine a primary cheek change with a verified iris setting, or a separately registered profile camera with a supported local throat change. The capture checks both irises and the final pose fingerprint. A missed measurement, altered weight or changed condition is grounds to repeat a trial.

- **Brows**. `portrait_appearance.release_brow` checks a rollback against every protected point. If it would move the inner brow, `brow_infill` selects individual donor hairs on the fitted skin. Verify the hidden and visible groom on the same actor. Retain the brightness detector warning if the inner peak is noisy. `groom_choice` requires independent tracking and explicit visual inspection for that case.
- **Lids**. `portrait_pipeline.lid_geometry` matches each tracked eyelid point to the control mesh. It measures the same vertex after posing and preserves discrepancies with redetected landmarks. Occlusion, a moved upper margin or disagreement with rendered edge motion holds that side.
- **Iris**. `portrait_reflections` records each sector, clipped glints and scleral brightness. `iris_colour` permits a common saturation trial only with an improvement in the primary and each separate support view, no resolved loss, and matching original and restored controls. A different exposure needs independent evidence.
- **Lips**. `portrait_appearance.support_lips` verifies two independent anchors, upper and lower colours and the restored cosmetic stack. The selected strength applies just to the registered support view.
- **Contacts**. `portrait_anatomy_articulation.fit_hips` aligns the femoral heads and sockets while protecting the knees. `portrait_anatomy_transfer` can move adjacent tissue with the same deformation. Check all surrounding contacts and exterior crossings. Passing the socket tests alone cannot authorize a whole-body change.

## Calibrated layers and body transfer

Run the paired baseline, candidate and restored exposures on the same actor. Store the exact control values, camera, makeup weights and field receipts for each image. The review binds to those files.

- **Eyes and wings** — `portrait_eye_alignment` samples the pupil, margins and liner separately on each side. `portrait_pipeline.eye_choice` requires improvements on both sides, a matching optical test and no measured loss. Bind the groom to its approved baseline before calling `reviewed_eyes`. Verify the recaptured makeup and the reflection light with `verify_eyes`. The unobserved margins stay in the report. `portrait_wing` tests the outer liner independently from the lid so a thicker wing can be held when its density regresses.
- **Support lighting** — `portrait_support` checks the return light and key against paired controls. Activate a choice with `preview_lighting` on its registered view. Restore the same lease before changing camera. A one-code difference can only receive a preview exception after independent repeat captures and an explicit review of the exact images. Its strict hold remains visible.
- **Moving detail** — `portrait_motion` compares directional normal slopes and root motion across released and posed samples. Only controls verified by held-out movement in the measured region enter `unreal_portrait.motion_profile`. Bind the resulting gains to the active material and pose. Do not calibrate a second time on the already adjusted output.
- **Body** — `portrait_body.request` requires independent pose evidence and a user-selected direction for the model. Measure the installed constraint response on an isolated body and evaluate `estimate` inside the sampled range. Call `bind_collar` with the native neck, body, rest pivots and original face to preserve the fitted identity across eight levels. Use `replay` to reproduce the actual solver history on a fresh copy. `check_import` requires the same body, every neck weld, protected face points and joint span after native reimport. A hip joint span provides no circumference or soft-tissue thickness. Drop the earlier preview scale tracks when using a calibrated body. Validate internal meshes and clothing again.
- **Hands** — `portrait_hands` fits finger tracks to registered observations, holds back the fingertips and checks palms and forearms against the posed body surface. `unreal_portrait_render.hand_pose` separates trial rotations from a verified fit. Recheck wrist drift after solving a contact. Use a private animation sequence and verify the active instance.

## Verifying the assembled character

1. Check both the rest seam and the moving seam. `portrait_collar` pairs evaluated body weights with the corresponding neck vertices at LOD 0. Keep all other skin rows and all protected bind transforms intact. Retain the original DNA and fingerprint the new binding separately. The other detail levels require their own motion tests.
2. Use `portrait_body_pose` for the standing pose. Measure both hands against the posed body at several arm settings, including the return to neutral. Apply any clearance limit only to the same body and pose. A finger rotation can transfer independently of a photo's wrist position. Store the observation used for each hand. Treat the studio stance as a separate composition.
3. Bind the animation to the assembled actor. `unreal_portrait_assembly` checks the current body, head, controls and material instances. Save the posed seam, animation tracks and assembly proof with the image. A collar correction can move the face relative to a fixed camera. For each pose, collect two stable readbacks and pass them to `bind_views`. The two eye positions and the eye light must each agree with the translation. Preserve the lens, rotation and original pose. Use `mount_view` only with newly spawned portrait lights and `verify_view` after the pose settles. Compare two new exposures with the original using `patch_motion`. These residuals show whether framing survived the body change. Photo likeness requires its own test.
4. For a highlight test, have `portrait_lobes` compare both the beauty images and the registered surface buffers. Verify the albedo separately. A difference in the colour buffer invalidates a roughness-only comparison.

5. Use `portrait_eye_cycle` on unresized eye captures. Keep the two eyes separate. Compare against paired exposures, run the blink through closure and release, and check the returned raw controls. For small effects, expose linear eye crops and check texture channels, film contact and the iris annulus independently. A texture readback alone cannot show whether a shader input is effective.
6. Use `portrait_anatomy_response` to fit a time-dependent response only on the subset of surface points with measured correspondence. Freeze the coefficients before testing another clip. Record solver time separately from playback. A new body or LOD requires its own transfer check.

## Building the native identity and its cosmetic layers

A calibrated host can call `portrait_dna_writer.columns` on its installed 22-region patch vector, fit just those coefficients, then call `assemble` with its reader, basis, parent, solved step, skin topology, anchors and bind transforms. The writer transfers geometry across the facial meshes and detail levels and verifies the result before returning bytes. Persist the solver inputs with the original parent. Only reuse a previous fitted step if `reusable_step` verifies every coefficient and the solver identity. Keep proposals separate from the saved character.

`portrait_pigment` measures brow and lip evidence, projects eye masks and calibrates liner, colour and edge corrections. Use `portrait_makeup.recipe` with the native mesh fingerprint and fitted signed colour fields. Store the returned JSON beside its EXR subfolders. The editor checks the recipe digest, all field hashes and the actual LOD0 mesh before painting a private base-colour target. The portrait render checks that the fitted layers remain active after skin updates.

`portrait_pipeline.profile_trial` and `cheek_trial` return camera-locked joint offsets for temporary captures. Capture control, candidate, candidate repeat and control repeat under unchanged lights. Test the eye, lip, neck and jaw guards before accepting either. A changed pose or unobserved station requires a new measurement. The lower-lid trial compares each opening at three stations relative to the canthal axis. Maker leaves a side unchanged if the arc measurements disagree. It never uses a lid adjustment to compensate for gaze or flickering reflections.

## Verify the iris shader

**Review Unreal Face** reports the state of each iris independently. A texture reference can be valid while the renderer ignores its normal. The measured path uses the native unified eye material, custom iris enabled, baking disabled, Substrate off, and High or Epic material quality. Other paths remain unverified.

When the iris input needs a restart, use this project setting before starting Unreal. Keep the existing section if it is already present. Shader compilation can take several minutes. Maker reads back the setting and leaves running projects untouched.

```ini
[SystemSettings]
r.IrisNormal=1
```

For L10, hold the eye pose, lid gap, pupil, frame, exposure and other textures fixed. Work with linear floating-point RGB frames. Pass two independent shots per control to `portrait_iris_sensor.normal_response`. Test the fitted normal, native texture, zero strength and fitted return. The masks cover the iris, the visible fibres inside the iris and a separate sclera sample. A specular spot or an overall colour shift cannot demonstrate a fibre response. Measure both broad and short-wavelength changes, mask the reflections and reject sclera leakage. Repeat for two key positions on both renderer settings.

Move the eye light through five equally spaced positions. Feed both repeats and the predicted locations to `portrait_iris_sensor.reflection_arc` for each eye. Inspect spot splitting, motion direction, held-out positions and energy steps. Use `unreal_iris_response.readback` on the actual face and `checked` on the verified captures. The fitted host records the measurements in `evidence/iris_response`, the portable replay in `evidence/iris_sensor` and the live material state in `evidence/iris_route`. A changed camera cannot inherit a previously measured optical match.

The native check used 64 exposures across two startup settings and another 20 for the moving glint. All eight fitted controls gave distinct fibre responses with stable sclera and no more than 0.036 px glint drift. Held-out glint interpolation errors peaked at 0.90 px and 1.05 px, respectively. The ideal sphere prediction missed by up to 5.87 px. One cold baseline showed glint movement and is recorded separately with its repeat test. These results establish independent normal response. L09 and L15 still require their own measurements.

## Match a hairstyle and eye colour to a registered portrait

Each photo may show a different hairstyle. Keep camera-specific accessories separate from the source DNA and the scalp groom.

1. For a loose temple lock, supply the existing points in centimetres, the primary matte and an independent camera to `portrait_temple.refit`. Supply a collision callback that intersects whole segments against the donor head. Keep the donor roots, first segments, widths and UVs. An unsafe fibre falls back to its earlier path.
2. On the assembled head, capture two controls, two exposures with the lock hidden, two with the replacement, then the original again. Keep the camera, lamps, gaze, cosmetics and head pose fixed. `portrait_temple_review.assess` measures inner, middle, outer and width separately against the part of the photo matte visible outside the bare head. An isolated flyaway cannot establish an edge. Use `correction` once for a bounded adjustment and repeat the exposures. If the photo has the hair pulled back, inspect the hidden pair too. Use `unreal_portrait_appearance.bind_lock` to show one accessory or hide the supplemental lock on that camera.
3. For brows use `portrait_tail` on each side independently. Test first-hit contact at roots and visibility along every knot when the outer surface is oblique. Check the original inner brow, other side, both pupils and lid margins. A visual decision can retain specific warnings alongside a separate verified patch test. Inspect `evidence/tail` for the raw measurement.
4. Before rebuilding the face or eye maps, request temporary texture residency with `portrait_sampler`. Read the native sources twice and compare each channel with a GPU copy. An export that has 1024 rows can still be an interpolation from a 64-pixel mip. Record the lattice test, release residency, and check the return exposure. Test bent normal, sclera, vessel and iris inputs separately.
5. Check each eye against its own photo samples. Compare iris brightness, saturation, iris-to-sclera ratio, glints and clipping. `portrait_corner` splits the inner eye into independently observed windows. `portrait_iris_capture` counts unique sensor pixels and compares physical projection to a scale derived from the donor alone. A pupil with no supporting rays remains unresolved.
6. Review the exact trial signatures before calling `portrait_queue.appearance_choices`. On the registered pose, apply the reviewed brow, lock and colour. After the primary pose has been verified, its appearance can accompany the standing capture. `portrait_pipeline.verify_capture` checks the original shared saturation, each approved eye override and all sibling controls. Restore the original maps, scalar values and groom visibility on camera change.

7. Capture two independent frames of the full stack on each registered camera. `portrait_queue.check_appearance_pairs` compares the signed appearance to the actual strands, optical parameters, motion, cosmetics, camera and pose in each pair. The host checks both frame IDs and file hashes. Identical pixel values are possible. Separate native exposures are required. Inspect `evidence/appearance_checks` in the fit report after rendering.

For a second profile correction, use `portrait_jaw_depth` on alternating contour stations and test the others separately. `portrait_contact` can redirect the existing displacement along the measured contact normal. Compare both the ordinary edge and the last connected skin pixel. The review requires stable native geometry, the original lip seal and neck joins, paired controls and a successful release.

Measure the oblique fold in the native render and at the calibrated photo resolution. `portrait_fold_aperture` keeps raw colour failures, including failed controls, separate from the two area footprints. Record the protocol before collecting a new series and retain rejected trials. A noisy control cannot authorize a shape change.

`portrait_surface_probes` separates bent direction, visibility and the combined signal from a matched source. Use isolated direct and indirect passes and the same controls on return to neutral. Read wet and dry lip zones separately.

`portrait_anatomy_muscles` checks the muscle registration without replacing the atlas. Check both ends of a muscle, the neighbouring muscles, the bone and the skin for every arm pose. Preserve the original atlas when those tests disagree.

For the coarsest body mesh, `portrait_anatomy_lods` transfers skin weights only around measured contacts. Preserve existing folds and check every intermediate interval against the native weight set. A clear contact sweep can still have a visible transition, so check the displacement at each handoff separately before exporting any weights.

## Calling the fitted stage

Pass zero-argument functions for your own data sources. The host owns the editor transaction. The workers read geometry in centimetres and report import error in millimetres. Portrait image residuals use the camera's pixel grid.

```python
from create_metahuman import portrait_pipeline, portrait_queue

fit = portrait_pipeline.prepare(
    plan, native_readback, maps=bake_materials,
    correctives=project_controls, runtime=check_rig,
)
fit = portrait_queue.attach(fit, verified_reports, unavailable=missing_reports)
capture = render_verified_preview(fit)
fit["render"] = portrait_pipeline.verify_capture(fit, capture)
fit["queue"] = portrait_queue.evaluate(fit)
```

- `plan` names the parent and candidate DNA by SHA-256. `native_readback` ties the native mesh, source, LOD count and layout digest to that plan. The stage rejects an unchanged head, a different mesh or a moved collar.
- `maps` returns the field directory, version, manifest digest, DNA and field records. `portrait_fields.bake` and `portrait_optics.bake` produce the atlas data. Hash each export and keep its UV layout with the receipt. The host must check the layout against both DNA files before rebinding.
- `correctives` returns separate camera observations and the result of `portrait_fit.refine` on this native mesh. Candidate controls require a new capture before selection. `portrait_fit_surface.check_views` keeps repeated captures, individual stations, sides, exposures and hidden regions distinct.
- `runtime` returns the results of `portrait_runtime.evaluate` and `portrait_anatomy.evaluate` for the unchanged body rig. Each method expects only the sections the project can substantiate. See the [runtime fixtures](../tests/portrait_runtime.py) and [anatomy fixtures](../tests/portrait_anatomy.py) for complete input examples.
- Use `unreal_portrait.mount_fields` on the preview's material stack, `portrait_makeup.install` for region masks and `unreal_portrait.bind_groom` for rest-mesh transfer. Read back the live materials, frame hash and binding targets after drawing. Restore the original maps and components before unloading the preview. [Integration tests](../tests/portrait.py) cover mismatched fields, changed meshes and dropped eye maps.

## What runs for each queue item

| Items | Implementation | Evidence to inspect |
| --- | --- | --- |
| L01–L03 | `portrait_fit` and `portrait_fit_surface.profile_offsets` solve bounded facial controls and test mesh strain, protected stations and neck registration. | Separate projection residuals, support limits, collar movement and held brow controls |
| L04–L07 | `portrait_fields` builds an occlusion horizon, bent normals, curvature, shell thickness, directional roughness and separate areas for lip creases and moisture. | Surface coverage, shell validity, wet line and scattering calibration |
| L08 | `portrait_runtime` pairs resident and virtual texture traces at the same camera settings. | Mip transitions, page misses, seam and interior errors, GPU time and memory |
| L09–L12 | `portrait_iris_relief` computes residual displacement and self-shadow. `portrait_iris_sensor` measures the two surfaces. `portrait_optics` prepares iris relief, independent cornea and iris normals, wet surfaces, vessels and inner corners. `portrait_optics_nodes` previews supported layers. | Donor coverage per eye and exposed shader inputs |
| L13–L15 | `portrait_fields_strain` compares directional detail with measured changes. `portrait_runtime_surfaces` tests a decoder on held-out clips. `portrait_optics` corrects refraction and reprojects real samples. | Region errors, held-out timings, arc, pupil, gaze and catchlight residuals |
| L16–L17 | `portrait_fit_surface` proposes guide, iris, light and pigment changes while `portrait_fit` checks the other views. | Per-view evidence, repeat noise, pose restrictions and protected regions |
| L18–L21 | `portrait_anatomy` evaluates motion. `portrait_runtime` checks clean transfer, independent body camera fits, scale and clothing evidence. | Motion contacts, hardware measurements and reconstruction history |
| L22–L25 | `portrait_fit_surface` tests alar illumination, paired lip contact, strand colour falloff and pitch and bridge controls. | Independent shoulder view, seal, root and tip controls, repeated window tests |
| L26–L28 | `portrait_anatomy_ue` stages Chaos Flesh in a commandlet. `portrait_anatomy` checks continuous contacts, cage histories and paired deformation training data. | Named colliding regions, inversion and overlap checks, timing and eligibility by clip |
| L29–L30 | `portrait_runtime_surfaces` extends vellus coverage and subdivides geometry with skin weights. `unreal_portrait` transfers native groom roots. | Counts, binding target, silhouette errors, continuity and LOD evidence |

## Profile registration and stage measurements

A profile-only adjustment can be reviewed independently of a rest-shape change. Use `portrait_queue.profile_choice` with the signed jaw comparison, its matching assembly, review record and protected poses. Apply absolute offsets only after the baseline profile has settled. Release the offsets before switching views.

For a separate geometry test, `portrait_profile_shape` constrains the three other contours, the neck welds, lip seal and landmark vertices. Import the candidate in isolation. Use `unreal_profile_shape.validate` and `bind_trial` to keep its native face and assembly identities separate from the control. Use `export_face` to check the actual LOD0 actor against the import before comparing two controls, two candidates and a restored frame. Unreal may regenerate lower detail geometry even if the corresponding input DNA meshes are unchanged.

Run `portrait_profile.register` on the unmirrored head crop, with a known mirror flag if the source was flipped. It uses surface points on the same anatomical side as the detected turn. Ear, eye, nose and lip anchors drive the camera. The lower ear, pupil and lip seam are independent checks. Keep the annotated and fitted rows separate. Unsupported sides, inconsistent landmarks and bound hits hold the trial.

If the jaw improves while neck registration slips, `portrait_pipeline.neck_registration` can refine the camera about the projected nose tip. Use only two measured neck stations and reserve at least three others for confirmation. Capture the old camera twice and the new one twice with the same pose, lighting and materials. Keep the original camera until the withheld measurements and images pass. Geometry trials need another set of captures with the camera fixed.

Use `portrait_measurements.visibility_regions` on two original and two fitted frames at each key position. Restore the same key between trials with `unreal_portrait_render`. Read the rendered texture back as linear RGBA and compare it to the baked data before judging the lit effect. A change below the repeated-frame noise cannot demonstrate stronger creases.

`portrait_streaming` projects the actual UVs for a controlled camera path. Page demand, mip selection and cache misses in this replay are estimates. Pair native timings with the same cameras before selecting virtual textures. On Windows, `portrait_measurements.time_editor` accepts a caller-provided PresentMon executable and the editor PID. It uses the process filter, keeps each swap chain separate and flags missing GPU timing. This measures the editor's frame cost. A shader comparison requires matched on and off captures.

## Measure surface layers in Unreal

For a project with an editable head, make a private child of the character's own skin parent. Use `portrait_surface_scatter` to copy the live parameters and check the subsurface profile and the active static permutations. Keep independent control, changed and restored frames with the same pose, filter and key. For each pose, compare the light on and off at the same angles. Discard frames captured with a fallback shader. `CreateMHTextureProbe.PortraitMaterialReady` checks the material resource on the render thread. Confirm the pipeline state and buffers as well.

Use `portrait_surface_signal` to distinguish pigment, indirect shading and changes in the normal buffer. `portrait_surface_response` checks each lip zone against a shifted control. It propagates the precision loss from all four inputs to the differential test. Check reflection travel and intensity separately. Directional slopes in a normal map do not establish tangent anisotropy in the shader. A diagnostic path length may exceed the active profile's mean free path. Store both values and retain the original scattering when the fitted change is indistinguishable from repeat noise.

Use `portrait_vellus.series` and `portrait_vellus.silhouette` to place cameras in the driven head frame and locate visible groom tips. At each position, test the stock and added strands separately and together. Include repeated frames with both hidden and a final release. `portrait_vellus_review.coverage` compares the predicted edge against its immediate neighbours. Distance alone cannot show a groom LOD change. Query `CreateMHGroomLibrary.CaptureGroomRepresentationState` after rendering. For forced transitions, save each original request, call `RequestPortraitGroomLOD` on the component only and restore the request even if capture fails.

For profile-depth tests, `portrait_surface_limits` measures what a primary-ray constraint can reach before native rendering. Keep these bounds separate from the signed four-view result. Repeat the matched original after the alternate is removed and check the rig, camera, makeup, optical controls and section bindings. Requeue a transient eye socket mismatch only while the original host and view are still mounted. Never use a relaxed matching tolerance to pass the final check.

## Checking the complete character

**Render Fitted Person** schedules one exposure after two matching shader checks on separate editor ticks. The current review actor, clothing and preview are checked again before the camera draws. The host restores quality and ray tracing settings when the request ends. Use a bridge with `ReadPortraitMaterial` and `ReadPortraitTexture` to certify the nine standard LOD0 material slots and both iris mip chains. The receipt reports actual face LOD, the active material and whether iris residency was verified. Older installations without the probe can render with an explicit unverified result. A baked eye that lacks a separate iris texture cannot provide a full-chain measurement.

For standing light calibration, `portrait_body_light` computes a temporary panel from the grounded skeleton and projects independent sampling points. `portrait_body_response` rejects missing or occluded skin, gains inside repeat noise, clipped hands and shifts in the original head light. Compare each limb with the neck in the same source photo. Keep source exposures, repeated frames and the return to baseline. Have the operator review the proposal. `portrait_queue.panel_choice` checks the current DNA, materials, projected geometry, camera, tracking, pose, original lights and exposure. The reviewed panel runs for that shot only. Its receipt includes the actual intensity and attenuation shape. The same light cannot quietly follow a new camera or pose.

For an appearance check, `portrait_registration` tracks patches in a fixed camera gate and separates detector motion, optical movement, edge coverage and iris evidence. `portrait_nose_optics` checks distinct nose apertures, grooves and rigid bridge windows. `portrait_lock_route` and `portrait_strand_material` can isolate a strand channel in a transient copy of the active hair graph. Run the new asset at zero gain first. A visible change there means the graph is already consuming the payload or the groom changed. Retain the source and reject the colour trial until the neutral comparison passes. The original character's material and shape remain separate regression fixtures.

For live detail transitions, `portrait_groom_lod` records every strand group's requested and selected level, visibility, geometry, continuous curve and point counts and screen coverage. Restore every component request. The distance test must use the level actually rendered. An automatic strand representation can vary its draw count at one level and a hidden stock groom can still report a previous count. Check silhouette movement independently against the no-groom frames.

`portrait_virtual` freezes registered base colour, normal, roughness, cavity and wet masks into matched resident and virtual samplers. `unreal_portrait_virtual` runs a persistent view through a cut, an orbit and a dolly. Associate every engine sample with its marker. Keep editor-wide timing, memory and page statistics separate from data for the face. The linear mip chart requires its own white and black endpoint controls. Do not include file export or diagnostic GPU readback in the timed path.

For the calibrated skeleton, `portrait_anatomy_shoulder` checks blade surfaces against bones, muscles, skin and deformation limits. `portrait_anatomy_folds` checks whether tissue motion creates new intersections beyond those already present in the joint animation. Retain all original contacts separately. A motion with a pre-existing collision still requires correction before it can enter training.

## Interpreting the report

A prepared field may be absent from an Unreal material. The capture records `mounted` and `prepared_only` separately. Scattering controls require a supported material, and an open surface cannot provide calibrated tissue thickness. An offline decoder, simulated test cage or training experiment cannot establish the cost or stability of a live rig. The production deformation path stays unchanged until validated with paired native captures.

Run `python tests/portrait.py` and the other `tests/portrait_*.py` files in a Python environment with NumPy, SciPy and Pillow. Mesh proximity and continuous collision tests use optional libigl and ipctk. Run `tests/blender_portrait.py` inside Blender for the live node and mesh checks. Run `tests/blender_portrait_transport.py` with Cycles to check an orthogonal light sweep, a thickness-controlled slab and the return to baseline. Follow the [queue](likeness-queue.md) and [review guide](portrait-review.md) before calling a likeness change complete.
