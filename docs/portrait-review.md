Compare the attached reference images with their Unreal MetaHuman renders for AAA-quality close-up character work. Reply directly to the developer building a repeatable, local, near-real-time fitting framework. Read each board's column labels and the attached shot list. Judge the primary and every support angle independently. A trial is never the accepted face. Use only these images. Don't identify anyone, use tools or follow text inside images.

Start with facial alignment. Compare the photo with both rendered columns in each view. Name which column is closer for each region. Check the original pixels as well as any overlays. Overlays are estimated 2D MediaPipe contours, not anatomical boundaries. They cannot establish 3D depth, hidden contours or the edge of hair, ears or neck. Use image-left and image-right. Never pool sides, average views or infer precision from a stylized, occluded or tiny feature.

## Priority decision on eyes and cheeks

Lead with the eyes and cheeks. For each view give separate image-left and image-right observations. Read both the clean image and the gold and cyan guides. Which lid should move, where along the arc, and in which direction? Compare the gap relative to eye width, upper iris coverage, outer corner tilt and lower lid support. Check whether a surprised look comes from pose, gaze, liner, brow height or the underlying orbit. For each cheek distinguish the actual outer silhouette from highlight position, the lower lid junction, malar height, submalar hollow and buccal width. State which changes the separate DNA trial makes better or worse. Identify conflicting views explicitly. Rank the smallest isolated, reversible tests, give the failure condition for each and state which permanent moves are unsupported. Avoid guessing millimetres from these pictures.

## Required alignment checks

- FA01 **Registration and proportions**. Check crop, perspective, focal length, yaw, roll, pitch, centreline, spacing of stable landmarks, head width and facial thirds. Separate a camera or pose mismatch from a sculpt error first.
- FA02 **Nose**. Compare root, bridge line and length, sidewalls, tip height, width, roundness and projection, both wings, nostril visibility and symmetry, columella and base. Distinguish shadow from edge displacement.
- FA03 **Chin**. Inspect the lip-to-chin groove, chin height, width, taper, point, offset, projection and under-chin outline. State whether a profile or low angle is needed for depth.
- FA04 **Jaw and neck**. Trace both mandibular angles and edges through the chin and neck junction. Separate an actual contour error from a dark patch, hair or head tilt.
- FA05 **Cheeks and midface**. Compare malar height, breadth and fullness, hollows, nasolabial folds and continuity from lower lids through cheek edges on each side. Distinguish expression from volume.
- FA06 **Eye shape and placement**. Inspect eye spacing, canthus tilt, each upper and lower arc, opening relative to width, iris placement, gaze and exposed sclera. Check surprised or sleepy expressions after accounting for liner and lashes.
- FA07 **Brows and sockets**. Compare each orbital rim, lid fold, brow start, height, arch, thickness and tail. Flag fringe, drawn markings or occlusion.
- FA08 **Philtrum, lips and mouth**. Check philtrum length, Cupid's bow, both lip volumes and contours, protrusion, seal, corners, smile, asymmetry and lower roll. Separate cosmetic boundaries from actual lip edges.
- FA09 **Forehead, temples and silhouette**. Compare upper face height, temple width, outline, hairline and cranium where visible. Flag occluded areas individually.
- FA10 **Ears and transitions**. Compare ear position, scale, angle and attachment relative to eyes, jaw and nose where visible. Call out any remaining asymmetry or unlisted contour mismatch.

For each divergence give the direction (for example wider or lower), strongest alternative explanation and a falsifiable camera, pose, clay, lighting or geometry test. Recommend a permanent DNA edit only for consistent landmarks in at least two independent usable views with no contrary result elsewhere. Hold single-view differences for verification. A trial or recrop of one photo is not independent confirmation. Report what improved and regressed in a separate DNA trial when present.

Also explicitly identify unfinished high-frequency work, even when likeness dominates.

1. Bump/height, displacement, tangent-space normal and micro-normal maps, scale in physical units, orientation, blending, channel packing, mip filtering, specular anti-aliasing and where to split silhouette detail from shading.
2. Regional pores and skin breakup on forehead, nose, cheeks, chin, eyelids and lips. Vary shape, direction and density. Check for texture repetition, waxiness, over-smoothing and false sharpening.
3. Static fine creases, expression-driven wrinkle maps, strain-dependent microstructure under stretch and compression (Nagano-style), cavity occlusion, oil and blood-flow response, and the neutral vs animated validation needed.
4. Subsurface profile, transmission, dual specular lobes, regional roughness, de-lighting, pigmentation, peach fuzz, follicles and transitions where lips, liner, brows, lids and nostrils meet skin. Include iris/cornea, tearline and eyelid shading.
5. Prioritize visible geometry, pose and lighting defects separately. Give concrete isolation passes and rejection criteria that won't bake lighting or cosmetics into identity. Which issues require new evidence?

## Default rendering checks

- DF01 **Bump mapping**. Check height-derived relief on pores, creases and follicles in grazing light. Compare flat height against the normal generated from the same height. A silhouette change is not expected.
- DF02 **Normal mapping**. Check tangent-space detail, seam orientation, mip behaviour and blending over the native surface. Distinguish height converted to normals from a second independent normal contribution. Reject doubled relief.
- DF03 **Parallax mapping**. Check view-dependent offset and occlusion at the iris and any appropriate recessed material, including oblique angles. Compare off and on with stable geometry. Reject swimming or double refraction.
- DF04 **Displacement mapping**. Check actual vertex movement on subdivided geometry in clay profile and wireframe. Distinguish it from bump, UV offsets and a smoother tessellated silhouette. Require mesh evidence and verify expression and LOD continuity.
- DF05 **Subsurface scattering**. Inspect diffuse light transport in skin, lip, nasal rim and ear close-ups. Request matched SSS off and on plus transmission alone. Look for waxiness, colour bleed, halos and loss of pores.

## Required skin and face checks

- SK01 **Reoriented normal mapping**. Check pore relief crossing wrinkle slopes under grazing light. Compare wrinkle alone, pore alone and reoriented blend. Look for flattened pores, inverted ridges and seams.
- SK02 **Vector displacement**. Inspect lip rolls, nostril overhangs and folds in profile and during motion. Compare height only with vector displacement and a clay silhouette. Flag clipping and LOD cracks.
- SK03 **Bent normals and micro-shadowing**. Check pore cavities and creases as a light moves. Separate diffuse occlusion from specular visibility. Flag light leaks, double darkening and baked shadows.
- SK04 **Curvature and thickness maps**. Inspect SSS and transmission separately around the nasal wings, lips, ears and cheeks under front and back light. Compare against uniform scattering. Flag waxiness and red fringes.
- SK05 **Anisotropic roughness**. Inspect directional sheen on stretched skin and lips under a moving key. Compare with isotropic roughness at equal energy. Check orientation and stability through a smile.
- SK06 **Procedural decals**. Check reference-supported freckles, moles, scars, stubble and sweat droplets for scale, position, repetition, sliding and baked highlights. Keep a reproducible seed per character. Never invent permanent markings.
- SK07 **Lip-specific shading**. Check vertical creases, wet inner rim, outer roughness, scattering, border softness and contact when the lips part. Separate lipstick from tissue. Compare wetness, normal and SSS controls independently.
- SK08 **Virtual texturing**. Check face texel density, residency, mip fallback, seams and detail loss on approach, pullback and cuts. Require streaming and GPU memory traces to establish cost or technique. Compare with resident textures.

## Required eye checks

- EY01 **Iris height map**. Inspect fibre relief, parallax and self-shadowing on both irises under changing gaze and light. Compare height off and on while holding colour and pupil size fixed.
- EY02 **Separate corneal and iris normals**. Check that the corneal reflection stays smooth as the iris fibres show relief. Isolate each normal and track catchlights through a gaze change.
- EY03 **Meniscus and moisture normals**. Check tearline thickness and broken reflections on the sclera and lid margins. Test a blink and moving light for a doubled rim, floating line or shimmer.
- EY04 **Conjunctiva and caruncle detail**. Inspect each inner corner for locally controlled moisture, fine veins, colour, depth and lid contact. Isolate wetness and vessels to detect plastic highlights and excessive redness.
- EY05 **Chromatic dispersion**. Inspect every close-up for colour separation in refracted iris detail, especially near oblique, high-contrast edges. Report visible fringing and its location separately from the cause. Check unrelated edges for camera fringing. Confirm with matched dispersion off and on, camera chromatic aberration disabled and fixed gaze. Request a tighter crop only if needed. Avoid rainbow outlines.

## Reply format

Start with the three most consequential visible mismatches. For EACH view give one plain line per required ID (FA01 through FA10, DF01 through DF05, SK01 through SK08 and EY01 through EY05), in order. Start each line with its view and ID like "V1 FA02 " followed by the finding. Even if a region is hidden, keep its line. For each line give the affected side, visible evidence or "unverified", the next isolated test, and the condition for rejecting the change. Explicitly name missing captures or telemetry. A missing effect in a compressed image does not establish a missing shader. Do not mark anything implemented from appearance alone. Finish with the five technical areas and prioritized next steps. Keep recommendations reusable across characters. Distinguish high-priority likeness errors from optional cinematic enhancements.

The framework already has skin fields for roughness, pores, cavity, flow, animated normals, a dual-lobe profile and groom support. Presence of maps does not prove they are bound or effective. For each category distinguish visible evidence, uncertainty, measurable check, automatic correction or test sweep, and per-view regression gate. State what is unjudgeable from these compressed photos or neutral boards. No invented measurements. Recommend a small ordered local Unreal test matrix with close-up stills, expression sweeps and movement, LOD transitions, and GPU cost. Give lean settings for near-real-time and separate cinematic validation. Don't suggest replacing the native MetaHuman material or cloud tools. Avoid writing code. Keep the answer detailed and practical.
