# Likeness work queue

[Run the portrait workflow](portrait-workflow.md#what-runs-for-each-queue-item) to see the implementation and required evidence for all 30 items.

Open **Review Unreal Face → Portrait Fit Report** to see a [verified local fit](portrait-workflow.md#inspect-a-published-fit). The 30 IDs below track acceptance across characters. Every ID also has a runtime record in `portrait_queue` that identifies the underlying measurements, active layers and remaining checks. Each row keeps the original acceptance criteria. Move a row to completed only with a reproducible check. A code port, a successful import or a rejected trial alone does not establish a visual improvement.

Use the [portrait review guide](portrait-review.md) on the primary and every support view separately. Keep the camera, expression and lighting fixed for each pair. A hidden feature is unobserved. Keep the last accepted character if any protected region regresses. Keep private captures, reference files and character data in the local project.

## Camera, face and neck fit

- [ ] L01 **Profile throat and fold**. Resolve the profile throat registration and the oblique fold before retesting the under-chin surface in Unreal. Keep the primary chin projection, head angle, neck pose, cameras and lighting fixed.
- [ ] L02 **Profile and jaw**. Resolve the remaining profile deficit without reversing gains on either side of the jaw. Keep the saved DNA until an isolated change survives the photo checks. Replace assisted landmarks with reliable profile detection when available.
- [ ] L03 **Brow tails**. Resolve the high brow tails independently of the inner brow and lid gap. Verify the second view's camera and the hair crossing the cheek before changing the underlying shape. The nose remains brighter than the second reference.

## Skin

- [ ] L04 SK03 **Bent normals and micro-shadowing**. Derive and validate per-region visibility in creases and pores. Isolate indirect and direct effects under a moving key to catch leaking light or doubled AO.
- [ ] L05 SK04 **Curvature and thickness maps**. Bake fitted surface curvature and thickness separately. Calibrate scattering and transmission against uniform controls on cheeks, nose, ears and lips under front and back light.
- [ ] L06 SK05 **Anisotropic roughness**. Fit directional highlights to lip lines and stretched areas. Compare isotropic and directional highlights through a light sweep, smile and release.
- [ ] L07 SK07 **Lip-specific shading**. Separate crease normals, inner moisture, outer roughness, scattering and cosmetic colour. Check the soft border and wet line with lips closed, parted and smiling.
- [ ] L08 SK08 **Virtual texturing**. Benchmark the face against fully resident maps at matched texel density. Inspect mip changes, page misses, UV seams, memory and frame times through cuts and camera movement.

## Eyes

- [ ] L09 EY01 **Iris height map**. Separate radial fibre relief from colour. Check parallax and self-shadow with a fixed pupil during light and gaze sweeps.
- [x] L10 EY02 **Separate corneal and iris normals**. Verified on the [native dual-normal eye path](portrait-workflow.md#verify-the-iris-shader). Both eyes retained smooth moving corneal highlights over a measurable short-wavelength iris response. Repeat the check for each host. Custom iris, material quality and startup settings affect the result.
- [ ] L11 EY03 **Meniscus and moisture normals**. Fit the tear film to the lid and sclera. Check reflection breakup, blink contact, doubled edges and shimmer.
- [ ] L12 EY04 **Conjunctiva and caruncle detail**. Fit local wetness and vessels at both inner corners. Validate scale, colour, depth and lid contact through a blink.

## Experiments

- [ ] L13 **Strain-driven microgeometry**. Both combined expressions now pass the map slope checks on both heads. Both views returned to their initial normals after the smile. Compare the estimated direction with measured changes in rendered pores and follicle relief. Test return to neutral, mirrored movement, skin sliding and forearm twist.
- [ ] L14 **Neural materials**. Benchmark a small decoder against the native profile on unseen views, lights and expressions. Compare memory, GPU time and training requirements before adoption.
- [ ] L15 **Iris capture**. Invert corneal refraction per eye before projecting a layered iris. Reject glints and occluded pixels. Reproject once into each camera and compare arc, gaze, glint and pupil residuals.

## Cross-view and transfer checks

- [ ] L16 **Groom and iris**. Address the latest review in order. Fix forehead and eye coverage with the groom, lower the apparent brow arch using pose and groom trials, and restore iris depth and glints. Remove the pale outline by the cheek mark and recheck the orange edge colour. Compare a pitch sweep and clay silhouettes before any tip or chin edit.
- [ ] L17 **Cross-view face**. Resolve the nose, cheek, secondary lip and under-lid discrepancies without regressing another angle. Separate cosmetics and highlights from skin. Verify every detail field against repeat noise under motion and grazing light.
- [ ] L18 **Runtime anatomy**. Verify runtime LOD transitions, GPU cost, full contact tests, remaining atlas intersections and live tissue coupling. The simulation tests currently exercise individual cages.
- [ ] L19 **Shoulder view**. Recheck the lower nose edge in a clear additional angle and resolve the remaining iris and shoulder-camera flags before adopting a shape change.
- [ ] L20 **Clean build**. Verify a clean build using the person fitting workflow from start to finish on another workspace. Check the low-trust second view separately before accepting the nose or jaw. Refit the hair silhouette, brows, makeup and lips.
- [ ] L21 **Whole body**. Generalize full-body cameras, posture, apparel and native body proportions beyond the first person's reference assumptions. Check the new person's anatomy and tissue simulation separately.

## First character regressions

- [ ] L22 **Alar shadow**. Resolve the residual alar shadow and verify the lower nose edge in the shoulder selfie. The repeat capture flagged a shift even with matching lights. Recheck the narrow low-angle lid and darker iris separately from skin colour.
- [ ] L23 **Smile**. Resolve the remaining smile asymmetry without changing the upper lip or opening the seal. Corner-only trials show why a stronger lift was withheld.
- [ ] L24 **Lower locks**. Correct lower-lock colour without over-lightening the upper lock. Material trials showed a global pigment response and negligible response to the tip settings.
- [ ] L25 **Bridge**. Resolve the nose bridge under multiple views. Width and tip disagree, and the isolated bridge change failed the window stability test.

## Anatomy and simulation

- [ ] L26 **Internal contacts**. Check exact bone-to-organ and muscle contacts through motion. Inspect hand and foot articulation, shoulder rotation, pronation and jaw clearance. Add corrective controls where needed. A transverse rib envelope alone cannot establish contact clearance.
- [ ] L27 **Chaos Flesh**. Generate closed simulation surfaces, tetrahedral volumes, kinematic attachments and surface bindings. Require stable gravity and moving-pose tests before driving the outer character. Extend the pilot regions, couple muscle and fat, and profile deformation in real time.
- [ ] L28 **Runtime deformation**. Evaluate training a local ML Deformer on validated simulation caches. Check per-pose errors, level-of-detail transitions, memory and frame times.

## Silhouette and contact

- [ ] L29 **Strand-based vellus hair**. Validate the existing peach-fuzz groom and extend coverage where needed on both cheek, jaw and ear silhouettes. Check side and back lighting, close-ups and detail-level transitions.
- [ ] L30 **Adaptive subdivision or tessellation**. Evaluate a deformable, rig-compatible solution for polygonal nose, lip and ear outlines. Check silhouettes through expressions, shadows, performance and seams across detail levels.
