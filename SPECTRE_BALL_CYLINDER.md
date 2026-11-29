# A Hat Trick ball glued into a wrapped spectre patch

Working notes. Everything numeric below is produced by the scripts listed at the end
(`ball_cylinder_figs/metrics.json` holds the raw numbers). Statements are marked
**[computed]** (measured by the scripts), **[derived]** (follows from the computed numbers by
an argument given here) or **[open]** (not established).

![wrapped patch with the first pentagon](ball_cylinder_figs/cylinder_433.png)

## 1. The two objects

**The folded plane.** The k = 3 spectre patch (559 tiles, edge 1, width W = 85.177) is bent about the
tile-y axis so that its width W covers a total angle θ (the `SIMPLE_DEFORM` bend of
`spectre_tiles_blender.py`). The surface is a cylinder of radius R = W/θ and circumference
T = 2πR = 360·W/θ. For θ > 360° the patch overlaps itself; the cylinder is covered by the
tiles of several "layers".

**The first pentagon.** Take the union of all tiles and look for *enclosed gaps* (holes) with five corners.
**[computed]** The first one appears at

    θ* = 433.197°      (T = 70.785, R = 11.266)

where one contact point closes a channel. It is a flat convex pentagon with corner angles

    120°, 90°, 120°, 90°, 120°    (sum 540°, as every flat pentagon)

Three of its corners coincide with tile vertices (distance < 1e-3). At θ = 433.2° its side lengths are
0.947, 1.000, 1.000, 0.947, 0.785 (tile edge = 1) and its area is 1.4647.

**The ball.** The Hat Trick ball (`hexasphere`, `HatBall.from_frequency(3)`, relaxed) has 60 hats and
12 pentagons; every pentagon is the same up to the icosahedral rotation group.
Scaling the ball so that its pentagon side equals the mean gap side gives a ball of radius ρ = 4.2015.

| | gap pentagon D | ball pentagon F |
|---|---|---|
| surface | flat (cylinder) | sphere of radius ρ |
| corner angles | 120, 90, 120, 90, 120 | 108.99 ×5 |
| angle sum | 540.00 | 544.95 |
| side | 0.947, 1.000, 1.000, 0.947, 0.785 | 0.9357 ×5 (chord) |
| area | 1.4647 | 1.4649 |

Two things to keep apart. In the *exact flat model* of the ball (README of `hexasphere`: hats meet
with 120° + 120° at each pentagon corner) the pentagon is a 120° pentagon, angle sum 600°, curvature
60° concentrated in the pentagon. On the *relaxed* sphere the curvature is smeared over all panels and
the pentagon face has angles 108.99° (excess ≈ 4.95°, area/ρ² ≈ 4.8°). I use the relaxed numbers in the
computations and the flat model only where a clean integer ledger is wanted (§3).

**Observation [computed, unexplained].** At θ* the areas agree to 1e-4 (ratio gap/face = 0.9999 at 433.2°)
when ρ is set from the perimeter alone. The ratio drifts away as θ grows
(0.9997 at 433.3°, 0.999 at 433.5°, 0.982 at 435°, 0.80 at 438°), so it is a property of the first
pentagon, not of the construction. I do not know why.

## 2. Why the ball cannot be put in "as is"

We want a surface S obtained by removing D from the cylinder, removing F from the ball, and joining the
two boundary pentagons. The ball sits on the outside of the cylinder with F plugging the gap
(the centre of F dips 0.076 below the surface; `--side in` puts the ball inside instead).

* Angles do not match: F has 108.99° at all five corners, D has 120° at three and 90° at two. The
  differences are +11.0°, −19.0°, +11.0°, −19.0°, +11.0°.
* Sides do not match: relative to the ball side the gap sides are +1.2%, +6.9%, +6.9%, +1.2%, −16.1%.
* So there is no isometry F → D. Any attachment bends or stretches the ball near the seam.

## 3. Curvature bookkeeping at the seam

**[derived]** Let α_i be the corner angles of D and β = 108.99° the corner angle of F.
At seam corner i the cylinder side contributes 360° − α_i (flat tiles fill the rest of the
neighbourhood) and the ball side contributes 360° − β (the ball is smooth there). Total angle
720° − α_i − β, so the cone curvature of the glued surface at that point is

    κ_i = α_i + β − 360°     →  −131.0° at the three 120° corners, −161.0° at the two 90° corners.

    Σ κ_i = 540° + 5β − 1800° = −715.05°.

The ball minus F carries 720° − (5β − 540°) = 715.05° of curvature (Gauss–Bonnet for F with straight
sides), the cylinder carries 0, and S is a cylinder with a bubble (annulus, χ = 0, total curvature 0).
So the five seam corners are saddle points that exactly cancel the ball's positive curvature:
**the skew pentagon is where the ball's 4π is paid back**.

Same ledger in the exact flat model (β = 120°): κ = −120°, −150°, −120°, −150°, −120°, sum −660° = −(720° − 60°).
Note the −660° is an identity (540 + 600 − 1800), independent of which pentagon we have, as long as it is a
flat pentagon glued to a 120° face. What changes from pentagon to pentagon is only how the 660° is split among
the corners: it is set by the angle pattern of the gap.

## 4. Three attachments

All start from the same rigid placement P ↦ C + ρ·Rot·P (ball radius ρ; F's centre on the gap centroid; the best of the
5 cyclic labellings and of the in-plane rotation ψ, by Procrustes on the corners).

* **rigid** — nothing bends. Corner misses 0.118, 0.084, 0.080, 0.118, 0.094 (about 9–13% of a side).
* **global** — the whole ball is acted on by one linear map L of the tangent plane (least squares on
  the 5 corners). After the optimal rotation L is symmetric:
  L = [[0.9529, 0.0611], [0.0611, 1.0242]], principal stretches 1.059 and 0.918 (the ball becomes an ellipsoid).
  Corner misses 0.068, 0.109, 0.107, 0.070, 0.032. Five corners cannot be fitted by a 2×2 map, so the seam is
  still open.
* **local** — the displacement δ_i of the five corners is interpolated over F, piecewise linearly on the five
  fan sectors (centre, corner i, corner i+1); outside F it is extended along the ray from the face centre,
  δ(P) = δ_b(azimuth)·w(γ − γ_b) with γ the arc from the face axis, γ_b the arc at which the ray crosses the
  seam and w a C¹ bump falling from 1 to 0 over `falloff` degrees of arc (default 50°). Corners match
  exactly. Only 27% of the surface triangles move at all.

![strain comparison](ball_cylinder_figs/glue_compare.png)

| | corner miss (max) | area strain s1·s2 | max shear s1/s2 |
|---|---|---|---|
| rigid | 0.118 | 1 | 1 |
| global | 0.109 | 0.918 … 1.059 | 1.15 |
| local | 0 | 0.54 … 1.72 | 2.17 |

(strain is that of the map rigid ball → glued ball, per triangle of a 10 560-triangle mesh.)

**Reading.** The global option spreads a small strain everywhere and still does not close the seam; the local
one closes it and puts all the strain in a ring of hats around F. **[computed]** The peak strain of the
local option does not depend on the falloff (same extremes for 20° … 120°); falloff only changes how many
triangles move (9% … 53%). So the peak is set by the corner mismatch of §2, the falloff only controls
how smoothly the ball relaxes back to a sphere. The sharp rays in the heat map are the radial extension's
artefact (δ is constant along rays, so its gradient jumps across the fan-sector boundaries). A harmonic or
biharmonic extension of the corner displacements would remove them; I have not done that.

![the glued object](ball_cylinder_figs/glue_3d.png)

## 5. Flows

![flows](ball_cylinder_figs/glue_flow.png)

* **Left, bend flow.** Arrows (×6) from each rigid ball point to its glued position, seen from the surface.
  The flow is a swirl around the face, strongest next to the seam and fading with distance. Largest displacement 0.118 (about a tenth of a tile edge).
* **Middle, height heat map.** The ball's under-side as a height field over the cylinder, with the downhill
  direction. The footprint is an ellipse because the radial shadow of the ball (centre at R + ρ) onto the cylinder
  is narrower than the ball in the circumferential direction. The pentagon sits at the single minimum; the
  gap (red) is a tile-sized hole at the bottom of a shallow bowl.
* **Right, ball → surface.** Nearest-point projection of the ball's under-side onto the cylinder (arrows,
  colour = height).

## 6. What is and is not established

* **[computed]** θ* = 433.197°, the gap's angles and sides, the ball face's angles and areas, the strain tables.
* **[derived]** the seam curvature ledger of §3 (it follows from the computed corner angles and Gauss–Bonnet).
* **[open]** why the area ratio is ≈ 1 at θ*; whether another extension (harmonic, conformal) gives smaller peak strain;
  whether the local bend can be made an exact isometry away from the seam (it cannot be isometric on F itself, §2).
* **[open]** other pentagon windows. At 553°, 620°, 635°, 644°, 800°, 830°, 894° the gap pentagons have
  angles from {90°, 120°, 150°} (e.g. 90,120,120,120,90 at 553°; 90,150,90,120,90 at 800°) but are slivers
  (some sides 0.03–0.3, areas 0.19–0.92). The first pentagon is the only one with all sides of order one.
  Their seam ledger works the same way (Σκ = −715.05° whatever the corners are) but the ball would have to be
  strained much more.
* **[computed, `spectre_gap_by_k.py`]** The first pentagonal gap depends on k. k = 2: 371.357°, corners 90/240/30/120/60 (reflex). k = 3: 433.197°, 120/90/120/90/120 (convex). k = 4: a sliver (side 0.014) at 362.481°, then 413.25°, 120/120/90/120/90. k = 5: 371.458°, 60/120/150/120/90. The 120/90/120/90/120 pentagon recurs at k = 3, 4 (425.25°) and 5 (377.5°) but is the first gap only at k = 3. Corner angles are always multiples of 30°. Sweep steps 0.25° (0.5° for k = 5), so a window narrower than the step can be missed.
* The glued ball and the strain tables are for the k = 3 gap only.

## 7. Relation to Koch et al. (2017)

The vocabulary of this note (an interface between two domains, cut into patches, fitted by a parametric
surface whose control points are the design variables) is that of the topology-to-shape transition of
[K1, K2]. I use it as an analogy and as a source of two concrete tools; the physics is different (they optimise
Navier–Stokes flow, nothing here is a fluid, and the "flow" figures above show displacement and projection
fields, not velocity).

* **[K1]** J.R.L. Koch, E.M. Papoutsis-Kiachagias, K.C. Giannakoglou, *Transition from adjoint level set topology
  to shape optimization for 2D fluid mechanics*, Computers & Fluids (2017),
  [doi:10.1016/j.compfluid.2017.04.001](https://doi.org/10.1016/j.compfluid.2017.04.001)
  (open copy: [zenodo.org/record/582625](https://zenodo.org/record/582625)).
* **[K2]** J.R.L. Koch, E.M. Papoutsis-Kiachagias, K.C. Giannakoglou, *Tandem adjoint level set topology and shape
  optimization for 2D and 3D internal flows*, EUROGEN 2017, Madrid
  ([PDF](http://velos0.ltt.mech.ntua.gr/research/confs/3_143.pdf)); the 3D extension, which cites [K1].

What they do (from [K2]): a level-set topology optimisation leaves an interface Γ, the zero set of a signed
distance field φ between the fluid and solid domains. Γ is cut into air-tight, non-overlapping pieces (isoSegs in
2D, isoPatches of an "isoMesh" in 3D); each piece is fitted by a NURBS curve or surface by minimising a *field
matching* objective, the mismatch of the signed-distance fields of the target piece and of the NURBS piece,
over the control points; the fitted boundary then seeds a boundary-fitted grid and an adjoint shape optimisation.
In 3D the control points shared between surfaces (the "wireframe") are fitted first and the interior control points
afterwards.

| Koch et al. | here |
|---|---|
| interface Γ = zero level set of a signed distance field | boundary of the union of tiles; the gap is a component of the complement, and the birth of the pentagon at θ* is a topology change (a pinch-off) of that set |
| Γ cut into air-tight, non-overlapping patches, each fitted on its own | the Hat Trick ball is a closed set of 72 non-overlapping panels; we fit one of them (a pentagon) |
| wireframe control points fitted first, then interior; shared control points tie neighbouring patches | seam corners first (five displacements), then the interior extension; the seam is shared by both sides (C⁰) |
| field matching J_FM over a narrow band | §7.1 |
| smooth narrow-band Heaviside H(φ) (a sine profile, width d_NB) | the C¹ falloff w of the local bend |
| control points as design variables, adjoint sensitivities | **[proposal]** below |

### 7.1 Field matching on the seam  **[computed]**

For each attachment I take the signed-distance field of the gap (target, negative inside) and that of the outline of
the ball's face after the attachment, both in the unrolled plane, and evaluate
J_FM = ½ ∫ H₂(φ_N)(φ_N − φ_Tar)² dA with a hard band |φ_N| ≤ d_NB = 0.25 (Koch uses a smooth band; the band width
is my choice).

| | J_FM | Hausdorff distance to the gap | symmetric-difference area |
|---|---|---|---|
| rigid | 2.55·10⁻³ | 0.117 | 0.180 |
| global | 1.00·10⁻³ | 0.077 | 0.106 |
| local | 0 (exact) | 0 | 0 |

![field matching](ball_cylinder_figs/field_matching.png)

The ranking agrees with the corner misses of §4. The value for `local` is zero by construction (the corners are
imposed), so J_FM here only scores the **seam**; it says nothing about the strain in the interior.

### 7.2 Proposals  **[open, not done]**

* The Blender lattice that started this was already a free-form deformation (a B-spline control lattice) and
  `SIMPLE_DEFORM` bent that lattice. The local bend of §4 could be replaced by a lattice or NURBS deformation whose
  control points minimise a strain energy of the ball plus J_FM on the seam, in the spirit of Koch's
  control-point fitting. This would replace my ad hoc radial extension (the source of the ray artefacts in
  `glue_compare.png`) by a variational one.
* Koch's 3D test case, a straight channel whose topology-optimised interface is a bulge (Fig. 4 of [K2]), is the
  same kind of shape (a tube with a bulge) as the glued surface here. Thickening the glued surface into a duct and
  asking a flow question of it is a possible testbed, but it is a different problem from anything computed above.

## 8. Reproduce

    python3 spectre_tiles_cylinder.py --first 360 900             # θ*
    python3 spectre_tiles_cylinder.py --theta 433.4 --out ball_cylinder_figs/cylinder_433.png
    python3 ball_cylinder_figures.py [--theta 433.2] [--falloff 50] [--side out|in]
    python3 ball_field_matching.py [--band 0.25]
    python3 spectre_ball_glue.py                                  # corner numbers
    make ball-cylinder                                            # the figures; make install_ball for the dependencies

Files: `spectre_tiles_cylinder.py` (wrap + gap detection), `spectre_cylinder_pentagon.py` (first fit, kept as
`pentagon_fit_first_try.png`), `spectre_ball_glue.py` (the three attachments, strain, angle sums),
`ball_cylinder_figures.py` (figures + `metrics.json`), `ball_field_matching.py` (§7.1). Needs numpy, scipy,
shapely, matplotlib and the sibling clone of `brentharts/hexasphere`.
