# OVERLAP.md — consecutive substitution levels drawn on top of each other

Labels as in [`CONNECTIONS.md`](CONNECTIONS.md): **Exact**, **Derived**, **Counted**, **Hypothesis**.
Script: `spectre_overlap.py` (`make overlap`, about 10 s, needs shapely). Data: `overlap_figs/overlap_by_k.json`.
Companion to [`CLOCK.md`](CLOCK.md) §2; it makes **no** claim about physical time.

## 0. Where this comes from

`make blender` (`spectre_tiles_blender.py --iterations=1,2,3`) draws the level-1, level-2 and level-3 patches
in the same frame with no offset. Where the outlines of two levels cross, new small shapes appear. Colouring
them by hand showed two groups that are mirror images of each other and a third group with no partner.
`spectre_overlap.py` is the matplotlib port: it builds the same patches from `spectre.buildSpectreTiles`,
intersects every tile of level k with every tile of level k+1, and classifies the pieces.

![Level 1 on level 2: the two levels, the paired and unpaired fragments, the achiral fragments](overlap_figs/overlap_1_2.png)

*Level 1 (black, 9 tiles) on level 2 (grey, 71 tiles). **b**: the 33 fragments; blue and orange are mirror
images of each other in the line x = 0 (the hand-coloured red and green), pink has no partner (the hand-coloured
blue). **c**: the 15 fragments that are congruent to their own mirror image.*

## 1. Why the fragments exist: the two levels have opposite handedness

`buildSupertiles` applies the mirror R: x ↦ −x at every step (the line marked `@TODO: Not trot(180)` in `spectre.py`).

* **Counted (k = 1…5):** every tile of level k is the base tile moved by an isometry of determinant (−1)^k. Level 1 is
  all left-handed, level 2 all right-handed, and so on.
* So a tile of level k can never coincide with a tile of level k+1. Every overlap is a *left-handed spectre cut by a
  right-handed one*. The isometry that takes one to the other is a reflection or a glide reflection.
* **Counted:** every corner of every fragment is a multiple of 30° (turns 30°, 60°, 90°, 120°, 150° only), as it must
  be, because all edges of both levels lie in the same 12 directions.

This corrects a first guess that both patches had the same handedness. `CLOCK.md` §2 says the mirror tile does not
occur *within* a level; that is still true. It occurs *between* levels.

## 2. Paired and unpaired: where the symmetry comes from

Write P_k for the level-k patch and O_k = P_k ∩ P_(k+1) for the overlap.

* **Derived** (from the rules in `spectre.py`) **and Counted (k = 1…4):** the first child of P_(k+1) is exactly
  R(P_k), the mirror image of P_k in the line x = 0. Reason: the first child transformation is R itself, and all
  eight non-Gamma supertiles of a level are the same arrangement of tiles (same placements; they differ in labels only).
* So O_k splits into

      S_k = P_k ∩ R(P_k)                     paired part
      U_k = P_k ∩ (P_(k+1) minus R(P_k))     unpaired part

  S_k is a patch cut by its own mirror image, so it is mirror-symmetric about x = 0. **Counted:** the fragment set of S_k
  is invariant under x ↦ −x for k = 1…4. This is the red/green symmetry. U_k is P_k cut by the other seven children,
  and it has no mirror partner inside O_k. This is the blue part.

![The overlap at steps 1 to 4](overlap_figs/overlap_levels.png)

*Step k is level k on level k+1. Blue and orange: paired part S_k, mirror images in the dashed line. Pink: unpaired part U_k.
White tiles of level k are not covered by level k+1.*

| step k | tiles k | tiles k+1 | fragments | paired | unpaired | paired area / area P_k | unpaired area / area P_k | classes | classes up to mirror | achiral fragments |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9 | 71 | 33 | 15 | 18 | 0.526 | 0.341 | 18 | 16 | 15 |
| 2 | 71 | 559 | 259 | 55 | 204 | 0.156 | 0.532 | 189 | 162 | 37 |
| 3 | 559 | 4401 | 2318 | 785 | 1533 | 0.257 | 0.479 | 1714 | 1342 | 224 |
| 4 | 4401 | 34649 | 16827 | 4056 | 12771 | 0.162 | 0.503 | 12472 | 10283 | 1301 |

All **Counted**. A *class* is a set of fragments congruent by a proper motion (rotation and translation).

* **Unpaired share.** About half of the older level is unpaired at steps 2, 3, 4 (0.53, 0.48, 0.50). Three values; no limit is claimed.
* **The shapes do not repeat.** About 74 % of the fragments at steps 2 to 4 are a class of their own (classes / fragments =
  0.73, 0.74, 0.74), and the shortest fragment edge shrinks: 0.196, 0.026, 0.014, 0.005 (tile edge = 1). The overlay shows
  no sign of finite local complexity. **Not proved.** It is what one expects if the two levels sit at a generic relative
  position inside the same ℤ[ζ₁₂] module (`lift4d.py`), but that is not checked here.

## 3. Is there an arrow of time in this?

Three separate things, in increasing strength.

**(i) The mirror alone is a clock of period 2, not an arrow.** Handedness is (−1)^k. Reading it tells you whether k is odd
or even and nothing else. This is the parity clock of `research/parity_clock.py` seen in the overlay, and it agrees with
`CLOCK.md` §2: chirality is not time order.

**(ii) The overlaps are nested with a mirror at each step. Derived, and Counted for k = 1…3:**

    R(O_k) ⊂ O_(k+1)            the next overlap contains the mirror image of this one
    O_k ∪ R(O_k) ⊂ S_(k+1)      and all of it lands in the paired part

Proof sketch: R(P_k) ⊂ P_(k+1) and R(P_(k+1)) ⊂ P_(k+2) by §2; apply R to O_k = P_k ∩ P_(k+1). It also gives
P_k ⊂ P_(k+2) (**Counted**, k = 1, 2, 3): the odd levels are nested, the even levels are nested, and the two chains are
mirror images of each other.

Consequences, all **Counted**:

* every fragment that is unpaired at step k is paired at step k+1: its mirror partner is supplied one step later
  (18 of 18, 204 of 204, 1533 of 1533);
* no fragment of O_k or R(O_k) is unpaired at step k+1 (0 at each step): once paired, always paired;
* each step adds fragments that are in neither O_k nor R(O_k): 208 of 259, 1855 of 2318, 12976 of 16827;
* every class of step k reappears, mirrored, at step k+1 (18 of 18, 189 of 189, 1714 of 1714).

![Counts, area shares, and the late arrival of the mirror partner](overlap_figs/overlap_arrow.png)

*__a__: fragment counts. __b__: share of the area of level k. __c__: the unpaired fragments of step 1 (pink) inside the paired
part of step 2 (grey), together with their mirror images (green), which did not exist at step 1.*

So the sequence O_1, O_2, O_3, … has a direction that the single patches do not show: "paired" is an absorbing state,
"unpaired" is the frontier, and the frontier is always there (about half of the older level). Running the sequence
backwards would mean removing mirror partners, and the rule that removes them is not the rule that adds them:
forwards, the partner of an unpaired fragment is *determined* (apply R); backwards, which paired fragments to un-pair
depends on knowing where the previous patch ended.

**(iii) What this does not give.**

* It is the arrow of *inclusion* that inflation already has (P_k ⊂ P_(k+2)). The overlay makes it visible locally
  as a paired/unpaired label; it does not add a new one.
* The limit has no arrow. The union of the even levels and the union of the odd levels are mirror images of each
  other, so their overlay is exactly symmetric about x = 0 and nothing is unpaired. The asymmetry lives only at
  the frontier of a finite step.
* The pairing depends on how the two levels are placed (§4): it survives a two-parameter family of placements and
  is lost on the rest. The nesting R(O_k) ⊂ O_(k+1) is only established for the placement with no offset.
* No dynamics is tested. That step k is a time is a **Hypothesis**, as in `CLOCK.md`.

## 4. Offsets: which placements keep the pairing

Script: `spectre_overlap_offset.py` (`make overlap-offset`, about 1 min). Data: `overlap_figs/overlap_offset.json`.

Move the older level by a rigid motion m (a rotation about the origin, then a shift) before laying it on the newer one.
The first child of P_(k+1) is still R(P_k), so the only isometry that exchanges m(P_k) and R(P_k) is

    g = R ∘ m⁻¹        orientation reversing: a reflection or a glide reflection

* **Derived:** the paired part m(P_k) ∩ R(P_k) is mirror-symmetric exactly when g is a pure reflection (glide length 0).
  For a shift (dx, dy): axis x = dx/2, glide |dy|. For a rotation by α about the origin: axis through the origin at
  90° − α/2, glide 0. So the pairing survives every shift *across* the axis and every rotation about the origin, and is
  lost for any shift *along* the axis: two of the three parameters of the placement keep it.
* **Counted, step 1, 61 × 61 shifts in [−3, 3]² (step 0.1):** the paired fraction of the area is 1.000 at all 61 shifts
  with dy = 0, and at most 0.0003 (median 0) at the other 3660. There is no partial pairing.
* **Counted, step 2, 121 shifts on each line:** 1.000 at every shift across the axis; 0 at every shift along it except dy = 0.
* **Counted, step 2, rotations:** paired fraction 1 at 30°, 17° and 90° about the origin (axes at 105°, 98.5°, 135°); 0 for
  a shift of 1.3 along the axis and for a combined motion with glide 0.51.
* **Fragments at every placement** (§1 does not depend on m): 24 to 61 fragments over the step-1 grid.
* **The 30° rule needs a 30° placement.** With a rotation of 17° the fragment corners are no longer multiples of 30°,
  every one of the 249 fragments is its own class, and the shortest edge drops to 0.0014.
* **No offset is the placement with the most repeated shapes.** Step 2, classes / fragments: 0.73 with no shift; 0.83 to 0.94
  (median 0.92) for the 12 shifts by one tile edge; 0.85 to 0.95 (median 0.92) for 24 random shifts of the same length. Shifts
  by a tile edge keep the fragments coarse (median shortest edge 0.023, against 0.003 for random shifts) but do not
  make them repeat. Why no shift is special here is **not explained**; the nesting of §3 (ii) is the obvious suspect.

![Offset sweep](overlap_figs/overlap_offset.png)

*__a__: paired fraction of the area of m(P_1) ∩ R(P_1) over the plane of shifts. __b__: number of fragments; the cross is the
`make blender` placement. __c__: level 1 shifted by dx = 1.6; the mirror axis moves to x = 0.8. __d__, __e__: step 2 along the
two lines dy = 0 (blue) and dx = 0 (pink). __f__: step 2, one point per placement, bar = median.*

**For the arrow of §3:** what a generic placement destroys is the *pairing*, not the fragments and not the opposite
handedness. The paired/unpaired label, and with it the order of §3 (ii), exists only on the placements with glide 0.
Whether the nesting R(O_k) ⊂ O_(k+1) has an analogue when every level is moved by its own m_k is **not computed**.

## 5. Next (not done)

* The nesting of §3 (ii) under placements with glide 0 but m ≠ identity.
* A size or entropy distribution of the fragment classes per step, to see whether it converges after rescaling.
* The same overlay for the Hat (reflected tiles occur inside one level there) and for Chair44.
* The glide length and axis of each crossing pair are already computed (`glide()` in the script; 23 distinct
  (axis, glide) values at step 1) but not analysed.
