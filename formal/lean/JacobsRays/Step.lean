/-!
Copyright (c) 2026 jacobsrays contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import JacobsRays.Coordinate

/-!
# One simultaneous traversal step

This exact-real model combines the one-coordinate crossing results. A common
parameter increment no greater than any active axis's next crossing keeps the
ray in each current voxel's closed coordinate interval. If the increment
equals an axis crossing, that coordinate is exactly on the corresponding
voxel face. Thus all axes tied at the minimum can be advanced together.

This is a local step lemma: clipping, iteration, termination, and floating
point execution are handled separately.
-/

namespace JacobsRays

/-- One coordinate remains in its current voxel up to and including its next
crossing. At equality it is on the face, not in the open interior. -/
theorem coordinate_step
    {n : ℤ} {x v u : ℝ}
    (hdomain : (if v < 0 then 0 < x ∧ x ≤ (n : ℝ)
                else 0 ≤ x ∧ x < (n : ℝ)))
    (hu : 0 < u)
    (hnext_pos : 0 < v → u ≤ forwardStep x v)
    (hnext_neg : v < 0 → u ≤ reverseStep x v) :
    (if v < 0 then (reverseCell x : ℝ) else (forwardCell x : ℝ))
        ≤ x + u * v ∧
      x + u * v ≤
        (if v < 0 then (reverseCell x : ℝ) + 1
                   else (forwardCell x : ℝ) + 1) := by
  by_cases hneg : v < 0
  · have hdom : 0 < x ∧ x ≤ (n : ℝ) := by
      simpa [hneg] using hdomain
    by_cases hbefore : u < reverseStep x v
    · have hinside := reverse_inside hneg hu hbefore
      have hupper : x + u * v < (reverseCell x : ℝ) + 1 := hinside.2
      simpa [hneg] using And.intro hinside.1 (le_of_lt hupper)
    · have heq : u = reverseStep x v :=
        le_antisymm (le_of_not_gt hbefore) (hnext_neg hneg)
      rw [heq]
      have hface := reverse_at_face hneg
      constructor <;> simp [hneg, hface]
  · have hnotneg : ¬ v < 0 := hneg
    by_cases hpos : 0 < v
    · have hdom : 0 ≤ x ∧ x < (n : ℝ) := by
        simpa [hnotneg] using hdomain
      by_cases hbefore : u < forwardStep x v
      · have hinside := forward_inside hpos hu hbefore
        have hupper : x + u * v < (forwardCell x : ℝ) + 1 := hinside.2
        simpa [hnotneg] using And.intro hinside.1 (le_of_lt hupper)
      · have heq : u = forwardStep x v :=
          le_antisymm (le_of_not_gt hbefore) (hnext_pos hpos)
        rw [heq]
        have hface := forward_at_face hpos
        constructor <;> simp [hnotneg, hface]
    · have hle0 : v ≤ 0 := le_of_not_gt hpos
      have hge0 : 0 ≤ v := le_of_not_gt hneg
      have hvzero : v = 0 := le_antisymm hle0 hge0
      have hdom : 0 ≤ x ∧ x < (n : ℝ) := by
        simpa [hnotneg] using hdomain
      have hinside := stationary_inside x u
      simpa [hnotneg, hvzero] using hinside

/-- For any family of coordinate rays, a shared step that does not pass any
coordinate's next crossing stays in every current voxel. Equality in a
coordinate's bound is precisely the simultaneous-crossing case, handled by
coordinate_step at the corresponding face. -/
theorem simultaneous_step
    {ι : Type} {n : ι → ℤ} {x v : ι → ℝ} {u : ℝ}
    (hdomain : ∀ i, (if v i < 0 then 0 < x i ∧ x i ≤ (n i : ℝ)
                     else 0 ≤ x i ∧ x i < (n i : ℝ)))
    (hu : 0 < u)
    (hnext_pos : ∀ i, 0 < v i → u ≤ forwardStep (x i) (v i))
    (hnext_neg : ∀ i, v i < 0 → u ≤ reverseStep (x i) (v i)) :
    ∀ i,
      (if v i < 0 then (reverseCell (x i) : ℝ)
                   else (forwardCell (x i) : ℝ))
          ≤ x i + u * v i ∧
        x i + u * v i ≤
          (if v i < 0 then (reverseCell (x i) : ℝ) + 1
                       else (forwardCell (x i) : ℝ) + 1) := by
  intro i
  exact coordinate_step (hdomain i) hu (hnext_pos i) (hnext_neg i)

end JacobsRays
