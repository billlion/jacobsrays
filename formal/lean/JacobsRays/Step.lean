import JacobsRays.Coordinate

/-!
# One simultaneous traversal step

This exact-real model combines the one-coordinate crossing results. A common
parameter increment no greater than any moving axis's next crossing keeps the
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
    {x v u : ℝ}
    (hu : 0 < u)
    (hnext_pos : 0 < v → u ≤ forwardStep x v)
    (hnext_neg : v < 0 → u ≤ reverseStep x v) :
    (if v < 0 then (reverseCell x : ℝ) else (forwardCell x : ℝ))
        ≤ x + u * v ∧
      x + u * v ≤
        (if v < 0 then (reverseCell x : ℝ) + 1
                   else (forwardCell x : ℝ) + 1) := by
  by_cases hneg : v < 0
  · by_cases hbefore : u < reverseStep x v
    · have hinside := reverse_inside hneg hu hbefore
      have hupper : x + u * v < (reverseCell x : ℝ) + 1 := hinside.2
      simpa [hneg] using And.intro hinside.1 (le_of_lt hupper)
    · have hle : reverseStep x v ≤ u := not_lt.mp hbefore
      have heq : u = reverseStep x v := le_antisymm (hnext_neg hneg) hle
      rw [heq]
      have hface := reverse_at_face (x := x) hneg
      constructor <;> simp [hneg, hface]
  · have hnotneg : ¬ v < 0 := hneg
    by_cases hpos : 0 < v
    · by_cases hbefore : u < forwardStep x v
      · have hinside := forward_inside hpos hu hbefore
        have hupper : x + u * v < (forwardCell x : ℝ) + 1 := hinside.2
        simpa [hnotneg] using And.intro hinside.1 (le_of_lt hupper)
      · have hle : forwardStep x v ≤ u := not_lt.mp hbefore
        have heq : u = forwardStep x v := le_antisymm (hnext_pos hpos) hle
        rw [heq]
        have hface := forward_at_face (x := x) hpos
        constructor <;> simp [hnotneg, hface]
    · have hle0 : v ≤ 0 := le_of_not_gt hpos
      have hge0 : 0 ≤ v := le_of_not_gt hneg
      have hvzero : v = 0 := le_antisymm hle0 hge0
      have hinside := stationary_inside x u
      have hclosed :
          (forwardCell x : ℝ) ≤ x + u * 0 ∧
            x + u * 0 ≤ (forwardCell x : ℝ) + 1 :=
        ⟨hinside.1, le_of_lt hinside.2⟩
      simpa [hnotneg, hvzero] using hclosed

/-- For any family of coordinate rays, a shared step that does not pass any
coordinate's next crossing stays in every current voxel. Axes whose bounds
are equalities reach their faces at the same parameter value. -/
theorem simultaneous_step
    {ι : Type} {x v : ι → ℝ} {u : ℝ}
    (hu : 0 < u)
    (hnext_pos : ∀ i, 0 < v i → u ≤ forwardStep (x i) (v i))
    (hnext_neg : ∀ i, v i < 0 → u ≤ reverseStep (x i) (v i)) :
    ∀ i,
      ((if v i < 0 then (reverseCell (x i) : ℝ)
                    else (forwardCell (x i) : ℝ))
          ≤ x i + u * v i ∧
        x i + u * v i ≤
          (if v i < 0 then (reverseCell (x i) : ℝ) + 1
                       else (forwardCell (x i) : ℝ) + 1)) ∧
      (0 < v i → u = forwardStep (x i) (v i) →
        x i + u * v i = (forwardCell (x i) : ℝ) + 1) ∧
      (v i < 0 → u = reverseStep (x i) (v i) →
        x i + u * v i = (reverseCell (x i) : ℝ)) := by
  intro i
  refine ⟨coordinate_step hu (hnext_pos i) (hnext_neg i), ?_, ?_⟩
  · intro hv heq
    rw [heq]
    exact forward_at_face (x := x i) hv
  · intro hv heq
    rw [heq]
    exact reverse_at_face (x := x i) hv

end JacobsRays
