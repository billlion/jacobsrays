import JacobsRays.Step

/-!
# Exact loop state, invariant, and termination variant

The event loop is modelled with a natural-number cell index on each axis,
the direction of travel, and the parameter distance to the next face.
Stationary axes are distinguished from moving axes. The remaining-plane count
is the loop variant from the written exact-arithmetic proof.

This module proves local transition properties. It does not yet formalise
clipping, accumulated output records, or machine floating-point arithmetic.
-/

namespace JacobsRays

/-- Direction along one grid axis. -/
inductive RayDirection where
  | forward
  | backward
  | stationary
  deriving DecidableEq, Repr

/-- Cell index after advancing an axis if it is tied at the next crossing. -/
def advanceCell (c : ℕ) (d : RayDirection) (tied : Bool) : ℕ :=
  if tied then
    match d with
    | .forward => c + 1
    | .backward => c - 1
    | .stationary => c
  else c

/-- Number of internal grid planes still ahead of the current cell. -/
def remainingPlanes (n c : ℕ) (d : RayDirection) : ℕ :=
  match d with
  | .forward => n - 1 - c
  | .backward => c
  | .stationary => 0

/-- A tied, moving axis with an internal plane remaining advances to a valid
next cell. -/
theorem advanceCell_valid {n c : ℕ} {d : RayDirection}
    (hc : c < n)
    (hactive : d ≠ .stationary)
    (hremaining : 0 < remainingPlanes n c d) :
    advanceCell c d true < n := by
  cases d with
  | forward =>
      have hrem : 0 < n - 1 - c := by
        simpa [remainingPlanes] using hremaining
      have hinner : c + 1 < n := by omega
      simpa [advanceCell] using hinner
  | backward =>
      have hpositive : 0 < c := by
        simpa [remainingPlanes] using hremaining
      simp [advanceCell]
      omega
  | stationary =>
      cases hactive rfl

/-- Recomputing the next crossing from the advanced cell gives a positive
remaining-plane count exactly one smaller. -/
theorem remaining_after_crossing {n c : ℕ} {d : RayDirection}
    (hactive : d ≠ .stationary)
    (hremaining : 0 < remainingPlanes n c d) :
    remainingPlanes n (advanceCell c d true) d =
      remainingPlanes n c d - 1 := by
  cases d with
  | forward =>
      have hrem : 0 < n - 1 - c := by
        simpa [remainingPlanes] using hremaining
      have hinner : c + 1 < n := by omega
      simp [advanceCell, remainingPlanes]
      omega
  | backward =>
      have hpositive : 0 < c := by
        simpa [remainingPlanes] using hremaining
      simp [advanceCell, remainingPlanes]
  | stationary =>
      cases hactive rfl

/-- Update the countdown to the next plane. A tied axis starts its next
cell-width interval; every other axis subtracts the shared step. -/
noncomputable def advanceDelay (delta gap : Fin 3 → ℝ) (stop : ℝ) (i : Fin 3) : ℝ :=
  if delta i = stop then gap i else delta i - stop

/-- Positive next-crossing countdowns are preserved by a shared step. -/
theorem advanceDelay_pos {delta gap : Fin 3 → ℝ} {stop : ℝ}
    (hdelta : ∀ i, 0 < delta i)
    (hgap : ∀ i, 0 < gap i)
    (hstop : ∀ i, stop ≤ delta i) :
    ∀ i, 0 < advanceDelay delta gap stop i := by
  intro i
  by_cases htied : delta i = stop
  · simp [advanceDelay, htied, hgap i]
  · have hstrict : stop < delta i :=
      lt_of_le_of_ne (hstop i) (Ne.symm htied)
    simp [advanceDelay, htied]
    exact hstrict

/-- The total number of internal planes remaining in a three-axis walk. -/
def loopVariant (n c : Fin 3 → ℕ) (d : Fin 3 → RayDirection) : ℕ :=
  remainingPlanes (n 0) (c 0) (d 0) +
  remainingPlanes (n 1) (c 1) (d 1) +
  remainingPlanes (n 2) (c 2) (d 2)

/-- Advance every axis whose next plane is tied at the shared step. -/
def advanceCells (c : Fin 3 → ℕ) (d : Fin 3 → RayDirection)
    (tied : Fin 3 → Bool) : Fin 3 → ℕ :=
  fun i => advanceCell (c i) (d i) (tied i)

/-- Each tied axis has an internal crossing remaining, and at least one axis
is tied, so the total number of remaining internal planes strictly decreases. -/
theorem loopVariant_decreases
    {n c : Fin 3 → ℕ} {d : Fin 3 → RayDirection}
    {tied : Fin 3 → Bool}
    (hactive : ∀ i, tied i = true → d i ≠ .stationary)
    (hremaining : ∀ i, tied i = true →
      0 < remainingPlanes (n i) (c i) (d i))
    (hany : tied 0 = true ∨ tied 1 = true ∨ tied 2 = true) :
    loopVariant n (advanceCells c d tied) d < loopVariant n c d := by
  have h0 :
      remainingPlanes (n 0) (advanceCell (c 0) (d 0) (tied 0)) (d 0) =
        if tied 0 = true then
          remainingPlanes (n 0) (c 0) (d 0) - 1
        else remainingPlanes (n 0) (c 0) (d 0) := by
    by_cases ht : tied 0 = true
    · simp [ht, remaining_after_crossing (hactive 0 ht) (hremaining 0 ht)]
    · simp [ht, advanceCell]
  have h1 :
      remainingPlanes (n 1) (advanceCell (c 1) (d 1) (tied 1)) (d 1) =
        if tied 1 = true then
          remainingPlanes (n 1) (c 1) (d 1) - 1
        else remainingPlanes (n 1) (c 1) (d 1) := by
    by_cases ht : tied 1 = true
    · simp [ht, remaining_after_crossing (hactive 1 ht) (hremaining 1 ht)]
    · simp [ht, advanceCell]
  have h2 :
      remainingPlanes (n 2) (advanceCell (c 2) (d 2) (tied 2)) (d 2) =
        if tied 2 = true then
          remainingPlanes (n 2) (c 2) (d 2) - 1
        else remainingPlanes (n 2) (c 2) (d 2) := by
    by_cases ht : tied 2 = true
    · simp [ht, remaining_after_crossing (hactive 2 ht) (hremaining 2 ht)]
    · simp [ht, advanceCell]
  unfold loopVariant advanceCells
  rw [h0, h1, h2]
  rcases hany with h0 | h1 | h2
  · simp [h0]
    omega
  · simp [h0, h1]
    omega
  · simp [h0, h1, h2]
    omega

/-- A natural-valued strict loop variant makes any transition relation
well-founded. This is the termination principle used after proving
loopVariant_decreases for every non-final traversal step. -/
theorem loop_terminates_from_variant
    {State : Type} (variant : State → ℕ) (step : State → State → Prop)
    (hdecreases : ∀ ⦃next current⦄, step next current →
      variant next < variant current) :
    WellFounded step := by
  have hacc : ∀ k, ∀ s, variant s = k → Acc step s := by
    intro k
    induction k using Nat.strong_induction_on with
    | h k ih =>
        intro s hs
        refine Acc.intro ?_
        intro s' hstep
        exact ih (variant s') (by rw [hs]; exact hdecreases hstep) s' rfl
  constructor
  intro current
  exact hacc (variant current) current rfl

end JacobsRays
