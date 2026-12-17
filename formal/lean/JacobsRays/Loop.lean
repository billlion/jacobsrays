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
  have hr0 :
      remainingPlanes (n 0) (advanceCell (c 0) (d 0) (tied 0)) (d 0) =
        if tied 0 = true then
          remainingPlanes (n 0) (c 0) (d 0) - 1
        else remainingPlanes (n 0) (c 0) (d 0) := by
    by_cases ht : tied 0 = true
    · simp [ht, remaining_after_crossing (hactive 0 ht) (hremaining 0 ht)]
    · simp [ht, advanceCell]
  have hr1 :
      remainingPlanes (n 1) (advanceCell (c 1) (d 1) (tied 1)) (d 1) =
        if tied 1 = true then
          remainingPlanes (n 1) (c 1) (d 1) - 1
        else remainingPlanes (n 1) (c 1) (d 1) := by
    by_cases ht : tied 1 = true
    · simp [ht, remaining_after_crossing (hactive 1 ht) (hremaining 1 ht)]
    · simp [ht, advanceCell]
  have hr2 :
      remainingPlanes (n 2) (advanceCell (c 2) (d 2) (tied 2)) (d 2) =
        if tied 2 = true then
          remainingPlanes (n 2) (c 2) (d 2) - 1
        else remainingPlanes (n 2) (c 2) (d 2) := by
    by_cases ht : tied 2 = true
    · simp [ht, remaining_after_crossing (hactive 2 ht) (hremaining 2 ht)]
    · simp [ht, advanceCell]
  unfold loopVariant advanceCells
  rw [hr0, hr1, hr2]
  have h0le :
      (if tied 0 = true then
        remainingPlanes (n 0) (c 0) (d 0) - 1
       else remainingPlanes (n 0) (c 0) (d 0)) ≤
        remainingPlanes (n 0) (c 0) (d 0) := by
    by_cases ht : tied 0 = true <;> simp [ht] <;> omega
  have h1le :
      (if tied 1 = true then
        remainingPlanes (n 1) (c 1) (d 1) - 1
       else remainingPlanes (n 1) (c 1) (d 1)) ≤
        remainingPlanes (n 1) (c 1) (d 1) := by
    by_cases ht : tied 1 = true <;> simp [ht] <;> omega
  have h2le :
      (if tied 2 = true then
        remainingPlanes (n 2) (c 2) (d 2) - 1
       else remainingPlanes (n 2) (c 2) (d 2)) ≤
        remainingPlanes (n 2) (c 2) (d 2) := by
    by_cases ht : tied 2 = true <;> simp [ht] <;> omega
  have h0strict : tied 0 = true →
      (if tied 0 = true then
        remainingPlanes (n 0) (c 0) (d 0) - 1
       else remainingPlanes (n 0) (c 0) (d 0)) <
        remainingPlanes (n 0) (c 0) (d 0) := by
    intro ht
    have hpositive := hremaining 0 ht
    simp [ht]
    exact hpositive
  have h1strict : tied 1 = true →
      (if tied 1 = true then
        remainingPlanes (n 1) (c 1) (d 1) - 1
       else remainingPlanes (n 1) (c 1) (d 1)) <
        remainingPlanes (n 1) (c 1) (d 1) := by
    intro ht
    have hpositive := hremaining 1 ht
    simp [ht]
    exact hpositive
  have h2strict : tied 2 = true →
      (if tied 2 = true then
        remainingPlanes (n 2) (c 2) (d 2) - 1
       else remainingPlanes (n 2) (c 2) (d 2)) <
        remainingPlanes (n 2) (c 2) (d 2) := by
    intro ht
    have hpositive := hremaining 2 ht
    simp [ht]
    exact hpositive
  have hstrict :
      (if tied 0 = true then remainingPlanes (n 0) (c 0) (d 0) - 1
       else remainingPlanes (n 0) (c 0) (d 0)) <
          remainingPlanes (n 0) (c 0) (d 0) ∨
      (if tied 1 = true then remainingPlanes (n 1) (c 1) (d 1) - 1
       else remainingPlanes (n 1) (c 1) (d 1)) <
          remainingPlanes (n 1) (c 1) (d 1) ∨
      (if tied 2 = true then remainingPlanes (n 2) (c 2) (d 2) - 1
       else remainingPlanes (n 2) (c 2) (d 2)) <
          remainingPlanes (n 2) (c 2) (d 2) := by
    rcases hany with h | h | h
    · exact Or.inl (h0strict h)
    · exact Or.inr (Or.inl (h1strict h))
    · exact Or.inr (Or.inr (h2strict h))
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
        refine @Acc.intro State step s ?_
        intro s' hstep
        have hlt : variant s' < k := by
          calc
            variant s' < variant s := hdecreases hstep
            _ = k := hs
        exact ih (variant s') hlt s' rfl
  constructor
  intro current
  exact hacc (variant current) current rfl

end JacobsRays
