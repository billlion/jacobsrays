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

/-- Positive next-crossing countdowns for moving axes are preserved by a shared step. -/
theorem advanceDelay_pos {delta gap : Fin 3 → ℝ} {stop : ℝ}
    {d : Fin 3 → RayDirection}
    (hgap : ∀ i, d i ≠ .stationary → 0 < gap i)
    (hstop : ∀ i, d i ≠ .stationary → stop ≤ delta i) :
    ∀ i, d i ≠ .stationary → 0 < advanceDelay delta gap stop i := by
  intro i hmoving
  by_cases htied : delta i = stop
  · simp [advanceDelay, htied, hgap i hmoving]
  · have hstrict : stop < delta i :=
      lt_of_le_of_ne (hstop i hmoving) (Ne.symm htied)
    simp [advanceDelay, htied]
    exact hstrict

/-- Advance every axis whose next plane is tied at the shared step. -/
def advanceCells (c : Fin 3 → ℕ) (d : Fin 3 → RayDirection)
    (tied : Fin 3 → Bool) : Fin 3 → ℕ :=
  fun i => advanceCell (c i) (d i) (tied i)

/-- Next-event candidate for one axis. A stationary axis contributes
the clipped-end distance, modelling the +infinity sentinel without doing
arithmetic with infinity. -/
def axisCandidate (endDelay : ℝ) (delta : Fin 3 → ℝ)
    (d : Fin 3 → RayDirection) (i : Fin 3) : ℝ :=
  if d i = .stationary then endDelay else delta i

/-- Minimum of the three finite axis candidates. -/
def minAxisCandidate (candidate : Fin 3 → ℝ) : ℝ :=
  min (candidate 0) (min (candidate 1) (candidate 2))

/-- The minimum of the three candidates is attained by an axis. -/
theorem minAxisCandidate_attained (candidate : Fin 3 → ℝ) :
    ∃ i, minAxisCandidate candidate = candidate i := by
  unfold minAxisCandidate
  by_cases h0 : candidate 0 ≤ min (candidate 1) (candidate 2)
  · exact ⟨0, by rw [min_eq_left h0]⟩
  · by_cases h1 : candidate 1 ≤ candidate 2
    · have h10 : candidate 1 < candidate 0 := by
        have hnot : ¬ candidate 0 ≤ candidate 1 := by
          simpa [min_eq_left h1] using h0
        exact lt_of_not_ge hnot
      refine ⟨1, ?_⟩
      rw [min_eq_left h1, min_eq_right (le_of_lt h10)]
    · have h21 : candidate 2 < candidate 1 := lt_of_not_ge h1
      have h20 : candidate 2 < candidate 0 := by
        have hnot : ¬ candidate 0 ≤ candidate 2 := by
          simpa [min_eq_right (le_of_lt h21)] using h0
        exact lt_of_not_ge hnot
      refine ⟨2, ?_⟩
      rw [min_eq_right (le_of_lt h21), min_eq_right (le_of_lt h20)]

/-- Each axis candidate is above the nested minimum. -/
theorem minAxisCandidate_le (candidate : Fin 3 → ℝ) (i : Fin 3) :
    minAxisCandidate candidate ≤ candidate i := by
  refine Fin.cases ?_ ?_ i
  · exact min_le_left _ _
  · intro j
    refine Fin.cases ?_ ?_ j
    · exact le_trans (min_le_right _ _) (min_le_left _ _)
    · intro k
      have hk : k = 0 := Subsingleton.elim _ _
      subst k
      exact le_trans (min_le_right _ _) (min_le_right _ _)

/-- Positivity of all three candidates implies positivity of their minimum. -/
theorem minAxisCandidate_pos {candidate : Fin 3 → ℝ}
    (hpositive : ∀ i, 0 < candidate i) :
    0 < minAxisCandidate candidate := by
  obtain ⟨i, hi⟩ := minAxisCandidate_attained candidate
  rw [hi]
  exact hpositive i

/-- Exact shared increment: the minimum of the distance to the clipped exit
and the three next-face distances. -/
noncomputable def eventStep (endDelay : ℝ) (delta : Fin 3 → ℝ)
    (d : Fin 3 → RayDirection) : ℝ :=
  min endDelay (minAxisCandidate (axisCandidate endDelay delta d))

/-- The selected event cannot pass the clipped endpoint. -/
theorem eventStep_le_end (endDelay : ℝ) (delta : Fin 3 → ℝ)
    (d : Fin 3 → RayDirection) :
    eventStep endDelay delta d ≤ endDelay := by
  exact min_le_left _ _

/-- The selected event cannot pass any moving-axis crossing. -/
theorem eventStep_le_axis {endDelay : ℝ} {delta : Fin 3 → ℝ}
    {d : Fin 3 → RayDirection} {i : Fin 3}
    (hmoving : d i ≠ .stationary) :
    eventStep endDelay delta d ≤ delta i := by
  calc
    eventStep endDelay delta d ≤
        minAxisCandidate (axisCandidate endDelay delta d) :=
      min_le_right _ _
    _ ≤ axisCandidate endDelay delta d i :=
      minAxisCandidate_le _ _
    _ = delta i := by simp [axisCandidate, hmoving]

/-- If the selected event is strictly before the clipped endpoint, some
moving axis attains it exactly. -/
theorem eventStep_before_end_tied {endDelay : ℝ}
    {delta : Fin 3 → ℝ} {d : Fin 3 → RayDirection}
    (hbefore : eventStep endDelay delta d < endDelay) :
    ∃ i, d i ≠ .stationary ∧ eventStep endDelay delta d = delta i := by
  let candidate : Fin 3 → ℝ := axisCandidate endDelay delta d
  have hminimum : minAxisCandidate candidate < endDelay := by
    have houter : min endDelay (minAxisCandidate candidate) < endDelay := by
      simpa [eventStep, candidate] using hbefore
    by_cases hle : endDelay ≤ minAxisCandidate candidate
    · rw [min_eq_left hle] at houter
      exact False.elim (lt_irrefl _ houter)
    · exact lt_of_not_ge hle
  obtain ⟨i, hi⟩ := minAxisCandidate_attained candidate
  have hcandidate : candidate i < endDelay := by
    rw [← hi]
    exact hminimum
  have hmoving : d i ≠ .stationary := by
    intro hstationary
    have heq : candidate i = endDelay := by
      simp [candidate, axisCandidate, hstationary]
    rw [heq] at hcandidate
    exact (lt_irrefl _ hcandidate).elim
  have hselected : eventStep endDelay delta d = candidate i := by
    change min endDelay (minAxisCandidate candidate) = candidate i
    rw [min_eq_right (le_of_lt hminimum), hi]
  have haxis : candidate i = delta i := by
    simp [candidate, axisCandidate, hmoving]
  exact ⟨i, hmoving, hselected.trans haxis⟩

/-- Boolean tie set used by the exact loop transition. -/
noncomputable def eventTied (step : ℝ) (delta : Fin 3 → ℝ)
    (d : Fin 3 → RayDirection) : Fin 3 → Bool :=
  fun i => if d i = .stationary then false else decide (delta i = step)

/-- A true event tie is a moving axis whose crossing equals the shared step. -/
theorem eventTied_axis {step : ℝ} {delta : Fin 3 → ℝ}
    {d : Fin 3 → RayDirection} {i : Fin 3}
    (htied : eventTied step delta d i = true) :
    d i ≠ .stationary ∧ delta i = step := by
  by_cases hstationary : d i = .stationary
  · simp [eventTied, hstationary] at htied
  · simp [eventTied, hstationary] at htied
    exact ⟨hstationary, htied⟩

/-- Before the clipped endpoint, the finite minimum has at least one tied
moving axis. -/
theorem eventTied_nonempty {endDelay : ℝ} {delta : Fin 3 → ℝ}
    {d : Fin 3 → RayDirection}
    (hbefore : eventStep endDelay delta d < endDelay) :
    eventTied (eventStep endDelay delta d) delta d 0 = true ∨
    eventTied (eventStep endDelay delta d) delta d 1 = true ∨
    eventTied (eventStep endDelay delta d) delta d 2 = true := by
  obtain ⟨i, hmoving, hevent⟩ :=
    eventStep_before_end_tied (endDelay := endDelay) hbefore
  have htied : eventTied (eventStep endDelay delta d) delta d i = true := by
    simp [eventTied, hmoving, hevent.symm]
  by_cases hi0 : i = 0
  · subst i
    exact Or.inl htied
  · by_cases hi1 : i = 1
    · subst i
      exact Or.inr (Or.inl htied)
    · have hval0 : i.val ≠ 0 := by
        intro h
        apply hi0
        exact Fin.ext h
      have hval1 : i.val ≠ 1 := by
        intro h
        apply hi1
        exact Fin.ext h
      have hval2 : i.val = 2 := by omega
      have hi2 : i = 2 := Fin.ext hval2
      subst i
      exact Or.inr (Or.inr htied)

/-- A tied next-face crossing before the clipped endpoint cannot be an
outer box face. The crossing-distance equations and endpoint-in-box
inequalities are the geometric clipping facts for one axis. -/
theorem tiedCrossing_internal
    {n c : ℕ} {d : RayDirection} {x speed endDelay step delta : ℝ}
    (hc : c < n)
    (hspeed : 0 < speed)
    (hforward : d = .forward →
      delta = ((c : ℝ) + 1 - x) / speed ∧
        x + endDelay * speed ≤ (n : ℝ))
    (hbackward : d = .backward →
      delta = (x - (c : ℝ)) / speed ∧
        0 ≤ x - endDelay * speed)
    (hmoving : d ≠ .stationary)
    (hevent : delta = step)
    (hbefore : step < endDelay) :
    0 < remainingPlanes n c d := by
  by_cases hpositive : 0 < remainingPlanes n c d
  · exact hpositive
  · have hzero : remainingPlanes n c d = 0 := by omega
    cases d with
    | forward =>
        have hlast : c + 1 = n := by
          simp [remainingPlanes] at hzero
          omega
        have hlastReal : (c : ℝ) + 1 = (n : ℝ) := by
          exact_mod_cast hlast
        obtain ⟨hcross, hend⟩ := hforward rfl
        have hdeltaMul : delta * speed = (n : ℝ) - x := by
          calc
            delta * speed = (((c : ℝ) + 1 - x) / speed) * speed := by
              rw [hcross]
            _ = (c : ℝ) + 1 - x :=
              div_mul_cancel₀ _ (ne_of_gt hspeed)
            _ = (n : ℝ) - x := by rw [hlastReal]
        have hdeltaLt : delta < endDelay := by
          rw [hevent]
          exact hbefore
        have hstrict := mul_lt_mul_of_pos_right hdeltaLt hspeed
        have hendMul : endDelay * speed ≤ (n : ℝ) - x := by
          linarith [hend]
        rw [hdeltaMul] at hstrict
        linarith
    | backward =>
        have hfirst : c = 0 := by
          simp [remainingPlanes] at hzero
          omega
        have hfirstReal : (c : ℝ) = 0 := by exact_mod_cast hfirst
        obtain ⟨hcross, hend⟩ := hbackward rfl
        have hdeltaMul : delta * speed = x := by
          calc
            delta * speed = ((x - (c : ℝ)) / speed) * speed := by
              rw [hcross]
            _ = x - (c : ℝ) := div_mul_cancel₀ _ (ne_of_gt hspeed)
            _ = x := by rw [hfirstReal]; ring
        have hdeltaLt : delta < endDelay := by
          rw [hevent]
          exact hbefore
        have hstrict := mul_lt_mul_of_pos_right hdeltaLt hspeed
        have hendMul : endDelay * speed ≤ x := by linarith [hend]
        rw [hdeltaMul] at hstrict
        linarith
    | stationary =>
        exact (hmoving rfl).elim

/-- Every parameter strictly inside [alpha, t] belongs to at least one
emitted interval (closed at its endpoints). -/
def intervalCover (alpha t : ℝ) (records : List (ℝ × ℝ)) : Prop :=
  ∀ u, alpha < u → u < t →
    ∃ r, r ∈ records ∧ r.1 ≤ u ∧ u ≤ r.2

/-- Appending the emitted interval [t, stop] extends coverage to stop. -/
theorem intervalCover_append
    {alpha t stop : ℝ} {records : List (ℝ × ℝ)}
    (hcover : intervalCover alpha t records) :
    intervalCover alpha stop (records ++ [(t, stop)]) := by
  intro u hαu hus
  by_cases hut : u < t
  · obtain ⟨r, hr, hleft, hright⟩ := hcover u hαu hut
    exact ⟨r, List.mem_append.mpr (Or.inl hr), hleft, hright⟩
  · have htu : t ≤ u := le_of_not_gt hut
    exact ⟨(t, stop), by simp, htu, le_of_lt hus⟩

/-- The exact loop invariant combines parameter progress, coverage by emitted
intervals, valid cell indices, and positive crossing countdowns on moving
axes. The coordinate-wise geometric part is supplied by coordinate_step and
simultaneous_step. -/
def exactLoopInvariant (alpha beta t : ℝ) (records : List (ℝ × ℝ))
    (n c : Fin 3 → ℕ) (d : Fin 3 → RayDirection)
    (delta : Fin 3 → ℝ) : Prop :=
  alpha ≤ t ∧ t < beta ∧
  intervalCover alpha t records ∧
  (∀ i, c i < n i) ∧
  (∀ i, d i ≠ .stationary → 0 < delta i)

/-- With an empty output at the clipped entry parameter, the exact loop
invariant holds whenever initial cells and crossing countdowns are valid. -/
theorem exactLoopInvariant_initial
    {alpha beta : ℝ} {n c : Fin 3 → ℕ}
    {d : Fin 3 → RayDirection} {delta : Fin 3 → ℝ}
    (hinterval : alpha < beta)
    (hcells : ∀ i, c i < n i)
    (hdelta : ∀ i, d i ≠ .stationary → 0 < delta i) :
    exactLoopInvariant alpha beta alpha [] n c d delta := by
  refine ⟨le_rfl, hinterval, ?_, hcells, hdelta⟩
  intro u hαu hut
  linarith

/-- A nonfinal crossing step preserves the exact loop invariant when all
selected axes have an internal plane remaining and every next event is at or
after the shared stop. The emitted interval is appended and tied axes advance
together. -/
theorem exactLoopInvariant_preserved
    {alpha beta t step : ℝ} {records : List (ℝ × ℝ)}
    {n c : Fin 3 → ℕ} {d : Fin 3 → RayDirection}
    {delta gap : Fin 3 → ℝ} {tied : Fin 3 → Bool}
    (hinv : exactLoopInvariant alpha beta t records n c d delta)
    (hstep : 0 < step)
    (hbeforeExit : t + step < beta)
    (hgap : ∀ i, d i ≠ .stationary → 0 < gap i)
    (hnext : ∀ i, d i ≠ .stationary → step ≤ delta i)
    (hactive : ∀ i, tied i = true → d i ≠ .stationary)
    (hremaining : ∀ i, tied i = true →
      0 < remainingPlanes (n i) (c i) (d i)) :
    exactLoopInvariant alpha beta (t + step)
      (records ++ [(t, t + step)])
      n (advanceCells c d tied) d (advanceDelay delta gap step) := by
  rcases hinv with ⟨halpha, _htbeta, hcoverage, hcells, _hdelta⟩
  have halphaStop : alpha ≤ t + step := by linarith
  have hprogress : t < t + step := by linarith
  refine ⟨halphaStop, hbeforeExit,
    intervalCover_append hcoverage, ?_, ?_⟩
  · intro i
    by_cases htied : tied i = true
    · have hvalid := advanceCell_valid (n := n i) (c := c i) (d := d i)
        (hcells i) (hactive i htied) (hremaining i htied)
      simpa [advanceCells, htied] using hvalid
    · simpa [advanceCells, advanceCell, htied] using hcells i
  · exact advanceDelay_pos hgap hnext

/-- The invariant-preservation theorem instantiated with the exact minimum.
The endpoint distance is beta - t; stationary directions contribute that
endpoint distance and never enter the tie set. -/
theorem exactLoopInvariant_preserved_atEvent
    {alpha beta t endDelay : ℝ} {records : List (ℝ × ℝ)}
    {n c : Fin 3 → ℕ} {d : Fin 3 → RayDirection}
    {delta gap : Fin 3 → ℝ}
    (hinv : exactLoopInvariant alpha beta t records n c d delta)
    (hendDelay : 0 < endDelay)
    (hbeta : beta = t + endDelay)
    (hgap : ∀ i, d i ≠ .stationary → 0 < gap i)
    (hremaining : ∀ i,
      eventTied (eventStep endDelay delta d) delta d i = true →
      0 < remainingPlanes (n i) (c i) (d i))
    (hbefore : eventStep endDelay delta d < endDelay) :
    exactLoopInvariant alpha beta (t + eventStep endDelay delta d)
      (records ++ [(t, t + eventStep endDelay delta d)])
      n (advanceCells c d (eventTied (eventStep endDelay delta d) delta d))
      d
      (advanceDelay delta gap (eventStep endDelay delta d)) := by
  have hinv' := hinv
  rcases hinv with ⟨_halpha, _htbeta, _hcoverage, _hcells, hdelta⟩
  have hcandidates : ∀ i, 0 < axisCandidate endDelay delta d i := by
    intro i
    by_cases hstationary : d i = .stationary
    · simpa [axisCandidate, hstationary] using hendDelay
    · simpa [axisCandidate, hstationary] using hdelta i hstationary
  have hminpositive : 0 < minAxisCandidate (axisCandidate endDelay delta d) :=
    minAxisCandidate_pos hcandidates
  have hstep : 0 < eventStep endDelay delta d := by
    change 0 < min endDelay (minAxisCandidate (axisCandidate endDelay delta d))
    rcases le_total endDelay (minAxisCandidate (axisCandidate endDelay delta d)) with
      hle | hle
    · rw [min_eq_left hle]
      exact hendDelay
    · rw [min_eq_right hle]
      exact hminpositive
  have hbeforeExit : t + eventStep endDelay delta d < beta := by
    rw [hbeta]
    linarith
  have hnext : ∀ i, d i ≠ .stationary →
      eventStep endDelay delta d ≤ delta i := by
    intro i hmoving
    exact eventStep_le_axis hmoving
  have hactive : ∀ i,
      eventTied (eventStep endDelay delta d) delta d i = true →
      d i ≠ .stationary := by
    intro i htied
    exact (eventTied_axis htied).1
  exact exactLoopInvariant_preserved hinv' hstep hbeforeExit hgap hnext
    hactive hremaining

/-- The internal-plane premise follows from the clipped endpoint
remaining inside the box and the exact next-face formulas. -/
theorem exactLoopInvariant_preserved_atEvent_clipped
    {alpha beta t endDelay : ℝ} {records : List (ℝ × ℝ)}
    {n c : Fin 3 → ℕ} {d : Fin 3 → RayDirection}
    {delta gap x speed : Fin 3 → ℝ}
    (hinv : exactLoopInvariant alpha beta t records n c d delta)
    (hendDelay : 0 < endDelay)
    (hbeta : beta = t + endDelay)
    (hgap : ∀ i, d i ≠ .stationary → 0 < gap i)
    (hspeed : ∀ i, d i ≠ .stationary → 0 < speed i)
    (hforward : ∀ i, d i = .forward →
      delta i = ((c i : ℝ) + 1 - x i) / speed i ∧
        x i + endDelay * speed i ≤ (n i : ℝ))
    (hbackward : ∀ i, d i = .backward →
      delta i = (x i - (c i : ℝ)) / speed i ∧
        0 ≤ x i - endDelay * speed i)
    (hbefore : eventStep endDelay delta d < endDelay) :
    exactLoopInvariant alpha beta (t + eventStep endDelay delta d)
      (records ++ [(t, t + eventStep endDelay delta d)])
      n (advanceCells c d (eventTied (eventStep endDelay delta d) delta d))
      d
      (advanceDelay delta gap (eventStep endDelay delta d)) := by
  have hinv' := hinv
  rcases hinv with ⟨_halpha, _htbeta, _hcoverage, hcells, _hdelta⟩
  have hremaining : ∀ i,
      eventTied (eventStep endDelay delta d) delta d i = true →
      0 < remainingPlanes (n i) (c i) (d i) := by
    intro i htied
    obtain ⟨hmoving, hevent⟩ := eventTied_axis htied
    exact tiedCrossing_internal (hcells i) (hspeed i hmoving)
      (hforward i) (hbackward i) hmoving hevent hbefore
  exact exactLoopInvariant_preserved_atEvent hinv' hendDelay hbeta hgap
    hremaining hbefore

/-- The final interval ending at the clipped exit completes coverage
through the whole clipped parameter interval. -/
theorem exactLoopInvariant_finish
    {alpha beta t : ℝ} {records : List (ℝ × ℝ)}
    {n c : Fin 3 → ℕ} {d : Fin 3 → RayDirection}
    {delta : Fin 3 → ℝ}
    (hinv : exactLoopInvariant alpha beta t records n c d delta) :
    intervalCover alpha beta (records ++ [(t, beta)]) := by
  rcases hinv with ⟨_halpha, htbeta, hcoverage, _hcells, _hdelta⟩
  exact intervalCover_append hcoverage

/-- The total number of internal planes remaining in a three-axis walk. -/
def loopVariant (n c : Fin 3 → ℕ) (d : Fin 3 → RayDirection) : ℕ :=
  remainingPlanes (n 0) (c 0) (d 0) +
  remainingPlanes (n 1) (c 1) (d 1) +
  remainingPlanes (n 2) (c 2) (d 2)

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
    by_cases ht : tied 0 = true <;> simp [ht]
  have h1le :
      (if tied 1 = true then
        remainingPlanes (n 1) (c 1) (d 1) - 1
       else remainingPlanes (n 1) (c 1) (d 1)) ≤
        remainingPlanes (n 1) (c 1) (d 1) := by
    by_cases ht : tied 1 = true <;> simp [ht]
  have h2le :
      (if tied 2 = true then
        remainingPlanes (n 2) (c 2) (d 2) - 1
       else remainingPlanes (n 2) (c 2) (d 2)) ≤
        remainingPlanes (n 2) (c 2) (d 2) := by
    by_cases ht : tied 2 = true <;> simp [ht]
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
