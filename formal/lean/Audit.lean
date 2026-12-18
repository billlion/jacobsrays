import JacobsRays
import Lean.Util.CollectAxioms

/-
Check dependencies transitively, including imported lemmas. Allow only Lean's
three standard logical axioms: no unfinished proofs or additional assumptions.
-/
open Lean Elab Command in
run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for decl in #[``JacobsRays.forward_correct, ``JacobsRays.reverse_correct,
      ``JacobsRays.stationary_correct, ``JacobsRays.coordinate_step,
      ``JacobsRays.simultaneous_step, ``JacobsRays.advanceCell_valid,
      ``JacobsRays.minAxisCandidate_attained,
      ``JacobsRays.minAxisCandidate_le,
      ``JacobsRays.minAxisCandidate_pos,
      ``JacobsRays.eventStep_le_end,
      ``JacobsRays.eventStep_le_axis,
      ``JacobsRays.eventStep_before_end_tied,
      ``JacobsRays.eventTied_axis,
      ``JacobsRays.eventTied_nonempty,
      ``JacobsRays.tiedCrossing_internal,
      ``JacobsRays.remaining_after_crossing, ``JacobsRays.advanceDelay_pos,
      ``JacobsRays.intervalCover_append,
      ``JacobsRays.exactLoopInvariant_initial,
      ``JacobsRays.exactLoopInvariant_preserved,
      ``JacobsRays.exactLoopInvariant_preserved_atEvent,
      ``JacobsRays.exactLoopInvariant_preserved_atEvent_clipped,
      ``JacobsRays.exactLoopInvariant_finish,
      ``JacobsRays.loopVariant_decreases,
      ``JacobsRays.loop_terminates_from_variant] do
    let axioms ← Lean.collectAxioms decl
    for ax in axioms do
      unless allowed.contains ax do
        throwError "{decl} depends on unapproved axiom {ax}"
    logInfo m!"{decl}: axiom audit passed ({axioms})"
