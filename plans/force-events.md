# Plan: force events in `kymo_force.py`

Status: proposed, not implemented.

## Goal
Add events detected from the force trace to `<base>_events.csv` and the `_force.png` figure, next to the existing kymograph, beam-off, length-change and protocol events.

## Why not reuse `length_changes`
- It is tuned for fast steps between flat plateaus (`EVENT_GAP` 10 ms, `EVENT_PLATEAU` 20 ms). A force rise during activation takes tens to hundreds of ms.
- Its "moving" threshold is 25% of the fastest slope in the trace. The force drop and recovery at each length step (phases 1 and 2) are much faster than the activation rise, so they would set that maximum and the rise would fall below the threshold.
- Force often keeps changing slowly instead of settling, so widening the edges until the signal is within 2% of a plateau is unreliable.

## Approach: level crossings relative to rest and peak
New function `force_events(t, y, protocol, moves) -> list[dict]` in `kymo_force.py`.

1. **Baseline F₀**: median force before the first `Stimulus` protocol step. If the protocol has no `Stimulus` step, use an early window of the trace.
2. **Peak F_max**: a high percentile of the force (e.g. the 99th), so that a single spike does not set it. ΔF = F_max − F₀.
3. **Noise**: `1.4826 · median|Δy|`, the same estimate `length_changes` uses.
4. **Skip** when ΔF < k · noise (no activation).
5. **Events**:
   - `force rise start`: first time F > F₀ + max(5% · ΔF, 3 · noise)
   - `force 50% rise`, `force 90% rise`
   - `force peak`
   - `force relax 50%`, `force relax 10%`: after the end of the stimulus
6. **Optional, per length change**: force minimum (phase 1) and recovery (phase 2), searched within a short window after each `length change i start`.

## Integration
- `write_outputs`: call `force_events` on the force trace, which is always present.
- `collect_events`: add the new events with `source = "force trace"`.
- `draw_marks`: optionally mark the rise start and relaxation end on the force panel.
- Increase `CACHE_VERSION` so existing `_force.json` caches are regenerated.
- Put the new constants at the top of the module, next to the `EVENT_*` constants: rise and relaxation fractions, noise multiple, transient window.

## Tests (`tests/test_kymo_force.py`)
- Synthetic sigmoid rise and exponential relaxation: check the event times against known values within tolerance.
- Flat or noise-only force: no events.
- Force with length-step transients: the rise is still found, and the transients do not trigger false rise events.

## Open questions
- Which events are needed: only rise start and end, or also the 50%/90% levels, relaxation and the step transients?
- Should F₀ and F_max come from fixed protocol windows instead of whole-trace statistics?
- Is it enough to put these in the CSV, or should they also be marked on the figure?
