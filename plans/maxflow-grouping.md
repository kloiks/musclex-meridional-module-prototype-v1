# Plan: max-flow tracking on grouped frames

Status: proposed, not implemented.

## Goal
Let `maxflow.py` track on block means of `s` frames (s = 2, 4, …) instead of single frames. Faint peaks gain about √s in SNR, and consecutive columns stay independent, which the min-cost-flow costs assume.

## Current state
- `maxflow.track` works on single frames: `kymo[:, inp.frames]`, one column per kept frame.
- The multiscale guide (`load_guide`) has to have the same number of columns.
- `maxflow.npz` is saved with `scales=[1]`, so the viewer always pairs it with tracker level 0.

## Why block means rather than a sliding mean
A sliding mean (`multiscale.bin_time`) keeps n columns, but neighbouring columns then share s−1 frames:
- a noise peak lasts about s columns and can pass `maxflow_min_length`;
- the linking and `c_miss` costs assume consecutive columns are independent.

Block means (frames 0..s−1, s..2s−1, …) avoid both problems and run s times faster.

## Changes
1. **Parameter** `maxflow_group` (int, default 1):
   - add it to `maxflow.DEFAULTS` and `KEYS`, so changing it triggers a new run;
   - add it to the "Max-flow detection" group in `dialogs.PARAM_GROUPS`.
2. **`block_mean(kymo, s, frames)`**, a new helper in `maxflow.py`:
   - averages consecutive kept frames in blocks of s;
   - starts a new block at every gap in `frames`, so no block spans excluded or beam-off frames;
   - drops, or keeps and flags, a shorter last block of each run;
   - returns the block columns and, for each block, the frame it is assigned to: `start + s // 2`, in kept-frame indices.
3. **Guide**: sample `ref` from `load_guide` at each block's assigned frame, or average it over the block.
4. **`track()`**: run `detect_frames`, `build_graph` and `extract_tracks` on the blocks.
5. **Parameters that count columns**: `maxflow_max_gap`, `maxflow_min_length`, `maxflow_max_shift` and the √k in the shift cost now count blocks. Choose one:
   - (a) document that they count blocks, or
   - (b) convert from frames (`max_gap // s`, `ceil(min_length / s)`, `max_shift · s`).

   Recommendation: (b), so the same parameter set behaves about the same at every s.
6. **Output format**: keep r and height as (track × kept frame) arrays, filled only at each block's assigned frame and NaN elsewhere.
   - Save `scales=[s]` in `maxflow.npz`.
   - `tracks.csv` gets one row per block, using the assigned frame number.
   - `events.csv` uses the assigned frame numbers too.
7. **Viewer**: no changes needed. Choosing grouping s gives `scale_for → k = 0`, i.e. this run. At frame `start + s // 2`, `bin_time`'s sliding window covers exactly frames `start … start + s − 1`, so the displayed profile is the block that was tracked.
8. **Summary line and `run.json` facts**: add `group = s` and the number of blocks.

## Tests
- `block_mean`: block boundaries, splitting at gaps, a short last block, and the assigned frames.
- s = 1 reproduces the current output exactly (regression test against `tests/reference`).
- Synthetic faint drifting peak: found at s = 4 but not at s = 1, with r at the assigned frames within tolerance.

## Open questions
- Should a short last block be dropped, or kept with a flag?
- Should the per-frame parameters be converted (b) or left in block units (a)?
- Should the multiscale guide also be run on blocks, or stay per-frame and be sampled at block frames (the current proposal)?
