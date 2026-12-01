# Plan: link U-Net detections with min-cost flow

Status: proposed, not implemented.

## Goal
Offer min-cost flow (from `maxflow.py`) as an alternative to the frame-by-frame Hungarian linking in `unet.link`. The U-Net keeps doing the detection; the flow decides the tracks globally, sets the number of tracks from its costs, and handles splits and merges through the existing arcs.

## Current state
- `unet.link` matches detections frame by frame with the Hungarian algorithm (within `unet_gate`, bridging up to `unet_memory` missing frames), then drops tracks shorter than `unet_min_length`. A link, once made, is never revised.
- In `maxflow.py`, the linking stage (`build_graph`, `min_cost_flow`, `extract_tracks`, `arc_events`) does not depend on how the detections were produced. It needs, per detection: `frame`, `r`, `snr` (for the detection reward), `height` and `fwhm`.

## Detection table from the U-Net
| field | source |
|---|---|
| `frame`, `r` | `unet.find_peaks` (sub-pixel r) |
| `height` | value of the background-subtracted profile at r, as in `unet.peak_heights`, but computed for every detection |
| `fwhm` | `peak_widths` on the same profile at the nearest pixel; or drop the width term (W_WIDTH = 0), selectable |
| reward | from the score: `c_det = −w_det · (logit(score) − s_half) / s_scale`, a new `score` mode next to the current `logsnr` |

`−logit(p) = log((1−p)/p)` is exactly the Zhang detection cost for a confidence p. Focal-loss scores are not calibrated probabilities, so `s_half` and `s_scale` need tuning.

## Changes
1. **`maxflow.py`**: split out `link_flow(det, n_frames, p, reward="logsnr") -> (tracks, events)`, containing the graph, solver, extraction and events. Make `track()` call it. Its output must not change (regression test).
2. **`unet.py`**:
   - new parameter `unet_linker = "hungarian" | "maxflow"`, default `hungarian`;
   - `detect()`: if `maxflow`, build the detection table above and call `link_flow`;
   - fill r, height and score as (track × frame) arrays in the same layout as now, so the npz, `tracks.csv`, labels and viewer are unchanged;
   - write `events.csv` (splits and merges) when the linker is `maxflow`.
3. **Parameters**:
   - reuse the `maxflow_*` link costs (`max_shift`, `shift_scale`, `max_gap`, `c_miss`, `c_enter`, `c_exit`, `min_length`);
   - add `unet_flow_half` and `unet_flow_scale` for the score reward;
   - consider a lower `unet_threshold` for this linker (e.g. 0.2), so the flow can decide about weak detections;
   - the multiscale guide is optional: `unet_flow_guide = no | yes`, default `no`.
4. **Cache and GUI**:
   - add `unet_linker` and the flow parameters it uses to `unet.KEYS`;
   - add a linker choice to the U-Net group in `dialogs.PARAM_GROUPS`. Show the flow parameters only once, in the Max-flow group.
5. **Summary line**: add the linker, the number of detections and the number of events.

## Tests
- `link_flow` gives the same result as `maxflow.track` before the refactor.
- Synthetic detection table (two drifting peaks, one gap, one split): `link_flow` with the score reward finds two tracks, bridges the gap and reports the split.
- `unet.process` with each linker runs end to end on a tiny kymograph (random-weight checkpoint) and writes the same file layout.

## Evaluation
1. **Quick test before porting:** feed `train_unet.py`'s `detections/*.csv` (frame, r, score) from `meridional-simulation` to the original `flow_kymo_tracks.py` linking, with the score as the reward.
2. **After porting**, run `compare_trackers` on the simulations. Compare U-Net + Hungarian, U-Net + flow (at thresholds 0.4 and 0.2) and guided max-flow by:
   - track precision and recall;
   - fragmentation: tracks per true reflection;
   - recall of split and merge events.
3. **Real recordings:** compare track count, labelled peaks and track continuity in the viewer.

## Open questions
- Reward from the score only, or combined with the SNR on the profile?
- Keep the width term, which needs FWHM measured on the profile, or drop it?
- Should flow become the default linker if it wins on the simulations?
