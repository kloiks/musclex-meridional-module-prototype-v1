# Custom frame grouping: plan and effort

## Context
Today a grouping is one number `s`: the viewer takes a **sliding mean** of `s` frames ([multiscale.bin_time](src/meridional/multiscale.py#L108)). Each kept frame stays a column, and `s` is offered in the "Grouping scale" combo (`GROUPS` plus the tracker scales, [recording.py:19](src/meridional/recording.py#L19), `group_options`). The goal is groupings the user defines in a separate window, for example "frames 0-19 as one group, then one frame per group, then the last 20 as one group", or "every 2".

Decisions made:
- **Block mean.** Each group gives one averaged profile and one Gaussian fit. Plots show it as a plateau across the group's frames. The CSV has one row per group. "Every 2" means non-overlapping pairs.
- **Track positions come from the median over the group**, taken at the per-frame (smallest) tracker scale. A peak counts as present if it was detected in at least half of the group's frames. The tracker is not re-run.
- **Named presets, saved globally** in `parameters.json`. The rules are relative (`end`), so one preset works on any recording. Presets appear in the Grouping scale combo next to 1, 2, 4….

Built-in `s` values keep working exactly as now (sliding mean). Custom grouping is an extra kind of grouping and does not replace them.

## Key idea: keep everything column-shaped
Inside the code, a custom grouping is a **partition of the kept columns**. Its view arrays are the group means **written back to every member column**. The kymograph, the projections, `column_at(t)`, the time slider, the background panel and `smooth_series` then keep working unchanged, and the kymograph shows steps without extra work. Only two places need to know about the groups: the expensive per-column work (fit once per group, then copy to the members) and the CSV (one row per group).

## Steps

### 1. New module `src/meridional/grouping.py` (pure, testable)
- Rule = `(from, to, size)`. `from`/`to` are source frame numbers or `end` / `end-19`. `size` is an int or `all`.
- `parse_rules(rows, n_source)` resolves `end` and validates: no overlaps, from ≤ to. It raises `ValueError` with a readable message, in the same style as [frames.parse_frames](src/meridional/frames.py#L30).
- Frames that no rule covers become groups of 1.
- `partition(rules, frames, n_source)` returns `Partition(labels, groups, key, text)`:
  - `labels` is the group id of each kept column, `groups` is a list of column-index arrays, and `key` is hashable (preset name + resolved rules) for the caches.
  - Groups are cut from the source frames, then intersected with the kept frames. Empty groups are dropped. A group that spans excluded frames averages only its kept members.
  - The leftover at the end of a range (for example 2 on 7 frames) becomes a shorter last group.
- `block_mean(kymo, groups)` → array the same shape as `kymo`, each column holding its group's mean.
- `block_median(values, groups, min_present=0.5)` → per track × column. NaN where the peak was detected in fewer than half of the group's frames.
- `format_groups(partition, frames)` → "0-19 | 20 | 21 | … | 180-199 (162 groups)", for the dialog preview and the titles.

### 2. Parameters ([params.py](src/meridional/params.py))
- Add `custom_groupings={}` to `DEFAULTS` (`{name: [[from, to, size], …]}`). Mirror it in `config/parameters.json` and `tests/reference/config/parameters.json`.
- `grouping` can now hold an int or a preset name (string).

### 3. Recording ([recording.py](src/meridional/recording.py))
- `group_by(want)`: an int behaves as now. A preset name builds the `Partition` for this recording (each recording has its own because of `end`) and sets `self.k` to the smallest tracker scale.
- Replace `self.s` as the cache key with `self.gkey` (`s` or `partition.key`). Add `self.glabel` for titles ("s = 4" or "custom: rest20").
- `view`: for custom groupings, `grouped = block_mean(base, groups)`. Compute `profiles` and `column_backgrounds` on one representative column per group, then copy them to the members, so the background is fitted per group and not per frame.
- New properties `positions` / `heights` (track × column). They are `r[k]` / `height[k]` for sliding groupings and `block_median(...)` for custom ones. Use them in `peaks_at`, `tracks` and `gauss` instead of `self.r[self.k]`.
- `gauss`: loop over one representative column per group (sliding: every column, as now). Copy each fit to the group's members in the arrays and in `clusters`. The `prev` warm start carries on from group to group.
- `write_gauss`: file `gaussian_fits_s<s>.csv` or `gaussian_fits_custom_<slug>.csv`. For custom groupings, write one row per group with extra columns `frame_last, n_frames`. `frame` = first frame and `time_s` = mean time of the group. The header names the preset and lists its groups.
- `group_options(recs)` also returns the preset names.

### 4. Viewer and controls
- [controls.py GroupingBoxes.value](src/meridional/controls.py#L254): return an int for numbers, otherwise the preset name.
- [viewer.py](src/meridional/viewer.py):
  - `draw_kymo` / `draw_track` use `r.positions` / `r.heights` instead of `r.r[r.k, a]` (lines 444 and 506).
  - Titles use `r.glabel` / a `grouping_text()` helper in place of `self.grouping()` (lines 449, 493, 568, 596).
  - Time step buttons (line 87): for a custom grouping, jump to the start of the n-th next or previous group of the first recording. The current `n * s` stays for sliding groupings.
  - The tooltip on the grouping combo mentions custom groupings.
- The smoothing rows still work on the copied-out values, so they average plateaus. That is acceptable, and the guide mentions it.

### 5. Dialog `GroupingDialog` ([dialogs.py](src/meridional/dialogs.py))
- Left: a list of presets with New / Duplicate / Rename / Delete.
- Right: a `QTableWidget` of rules (From, To, Group size), with Add row / Remove row. Quick-fill buttons for common patterns: "every N", "first N together", "last N together".
- Below: a live preview from `format_groups` on the first loaded recording (or on a frame count typed in when none is loaded), plus any validation error in red. Save is disabled while there are errors.
- `save_cancel` the same way as the other dialogs. On save, write `custom_groupings` and call `viewer.refresh(keep_grouping=True)` so the combo gets the new names.
- Add a **"Grouping…"** button to the side panel in [kymo_gui.py:205](src/meridional/kymo_gui.py#L205), next to Background… / Normalization….

### 6. Docs
- USER_GUIDE.md: a "Custom grouping" section with the rule syntax, an example, what the median track position means, and the CSV columns. Update the gaussian_fits row in the outputs table.

## Effort (rough)
| Part | Size |
|---|---|
| grouping.py + unit tests | ~3 h |
| Recording changes (view, positions, gauss per group, CSV) | ~4 h |
| Viewer/controls (titles, stepping, combo values) | ~2 h |
| GroupingDialog + menu button | ~3–4 h |
| Docs, reference params, end-to-end check | ~1–2 h |
| **Total** | **about 1.5–2 days** |

Risks:
- The `self.s` → key rename touches every place that reads `r.s` ([plots.py:163](src/meridional/plots.py#L163), [test_outputs.py:207](tests/test_outputs.py#L207)).
- The median track position needs the per-frame tracks. For multiscale-only runs, the smallest tracker scale is used, which may be noisier than the larger ones.

## Verification
- Unit tests (`tests/test_grouping.py`):
  - Parsing `end`/`end-19`, overlaps and errors.
  - The partition with excluded frames and short last groups.
  - `block_mean` equals the hand-computed mean.
  - `block_median` presence threshold.
  - Uncovered frames become groups of 1.
- `tests/test_outputs.py`: the existing sliding-`s` checks still pass. Add a case: a preset on a reference recording, where `view.grouped` is constant within each group and equals the mean, `gauss` is identical across a group's members, and the CSV has one row per group per track.
- `python -m pytest tests`.
- Manual: `python -m meridional`, load the two WT4 reference recordings, open Grouping…, and create "rest20-1-end20" (`0-19 all`, `end-19-end all`). Check the preview. Pick the preset in the combo and confirm:
  - plateaus in the kymograph and the fit time series;
  - the step buttons jump group by group;
  - the titles name the preset;
  - `gaussian_fits_custom_rest20-1-end20.csv` is written;
  - switching back to `4` gives the same results as before.
