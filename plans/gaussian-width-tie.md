# Tied Gaussian widths: effort estimate for three options

## Context
The goal is a parameter that constrains the Gaussian widths in the meridional peak fits. Right now every Gaussian has its own sigma, fitted independently and bounded only by `gauss_fwhm_min/max`. The scope of the tie is not decided yet. This note estimates how much work each option is so you can choose.

How the fitting works now, in [gaussfit.py](src/meridional/gaussfit.py):
- `fit_cluster` fits one cluster per call with LM and the parameter vector `[a, b, (A, mu, s)…]`.
- Fixed parameters are removed through the `fitted` index set, the same way a fixed line already is.
- `fit_frame` loops over the clusters of one frame.
- `rest_lines` fits the resting average, but only when the line comes from the resting frames.
- [recording.py](src/meridional/recording.py) `gauss()` runs this over all frames and caches the results by `GaussSettings`.

## Shared plumbing (every option, about 1–2 h)
- Add one key to `config/parameters.json` (and `tests/reference/config/parameters.json`), for example `"gauss_width_tie": "none" | "cluster" | "rest" | "frame"`.
- Add a combo entry in the "Gaussian peak fitting" group in [dialogs.py](src/meridional/dialogs.py#L65), like `BG_FROM`.
- Add a field to `GaussSettings` (it is the cache key) and fill it in `gauss_settings()`. Pass it through `gauss()` to `fit_frame` and `rest_lines`.
- Mention it in the CSV header in `write_gauss`. Add a paragraph to USER_GUIDE.md.

## Option 1: one width shared within each cluster, per frame. Small (about half a day in total)
- In `fit_cluster`, keep only the first sigma in `fitted`. In `full(p)`, copy that sigma into every sigma slot. In `jac`, add all the sigma columns into the kept one.
- The bounds stay as they are. For warm starts, set every init sigma to their mean.
- The minimum point count drops from `3n+3` to `2n+4`.
- About 25 lines in gaussfit. The rest of the pipeline stays the same.
- Tests: a synthetic two-peak cluster with equal widths gives back one sigma, and an untied run matches the current results.
- Caveat: a single-peak cluster is unchanged. If the peaks in a cluster really differ in width (for example an overlapped satellite), their areas are biased.

## Option 2: each peak's width fitted once at rest, then fixed over time. Moderate (about 1 day)
- `rest_lines` would have to run the resting fit always: also with a per-frame line, and with the line fixed at 0 when `bg_zero` is set. It would also return `{track: s}` as well as the lines. GaussFits/cache and the overlay code that reads `lines` need a small update.
- `fit_cluster` gets an optional fixed `s` per peak: drop those indices from `fitted`, the same way the fixed line is dropped.
- `fit_frame` looks up the stored s by track.
- Edge cases to decide:
  - A track that is absent in the resting frames, or whose resting fit fails, has no width. It could fall back to a free width, or to the width from its first good frame.
  - The sequence is no longer fitted the same way when the resting fit fails.
- About 60–80 lines plus tests.
- Caveat: width changes during contraction (disorder, lattice strain) are often real signal. Fixing the width turns them into changes of height and area.

## Option 3: one width for every peak in a frame, across clusters. Large (about 2 days)
- The clusters are fitted independently now, so this needs either:
  - (a) A joint LM over every window: concatenated residuals, block Jacobian, one shared s. That means restructuring `fit_frame` and `rest_lines` and the warm-start bookkeeping, handling overlapping windows, and accepting that one bad cluster can now spoil the whole frame. Or:
  - (b) An outer 1-D search over s (Brent), with each cluster fitted at that fixed s using the option 2 machinery, minimising the total chi². This is simpler (about 1 day on top of option 2) but runs about 20–40× slower.
- Caveat: meridional reflections of different orders broaden differently, so one width in q across the whole profile is rarely physical. A width that is constant in d, or linear in q, would be more defensible, and it would add work beyond this.

## Recommendation
Option 1 is cheap and fits the code as it is. Option 2 is the natural next step if you want widths stable over time. Option 3 is only worth it with a physical reason for a single width.

## Verification (whichever option is built)
- `pytest tests/test_gaussfit.py tests/test_outputs.py`: with the tie set to "none", the reference outputs must not change.
- Run the viewer on `WT4_RigA_LoPassive1_0070`, switch the tie on and off, and check that the cache key changes, the overlays redraw, and the CSV header records the setting.
