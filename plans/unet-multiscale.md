# Plan: U-Net with multiscale input

Status: proposed, not implemented.

## Goal
Train a new peak-detection model that sees the kymograph at several time groupings, the same sliding means multiscale uses, instead of only single frames. Faint peaks that are only visible after averaging should become detectable, while positions are still resolved per frame. The output stays a per-frame score map, so the linking in `unet.py` and the viewer do not change.

## Current state
- `models/new_w61.pt` is a 2-D U-Net with **1 input channel**: `normalize(kymo)`, i.e. log intensity with the background along r removed and the noise scaled to 1. It is trained in `meridional-simulation/src/track-detection/nn/train_unet.py` on simulated sequences, with labels from `gt_heatmap.py`.
- Training uses random crops of 256 px × 64 frames. The receptive field in time is therefore limited, and the net never sees averages over the whole record.
- Multiscale information is currently used only by `multiscale.py` and as the guide for `maxflow.py`.

## Model inputs
Keep the U-Net architecture. Only the number of input channels changes. Candidate channels, each of size (r × frame) so that they can be stacked:

| set | channels | notes |
|---|---|---|
| A (baseline) | `normalize(kymo)` | the current new_w61 |
| B | `normalize(bin_time(kymo, s))` for s ∈ {1, 2, 4, 8, 16, n} | time pyramid; s = n is the whole-record mean |
| C | B + SNR maps `flat / σ` from `background.profile_noise` at the same s | gives the net the same baseline and noise estimates multiscale uses |
| D | C + guide prior: a Gaussian ridge (σ ≈ corridor) around the multiscale tracks read at scale 8 | strongest hint, but the net can learn to copy multiscale's mistakes |

Rules:
- Compute every channel on the **whole sequence after removing the excluded frames**, then crop. This is the only way the s = n and s = 16 channels carry context from the whole record, as they will at inference.
- With set D, randomly blank the prior channel during training (e.g. 30%), so the net also works without it and does not rely on the guide alone.

## Training (in meridional-simulation)
1. New script `train_unet_ms.py`, or a `--channels A|B|C|D` flag on `train_unet.py`.
2. **Feature cache:** for each simulated sequence, compute the channels once with this package's `multiscale.bin_time`, `background.profile_noise` and, for set D, `multiscale.track`. Store them as `.npy` next to the sequence. Import the functions, don't copy them, so training and inference stay identical.
3. Model: `first = Conv2d(C, base, 3)`. Everything else is unchanged: focal loss, crops, labels and threshold selection on the validation set.
4. Save in the checkpoint: `in_channels`, `channels` (a set name plus its scales), and the multiscale parameters used for features C and D (`smooth_p`, `noise_win`, `noise_pct`, `bg_method`, …).

## Evaluation
Use the scoring `train_unet.py` already has, on the same splits:
- per-frame precision, recall and F1, at the threshold chosen on validation;
- recall by noise level (`test_by_noise.csv`), which is where the time pyramid should help most;
- recall by reflection (`test_by_peak.csv`). M5 is held out, so compare it with M4;
- `compare_trackers.csv`: the new models against new_w61, multiscale and guided max-flow;
- position accuracy: the median |Δr| of matched peaks. Check that averaging over time does not blur positions while a peak is moving, e.g. during a length step.

On real recordings: run every model on the same recordings, compare track counts, labelled peaks and track continuity, and inspect them in the viewer.

Ablation order: A → B → C → D. Stop at the simplest set that clearly beats A.

## Integration (this repo, `unet.py`)
1. `heatmap()`: read `in_channels` and `channels` from the checkpoint and build the input stack with a new `model_input(kymo, pos, p, spec)`. If the checkpoint has no spec, use 1 channel, which keeps new_w61 working.
2. `build_net(base, levels, in_channels=1)`.
3. Set D needs a multiscale run first. Reuse `maxflow`'s approach of running or loading `multiscale.process` into a sibling folder.
4. `KEYS` / cache key: add the model file's SHA-256 (currently only its basename is used) and, for C and D, the multiscale parameters that feed the channels.
5. Select the model with a new parameter `unet_model`, a file in `models/`, shown in the U-Net group in `dialogs.PARAM_GROUPS`.
6. Tests: `model_input` shape and channel order; a checkpoint without a spec still loads; a tiny random-weight checkpoint for each channel set runs end to end.

## Risks
- **Edge effects in time:** `bin_time` shifts its window at the record ends, so the s = 16 channel near the ends is not centred on its frame. Simulations must contain short records and peaks near the ends.
- **Mismatch between simulation and real data** in noise and background affects the SNR channels (C) more than raw intensity. Check by noise level and on real recordings.
- **Fast changes:** coarse channels lag behind steps. The net has to learn to trust s = 1 there, so steps must be represented in training.
- **Memory:** 6 to 13 channels instead of 1. Inference on CPU for long records may need tiling along the frame axis.

## Open questions
- Which time scales: a fixed set {1, 2, 4, 8, 16, n}, or matched to `base` and the multiscale ladder?
- Is set D acceptable, given that it makes the U-Net depend on a multiscale run?
- Should training stay in meridional-simulation, or should the training code move here?
