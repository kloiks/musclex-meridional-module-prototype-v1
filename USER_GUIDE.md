# User guide: Meridional kymographs

## What it is for

This app shows how the meridional X-ray reflections of muscle (M3, M6, Tn1, …) move and change in strength over time. It can also show the force and length recorded at the same time, and compare up to four recordings.

For each recording it:

1. finds M3 in the first image and uses it to convert pixels to nm;
2. builds a **kymograph**: the strip along the meridian of every image, placed side by side in time;
3. lines up the force and length with the images, if you give a `.ddf` file;
4. finds the peaks, follows them over time and names them.

**You need:** a folder of quadrant-folded TIFF images (`qf_results`) and, optionally, the Aurora `.ddf` force file.

**Terminology:**
* *d* is the spacing of a reflection in nm.
* *Radius* is the distance from the image centre in pixels (px).
* *SNR* is how far a peak stands above the noise.
* *Track* is one peak followed over time.

## Quick start

1. Start the app: `meridional-gui` (or `python -m meridional`)
2. Click **QF folder…** and choose the images. Optionally choose a **DDF file…** (the file dialog opens in the folder that holds the image folder) and an **Output…** folder (default: `kymo` inside the image folder).
3. Fill in row 2 to compare a second recording. **+ Add third folder** and **+ Add fourth folder** add more rows; **− Remove third/fourth folder** removes the last row and its recording from the plots.
4. Next to **Process patterns using**, choose a detector (default U-Net) and click the green **Process** button:
   - **U-Net peak detection** finds peaks in single frames with a trained neural network. Faster with a graphics card, but works without one.
   - **Multiscale peak detection** averages frames to find weak peaks, then follows them down to shorter times.
5. Wait for `done` in the log. The plots appear below it.
6. Check the px to nm conversion with **Calibration…** (from M3, or from a calibrant ring). If you change it, run again.
7. If you update any of parameters in the **Params** window, run again. 

Steps that have not changed are skipped when you run again (loaded from cache).

## How the peaks are found

Both detectors start from the kymograph, where each column is the intensity along the meridian in one frame. Both do the same three things:

1. **find** the peaks: the bumps in each profile that stand above the background and the noise;
2. **link** them over time into tracks, so that "the bump at 14.30 nm in frame 10" and "the bump at 14.32 nm in frame 11" become one reflection;
3. **name** each track after the closest peak in **Expected peaks…**.

Excluded frames (and blank frames) are left out before any of this. The two detectors differ in how they find and link the peaks.

### Multiscale: from the long average down to single frames

A weak reflection can be lost in the noise of one frame and still be clear in the average of many frames. Multiscale makes use of this:

1. It averages neighbouring frames at several levels. Level 1 is single frames, then 2, 4, 8, … frames (with **Scale ratio** 2), and at the top the average of the whole recording.
2. In the **average of the whole recording** it keeps only the clear peaks (SNR at least 3). These are the **anchors**: each anchor is one reflection that is surely there. With **Seed anchors at expected peaks**, it also looks at the expected positions, even where nothing shows in the overall average.
3. It then works **down the levels**. At each level a peak is accepted only if it lies close to a peak accepted one level up and close to its anchor (within the **corridor half-width**, 4 px). The SNR it needs goes down step by step, to 1.1 in single frames. A weak peak can be accepted at short averages because the levels above have already shown where to look.
4. For each anchor, the **resolution scale** is the shortest average at which the peak is found in at least half the frames. Its track in `tracks.csv` is read at that scale.

*Good at:* weak peaks, steady recordings, and results that are easy to trace back.
*Less good at:* peaks that move far, split in two or appear late. A peak has to stay inside its corridor, and it has to be visible in the long average (or be an expected peak) to be found at all.

The **Grouping scale** in the viewer shows the multiscale tracks at the level you choose.

### U-Net: a trained neural network reads the picture

A U-Net is a kind of neural network that looks at an image and marks, pixel by pixel, what it was trained to find. This one was trained to find meridional peaks in kymographs on simulated synthetic data similar to actual diffraction data.

1. The kymograph is prepared the same way as in training: log intensity, background removed, noise scaled to the same level.
2. The network looks at the **whole kymograph at once**. Like a person reading it by eye, it uses the neighbouring frames and positions as well as the point itself. It gives every pixel a **score from 0 to 1** for how sure it is that a peak is there.
3. In each frame, every local maximum of the score above the **score threshold** (0.4) counts as a peak.
4. Peaks in neighbouring frames are **linked** into tracks, each to its best partner within the **max step** (10 px). A track may skip up to 10 frames where the peak is missing. Tracks found in fewer than 20 frames are dropped.
5. Peak **heights** are read from the background-subtracted profile at each peak's position. The network gives positions only.

Tracks that match no expected peak are kept as **X1, X2, …** (shown with **Show unmatched tracks**). Pieces of one reflection that never share a frame may share a name.

*Good at:* peaks that move, appear or disappear, and positions in single frames with no averaging. It is faster with a graphics card.
*Less good at:* very faint peaks, and patterns that look unlike what it was trained on. Its score is not an SNR. If it misses peaks you can see, lower the threshold; if it finds false ones, raise it.

In cases where it misses consistently a feature, please report so that we can correct this behavior. 

### Which one to use

| Your data | Try |
|---|---|
| Not sure | **U-Net** (the default), then check the tracks against the kymograph |
| Weak peaks, little movement | **Multiscale** |
| Peaks that shift a lot, appear or disappear | **U-Net** |
| Short recording (< ~40 frames) | **Multiscale**, or U-Net with a lower **Min detected frames** |

Each detector saves its results in its own folder (`multiscale_w<W>/`, `unet_w<W>/`), so running one does not overwrite the other.

## Settings windows

The four buttons are at the top right. **Changes take effect on the next run.** Settings apply to all recordings, except the calibration and the frames to exclude, which are kept per recording.

### Expected peaks…

The list used to name peaks.

| Column | Meaning |
|---|---|
| name | Name shown on the plots |
| d (nm) | Expected spacing |
| tolerance (%) | How far from d a peak may be and still get the name. Grey = the default from **Parameters…** |

A tolerance never reaches past the midpoint between two neighbouring peaks.

### Calibration…

The px to nm conversion can come from two sources:

- **M3** (default): M3 in a few resting frames (default frames 1–5, averaged) is assumed to be at d = 14.34 nm. Its position is the centre of a Gaussian fitted to the M3 peak, to a fraction of a pixel. M3 moves when the muscle is activated or stretched, so this is only right if those frames are at rest. In the active recordings checked so far even frame 0 is not at rest; use the calibrant for those.
- **Calibrant**: the first ring of a calibrant (silver behenate, d = 5.83803 nm) in a separate calibrant image. It does not depend on the muscle. It is the same calibration as MuscleX's: scale = d × ring radius.

**Calibrate from** in **Parameters…** sets the source for every recording. In this window you can choose it per recording. Each recording has one row:

| Control | Meaning |
|---|---|
| M3 / Calibrant | Which conversion this recording uses |
| px box, Auto | M3 position (see below) |
| file name, **…** | Calibrant source: a calibrant image (Eiger `_master.h5`, `.tif`, …) or a MuscleX `calibration.info`. When none is chosen, the recording's MuscleX `settings/calibration.info` is used |
| info | Both scales, where M3 should be according to the calibrant, the difference in %, and the d(M3) the calibrant gives |

**M3 projections** tab: the profile used to find M3, averaged over the chosen frames, one plot per recording (with several recordings the plots scroll). The red dashed line is the M3 in use, the grey dotted line is the one found by the chosen method, and the blue line is where the calibrant puts M3. The inset zooms in on M3: the profile points, the fit window (shaded) and, for the Gaussian, the fitted curve with its centre and width (σ).

| Control | Meaning |
|---|---|
| M3: frames | Frames averaged, numbered from 0 (default 1-5; frame 0 is often only partly exposed). Blank frames and the frames to exclude are left out |
| position from | `gaussian`: centre of a Gaussian fitted round the peak (default). `centroid`: intensity-weighted centre. `max`: brightest whole pixel (the old method). If the Gaussian fit fails, the centroid is used and the plot title says so |
| window ± | Half-width of the centroid / Gaussian window round the peak (default 6 px) |
| Plot click / px box | Put M3 where you want it (also in the inset). Turn off the plot's zoom and pan before clicking |
| Auto | Use the position found on the averaged frames. With the frames, method and window from **Parameters…** this is the automatic calibration; with others it counts as set by hand |

A split M3 (two sub-peaks a few px apart) gets one wide Gaussian through the middle of the pair, which is where the trackers place it. The brightest pixel jumps between the sub-peaks.

The M3 profile is the kymograph's own column (the half of the meridian below the centre), so M3 is calibrated on the same radius scale the trackers use, and the tracked M3 reads 14.34 nm.

**Calibrant image** tab: the calibrant image of the chosen recording, with the fitted ring (red), the points it was fitted to (cyan) and your clicked points (yellow).

| Control | Meaning |
|---|---|
| Auto fit | Finds the beam centre and the first ring, then refines the ring on 180 rays from the centre, to a fraction of a pixel |
| Pick points, Fit points | Click at least 5 points on the first ring (right-click removes the last), then fit. Each point moves to the ring maximum along its ray, as in MuscleX. Use this if Auto fit picks the wrong ring |
| Apply to all | Give this calibrant result to every recording (one calibrant usually covers a whole session) |
| Display max | Upper display limit, as a percentile of the log intensities |

What you set here is saved as set by hand and is kept in later runs, whatever **Calibrate from** says. An M3 set by hand stops being used if you change the strip width.

The calibrant ring is broad, about 24 px FWHM for the first order, with a sharp outer peak and an inner shoulder. That shape suggests calibrant at slightly different distances from the detector. The fit follows the sharp peak, as MuscleX does.

### Background…

| Setting | Default | Meaning |
|---|---|---|
| Background | Convex hull | **Convex hull**: a line stretched under the profile. **Fit**: a smooth curve fitted to the profile |
| Component 2 (Fit only) | Lorentzian | Shape of the second part of the curve: Lorentzian, power law or stretched exponential |
| Oversubtraction penalty (Fit only) | 10 | Higher = the curve is kept more strictly below the data |
| Smoothing before estimating (px) | 10 | The background is found on a copy of the profile smoothed this much; 1 = off. It is then subtracted from the profile as smoothed by **Profile smoothing** (Parameters), by default the raw profile |
| Computed from | Each grouped projection | **Each grouped projection**: the background may change with time. **The averaged profile**: one background for the whole recording |

### Normalization…

Needs a finished run (the recordings in the viewer). It changes what the viewer shows (kymographs, peak heights, background), not the saved files. **OK** applies the settings shown (if they are not applied already) and closes; **Cancel** closes without changing anything. The kymograph titles show what was applied, e.g. `÷ I0 × 1.172`.

**Within sequence alignment.** Each recording's beamline log (`<run>/<run>.log`, one row per frame with the I0 and I1 counts) is found next to the images; **Browse…** picks another. With **Normalize by I0 incident intensity** on, each frame is multiplied by mean(I0) / I0 of that frame. Beside each recording: how much the frame-to-frame flicker of the kymograph column totals goes down (green) or up (red). With the box off, the text shows what it would do.

**Between sequence alignment.** One factor per recording, geometric mean 1:

| Align by | What is matched |
|---|---|
| None | nothing (default) |
| Least squares | the mean log level of the mean meridional (r 50–599 px) and equatorial (r 50–329 px) profiles, each half |
| Equatorial background, r 90–600 px | the background (hull or fit, as in **Background…**) under the mean equatorial profile, summed |
| Meridional background, r 90–600 px | the same on the meridian |

**Frames used** sets the frames the mean profiles average: `2-20` by default (the frames before the stimulus); empty = all frames except the dropped ones. Dropped frames are always left out. The panel lists the factors and the spread of the mean levels between recordings before and after. The first time, the equatorial strip is read from the images (`equator_w<W>_g1.npy` in the output folder).

### Parameters…

**Restore defaults** resets everything in this window, including the frames to exclude. Click **Save** to keep it.

**Frames to exclude** (one list per recording, both methods)

Type frames and ranges such as `0-1, 40-60`. Frames are **numbered from 0**. The list starts with the blank frames found; **Auto** goes back to them. An empty list you typed excludes nothing.

**Calibration (px → nm⁻¹)**

| Setting | Default | Meaning |
|---|---|---|
| Calibrate from | m3 | `m3`: M3 in the resting frames below. `calibrant`: a calibrant ring (falls back to M3, with a note in the log, if no calibrant is found) |
| M3 search from radius (px) | 250 | Look for M3 only beyond this radius |
| M3 spacing (nm) | 14.34 | Known d of M3 |
| M3: frames averaged (resting) | 1-5 | Frames whose mean profile is used, numbered from 0 |
| M3 position from | gaussian | `gaussian`, `centroid` or `max` (see **Calibration…**) |
| M3: centroid / Gaussian window ± (px) | 6 | Half-width of the window round the peak |
| Calibrant image or calibration.info | empty | Calibrant for every recording. Empty: each recording's MuscleX `settings/calibration.info` (searched in the qf folder, the recording folder and the folder above) |
| Calibrant ring spacing (nm) | 5.83803 | d of the calibrant's first ring (silver behenate). A `calibration.info` brings its own value |

**Kymograph**

| Setting | Default | Meaning |
|---|---|---|
| Meridional strip width (px) | 20 | Width of the strip summed in each image |
| Force figure: range from / to (px) | 0 / 1200 | Part of the kymograph drawn in the saved force figure |
| Force figure: display px per position row | 1.4 | Higher = taller force figure |

**Blank frames (automatic detection)**

| Setting | Default | Meaning |
|---|---|---|
| Blank if column sum < fraction of median | 0.05 | A frame weaker than this fraction of a typical frame is blank |
| Extra frames excluded either side | 1 | Also leave out this many frames before and after |

**U-Net detection**

| Setting | Default | Meaning |
|---|---|---|
| Score threshold (0-1) | 0.4 | How sure the network must be. Lower = more peaks, more false ones |
| Max step between linked peaks (px) | 10 | Largest jump allowed within a track |
| Missing frames a track may bridge | 10 | Longest gap within a track |
| Min detected frames of a track | 20 | Shorter tracks are dropped. Lower it for short recordings |

**Multiscale detection**

| Setting | Default | Meaning |
|---|---|---|
| Radius from / to (px) | 40 / 1400 | Where to look for peaks. *Also used by U-Net* |
| Profile smoothing (px) | 1 | Smooths the profile the background is subtracted from, along the radius; 1 = off, so peak positions, heights and widths are measured on the raw profile. *For U-Net it affects peak heights only* |
| Detection SNR floor | 1.0 | Anything weaker is never considered a peak |
| Noise window (px) | 51 | Size of the region used to measure the noise around each point |
| Noise percentile | 25 | Which part of the local variation is used to estimate the noise; a low value keeps peaks from counting as noise |
| Min peak separation (px) | 3 | Peaks closer than this count as one |

**Multiscale corridor** (how a peak is followed from long averages to single frames)

| Setting | Default | Meaning |
|---|---|---|
| SNR at the coarsest scale (anchors) | 3.0 | Strength needed in the average of the whole recording, where peaks are first found |
| SNR at the finest scale | 1.1 | Strength needed in single frames. Levels in between are graded between the two |
| Corridor half-width (px) | 4 | How far a peak may move from its starting position |
| Scale ratio | 2 | Step between averaging levels: 2 gives 1, 2, 4, 8, … frames (minimum 2) |
| Coverage that counts as resolved | 0.5 | `tracks.csv` uses the shortest averaging at which the peak is found in this fraction of frames |
| Seed anchors at expected peaks | yes | Also look at the expected peak positions, even if nothing shows in the overall average |

**Labelling** (both methods)

| Setting | Default | Meaning |
|---|---|---|
| Default tolerance (% of d) | 1.25 | Used where **Expected peaks…** has no value of its own |
| Min frames of a labelled track | 5 | Shorter tracks are not named |

**Gaussian peak fitting** (the viewer only; changes take effect at the next redraw)

| Setting | Default | Meaning |
|---|---|---|
| Fit together within (% of d) | 6.0 | Tracks whose median d are closer than this, also in a chain, are fitted together on one flat background (C21 and C22 are 3.6 % apart) |
| Window padding (% of d) | 3.0 | The fit window reaches this far beyond the outermost peaks of a group (at least 5 px) |
| Resting frames (for a fixed background or widths) | 2-20 | Frames (from 0) averaged to set the background, which is then the same in every frame. Excluded frames are skipped; if none is left, all frames are averaged. Not used when both settings below are per frame |
| Background curve (hull/fit) from | resting | resting: the curved background (hull or fit, as set in **Background…**) of the resting average is subtracted from every frame. per frame: each frame (or group, at the grouping scale) has its own |
| Flat background line from | resting | resting: each group's flat line is fitted once, to the resting average, and kept in every frame. per frame: it is fitted with the Gaussians in every frame (within 0 and Max flat background). A line fitted per frame can trade intensity with a wide Gaussian; Max FWHM and Max flat background limit that |
| Min FWHM (nm⁻¹, 0: none) | 0 | No fitted peak is narrower than this (never narrower than half a profile step) |
| Max FWHM (nm⁻¹, 0: none) | 0.004 | No fitted peak is wider than this (never wider than its fit window), so a peak cannot spread into the low, wide background under it. Well-fitted peaks are mostly 0.0004–0.002 nm⁻¹ wide (M11 up to ~0.003); a value at the bound marks a doubtful fit |
| Max flat background (× window median, 0: none) | 2.0 | The flat background line under each group of peaks is at most this many times the median of the profile (resting, or the frame's for a line per frame) in the group's fit window, so the line cannot rise into the peaks |
| Flat background fixed at 0 | off | On: no line is fitted under the peaks; the Gaussians stand on 0 (the curved background is still subtracted), and Max flat background and Flat background line from are not used |
| Widths fixed from resting frames: all clusters | off | On: each peak's width is fitted once, on the resting average (with its group, as for the flat line), and held at that value in every frame and at every grouping; only heights, centres and (if per frame) the flat line are fitted. A width change over time then shows up as a change of height and intensity. A group whose resting fit fails keeps free widths. When on, the three settings below are implied (greyed out) |
| Widths fixed from resting frames: M2 / M3 / M6 cluster | off | The same, but only for the group that holds the peak named M2, M3 or M6 (each has its own checkbox). The group is the whole chain within **Fit together within**, so at 6 % the M2 group also holds C22 and the M6 group can reach to M7 and beyond; lower that setting to fix fewer peaks. Does nothing in a recording where no track is named so |
| One shared width per cluster, fitted per frame: all clusters | on | On: the peaks of each group share one width, fitted again in every frame (each group has its own). Fewer parameters, so overlapping peaks are steadier, but a peak that is really wider or narrower than its neighbours biases their intensities. With a width fixed from resting frames (above) for the same group, the shared width is fitted once, on the resting average, and held in every frame: one width per group, the same in all frames. When on, the three settings below are implied (greyed out) |
| One shared width per cluster, fitted per frame: M2 / M3 / M6 cluster | off | The same, only for the group holding the peak named M2, M3 or M6 (a group of one peak is unchanged) |

## The plots

From top to bottom: force and length, kymographs, peak positions, peak heights, Gaussian peak fitting, background. Click a section's title to collapse a section. Each recording has its own colour. Beside the positions, heights and background are **projections** (right hand side): the intensity profile at the selected time. The dotted line on a multiscale projection is the strength a peak needs.

Time starts at the trigger (or at the first frame without a `.ddf`). The frame time is read from the `*_master.h5` file next to the image folder; without one, **5 ms is assumed**.

| Control | Meaning |
|---|---|
| time | Moves all plots to that time. `<` `>` step one group, `<<` `>>` two. Each slider lies under the time axes, which line up in all plots |
| Peaks | Show only these, e.g. `M3, Tn`. The start of a name is enough; M1 does not include M10. Capitals matter. Repeated, with **Show unmatched tracks**, at the top right of the tracks and heights sections |
| Grouping scale | Frames averaged in the kymographs, projections and background. With multiscale it also selects which tracks are shown; U-Net tracks stay per frame. The same setting is repeated at the top right of the positions, heights and background sections. The last choice is remembered for the next session |
| Show unmatched tracks | U-Net: show the peaks without a name (X1, X2, …, dashed) |
| Kymograph intensity | Scale (log or counts) and contrast: **min** is white, **max** is black. **Auto** resets |
| Range | Part of the d (nm) or px axis to show. **Apply range** sets it, **Show whole** resets |
| projections x | Scale (linear by default, or log) and limits of the projections. **Apply** sets, **Auto** fits |
| Smooth peak heights | Smooths the height lines over time; default 10 frames, 1 = off |
| Smooth background | Same, for the background lines |
| Show (Gaussian peak fitting) | Integrated intensity, width (FWHM) or height of the fitted peaks over time |
| Smooth fitted values | Smooths the fitted lines over time; default 10 frames, 1 = off |
| Time panel y (Gaussian peak fitting) | Scale (auto: log for intensity and height, linear for width) and limits of the left panel, e.g. to hide a failed fit's extreme values. **Apply** sets, **Auto** fits again; changing the scale or what is shown fits again too |

**Gaussian peak fitting: integrated intensity, width, height.** Every tracked peak in each frame (at the grouping scale) is fitted with a Gaussian on a flat background line, parallel to the projection axis (vertical in the projections), kept at or above 0 (the profile is already background-subtracted) and at most **Max flat background** × the median of the profile in the fit window. By default the background is **fixed for the whole sequence**, so a change in the background does not change the fitted values: it is found once, on the average of the resting frames (default 2-20). That average gives the curved background (hull or fit, as set in **Background…**), which is subtracted from every frame, and, for each group of peaks, the flat line under them. Either part can instead be fitted to each frame (**Background curve from**, **Flat background line from** in **Parameters…**); a background change then goes into the background, not into the peaks. The title of the time panel says which is in use. Groups and fit windows are set from each track's median position; tracks within 6 % of each other in d share one line and are fitted together. In each frame only the Gaussians of the peaks found there are fitted. Width is the FWHM in nm⁻¹; integrated intensity is the area of the Gaussian in I·nm⁻¹; height is measured from the line. The projections show each fit: the line dashed, the sum of the Gaussians dark, each Gaussian faint. The measured value is marked: a horizontal bar (height), a vertical bar at half height (width) or a filled area (integrated intensity). Fitting takes a few seconds per recording the first time a grouping is shown; it is not repeated after that.

Smoothing changes the plotted lines only, not the saved data. The **Background intensity** section has its own range (default 3–80 nm), which also sets where the background area is measured.

## Saved files

`<W>` is the strip width.

| File | Content |
|---|---|
| `calibration.json`, `calibration_projection.png` | Calibration (`method`: `m3` or `calibrant`; for M3 also the frames and method used). The picture shows the averaged M3 profile; it is not updated when M3 is set by hand |
| `meridian_w<W>_g1.npy`, `.json`, `_log.png` | Kymograph: data, details, picture |
| `meridian_w<W>_g1_force.png`, `.json`, `_events.csv`, `_traces.csv` | With a `.ddf`: figure, its settings, event times, force and length per sample |
| `multiscale_w<W>/` or `unet_w<W>/` | `tracks.csv` (peak positions and heights), `labels.csv` (names), `run.json` (settings used), `.npz` (data for the plots) |
| `<tracker>_w<W>/gaussian_fits_s<s>.csv` | Gaussian fits at grouping `s`, one row per peak and frame: d, height, FWHM, area, the fixed background line (`bg_slope` always 0; `bg_line_fitted` = 0 where the resting fit failed and the line is at the mean of the window's ends), fit window, `fwhm_fixed` (1: the width is held at its resting fit), `fwhm_tied` (1: one width shared by the group, fitted per frame, or at rest when `fwhm_fixed` is 1 too). Written by the viewer; uses the current normalization |
| `excluded_frames.json` | Frames to exclude, if you edited the list |
| `equator_w<W>_g1.npy`, `.json` | Equatorial strip per frame, for **Normalization…** |

## If something looks wrong

| Problem | Try |
|---|---|
| All d values are off, or few peaks are named | Check M3 in **Calibration…**, or compare it with the calibrant there |
| Right peak, wrong or no name | Edit d or the tolerance in **Expected peaks…** |
| Too few peaks | Lower the score threshold (U-Net) or the SNR values (multiscale) |
| Too many false peaks | Raise them |
| A track breaks or is lost | Raise the max step or missing frames (U-Net), or the corridor half-width (multiscale) |
| Force and images do not line up | Check the `.ddf` and that the `*_master.h5` file is there |

## CLI commands

Run these from the project folder after `pip install -e .`. Add `--help` to any script except the GUI to see its options. Each step also has a command: `meridional-calibrate`, `meridional-calibrate-ring`, `meridional-kymograph`, `meridional-force`, `meridional-multiscale` and `meridional-unet`.

**Install and start the app**

```sh
pip install -e .
meridional-gui            # or: python -m meridional
```

**Run the steps one by one** (replace the example paths)

```sh
# 1. Calibrate on M3 in frames 1-5 (Gaussian centre)
python -m meridional.calibrate_m3 qf_results --frames 1-5 --method gaussian -o cal.json --debug

#    or from a calibrant image (or a MuscleX calibration.info)
python -m meridional.calibrate_ring WT4_CalibrationTrue_0067_master.h5 -o cal.json --debug

# 2. Build the kymograph
python -m meridional.kymograph qf_results --width 20 --calibration cal.json --out-dir qf_results/kymo

# 3. Add force and length (optional)
python -m meridional.kymo_force qf_results/kymo/meridian_w20_g1.npy LoActive1.ddf --pos-range 0 1200 --stretch 1.4

# 4. Find the peaks: use any one
python -m meridional.multiscale qf_results/kymo/meridian_w20_g1.npy --peaks config/expected_peaks.csv --params config/parameters.json
python -m meridional.unet qf_results/kymo/meridian_w20_g1.npy --peaks config/expected_peaks.csv --params config/parameters.json
```

| Script | Option | Meaning |
|---|---|---|
| `calibrate_m3.py` | `--gap` | Strip width in px (default 20; use the same as `--width`) |
| | `--rmin` | Look for M3 beyond this radius (default 250) |
| | `--frames` | With a qf folder instead of one image: frames to average (default 1-5) |
| | `--method` | `gaussian`, `centroid` or `max` (default: `gaussian` for a folder, `max` for one image) |
| | `--window` | Half-width of the centroid / Gaussian window (default 6 px) |
| | `-o` | Output file (default `<image>_calibration.json`) |
| | `--debug` | Also save a picture |
| `calibrate_ring.py` | `--d` | Calibrant ring d-spacing in nm (default 5.83803, silver behenate) |
| | `--points X,Y …` | At least 5 points on the first ring, instead of the automatic search |
| | `-o` | Output file (default: only printed) |
| | `--debug` | Also save a picture of the fit |
| `kymograph.py` | `--width` | Strip width in px (default 20) |
| | `--calibration` | File from step 1. Needed for d values and peak names |
| | `--out-dir` | Output folder (default `<qf folder>/kymo`) |
| `kymo_force.py` | `--pos-range LO HI` | Part of the kymograph to draw, in px (default 0 1200) |
| | `--stretch` | Figure height (default 1.4) |
| | `--frame-time` | Seconds per frame (default: from `*_master.h5`, else 0.005) |
| `multiscale.py`, `unet.py` | `--peaks` | Expected peaks file. Without it nothing is named |
| | `--params` | Parameters file. Without it the defaults are used |
| | `--exclude` | Frames to leave out, e.g. `"0-1, 40-60"` (default: blank frames). A list edited in the app is not read here |
| | `--out-dir` | Output folder (default: next to the kymograph) |

**Run the tests**

```sh
python -m unittest discover tests -v
python tests/test_outputs.py --update   # accept the current results as the new reference
```
