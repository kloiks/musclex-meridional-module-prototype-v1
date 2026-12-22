# musclex-meridional-module-prototype-v1

Meridional kymographs and peak tracking for quadrant-folded X-ray image folders, optionally aligned with force/length from an Aurora DMC `.ddf`.

See [USER_GUIDE.md](USER_GUIDE.md) for step-by-step use, every option and troubleshooting.

## Install and run

```sh
pip install -e .
meridional-gui            # or: python -m meridional
```

## What it does

- **Calibration**: converts radius in px to d-spacing in nm, from M3 or from a calibrant ring (silver behenate image or MuscleX `calibration.info`)
- **Kymograph**: one meridional profile per frame
- **Force alignment** (optional): reads a `.ddf` and lines frame 0 up with the first trigger
- **Peak tracking**, three methods:
  - **Multiscale**: averages frames to find weak peaks, then follows them to single frames
  - **U-Net**: a neural network (`models/new_w61.pt`, needs PyTorch, uses a GPU if available) finds peaks in single frames
  - **MaxFlow**: multiscale first, then single-frame peaks linked by a global min-cost flow
- **Peak names**: tracks are named after `config/expected_peaks.csv`; unmatched ones become X1, X2, …
- **Normalization** (viewer only, files unchanged): corrects frame-to-frame flicker with I0 from the beamline log and scales recordings against each other
- **Caching**: a step reruns only when its inputs or settings change

## Using the GUI

- Pick 1–3 `qf_results` folders, each with an optional `.ddf` and output folder (default `<qf folder>/kymo`)
- Choose a detector next to **Process patterns using** (default U-Net) and click **Process**
- Settings, stored in `config/`:
  - **Expected peaks…**: peak names and d-spacings
  - **Parameters…**: strip width, tracker settings, frames to exclude
  - **Calibration…**: per recording, M3 or calibrant (auto fit or clicked points), with the two compared
- Viewer: grouping scale, smoothing, background section, unmatched tracks on/off

## Outputs (per folder)

- `calibration.json`: calibration (M3 or calibrant)
- `meridian_w<W>_g1.npy/.json`: kymograph
- `meridian_w<W>_g1_force.png`, `_events.csv`, `_traces.csv`: force (only with a `.ddf`)
- `multiscale_w<W>/`, `unet_w<W>/`, `maxflow_w<W>/`: `tracks.csv`, `labels.csv`, `run.json`

## Command line

Each step also runs on its own (`--help` lists the options):

```sh
python -m meridional.calibrate_m3 qf_results --frames 1-5 --method gaussian -o cal.json
python -m meridional.calibrate_ring AgBe_master.h5 -o cal.json --debug   # or from a calibrant
python -m meridional.kymograph qf_results --width 20 --calibration cal.json
python -m meridional.kymo_force qf_results/kymo/meridian_w20_g1.npy run.ddf
python -m meridional.multiscale qf_results/kymo/meridian_w20_g1.npy --peaks config/expected_peaks.csv
python -m meridional.unet       qf_results/kymo/meridian_w20_g1.npy --peaks config/expected_peaks.csv
python -m meridional.maxflow    qf_results/kymo/meridian_w20_g1.npy --peaks config/expected_peaks.csv
```

## Tests

Two recordings are compared against `tests/reference/` (U-Net files only on a GPU):

```sh
python -m unittest discover tests -v
python tests/test_outputs.py --update   # accept current outputs as the new reference
```

## Project layout

- `src/meridional/`: all code
  - `kymo_gui.py`, `dialogs.py`, `viewer.py`, `controls.py`, `plots.py`, `recording.py`: GUI
  - `calibrate_m3.py`, `calibrate_ring.py`, `kymograph.py`: calibration (M3, calibrant) and kymographs
  - `ddf.py`, `kymo_force.py`: force data
  - `multiscale.py`, `unet.py`, `maxflow.py`, `tracking.py`: trackers
  - `normalization.py`, `background.py`, `labels.py`, `frames.py`, `cache.py`, `params.py`: shared helpers
- `config/`: expected peaks and parameters (the app edits these)
- `models/`: U-Net weights
- `tests/`: tests and reference outputs
- `scripts/`: one-off helpers
