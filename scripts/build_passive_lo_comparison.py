"""Build the M2/M3 comparison workbook for the passive Lo recordings.

Copies "EDL SOL Active Passive equators M2 M3.xlsx" (all sheets, formulas kept) and adds:

  comparison         one row per Excel time point of each matched recording, with the Excel's
                     M2/M3 columns beside this module's values for every M2*/M3* peak
  module_all_frames  every frame of every processed recording, one row per frame and peak
  recordings         which folder went to which Excel recording, and which tracker output was read
  README             the assumptions (frame <-> time mapping, units, sources)

Values come from <recording>/qf_results/kymo/<tracker>_w20/gaussian_fits_s1.csv (position, height,
FWHM, area) when it exists; otherwise from the tracker's .npz (position and track height only, no
area).  Rerun after re-tracking / re-fitting:

    python scripts/build_passive_lo_comparison.py
    python scripts/build_passive_lo_comparison.py --tracker unet   # only read U-Net outputs
"""
import argparse
import csv
import datetime
import glob
import os
import re

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_XLSX = os.path.join(HERE, "EDL SOL Active Passive equators M2 M3.xlsx")
OUT_XLSX = os.path.join(HERE, "EDL SOL Passive Lo M2 M3 comparison.xlsx")
ROOTS = ["/home/irina/data/2026_09_22_Hessel/EDL_Lo/Passive/structure",
         "/home/irina/data/2026_09_22_Hessel/SOL_Lo/Passive/structure"]
TRACKERS = ["unet", "multiscale", "maxflow"]
WIDTH = 20
FRAME_S = 0.005          # detector frame period
RAMP_FRAME_DEFAULT = 20  # every recording so far: ramp starts at 0.100 s = frame 20
POSTRAMP_FRAME = 60      # beam-off gap is frames 41-59: postramp = first kept frame from here; see README

# folder -> (Excel filename or None, note).  "check" notes are the matches that need a look.
RECORDING_MAP = {
    "RigA_WT9EDL_LoPassive1_0039": ("WT9_EDL_RigA_100Lo_Passive", ""),
    "RigB_WT9EDL_LoPassive2_0045": ("WT9_EDL_RigB_100Lo_Passive", ""),
    "WT10_RigA_Lopassive2_0058": ("WT10_EDL_RigA_100Lo_Passive", ""),
    "WT11EDL11ALoPassive1_0197": ("WT11_EDL_RigA_100Lo_Passive", ""),
    "WTEDL11A2LoPassive1_0205": ("WT11_EDL_RigA2_100Lo_Passive", ""),
    "WTEDL12BLoPassive1_0219": ("WT12_EDL_RigB_100Lo_Passive", ""),
    "WT8_RigB_LoPassive2_0012": ("WT8_EDL_RigB_100Lo_Passive", ""),
    "WT7_RigB_LoPassive1_0011": ("WT7_EDL_RigA_100Lo_Passive",
                                 "check: folder says Rig B, the Excel has only WT7 EDL Rig A at 100 Lo passive"),
    "WT4_RigA_LoPassive1_0070": (None, "no match: the Excel has no WT4 EDL (only WT4_Soleus_RigA_100Lo_Passive); "
                                       "recorded Day1/WTMouse4"),
    "WT4_RigA_LoPassive2_0071": (None, "no match: the Excel has no WT4 EDL (only WT4_Soleus_RigA_100Lo_Passive); "
                                       "recorded Day1/WTMouse4"),
    "RigB_LoPassive1_0025": ("WT2_Soleus_RigB_100Lo_Passive", "mouse from the .log (Day1/WTMouse2) and W2_RigB .ddf"),
    "W7_Sol2_RigA_LoPassive1_0284": ("WT7_Soleus2_RigA_100Lo_Passive", ""),
    "WT5_RigA_LoPassive1_0193": ("WT5_Soleus_RigA_100Lo_Passive", ""),
    "WT5_RigB_LoPassive1_0208": ("WT5_Soleus_RigB_100Lo_Passive",
                                 "check: two runs (Passive1 0208, Passive2 0209) for one Excel recording"),
    "WT5_RigB_LoPassive2_0209": ("WT5_Soleus_RigB_100Lo_Passive",
                                 "check: two runs (Passive1 0208, Passive2 0209) for one Excel recording"),
    "WT6_RigA_LoPassive1_0223": ("WT6_Soleus_RigA_100Lo_Passive",
                                 "check: two runs (Passive1 0223, Passive2 0224) for one Excel recording"),
    "WT6_RigA_LoPassive2_0224": ("WT6_Soleus_RigA_100Lo_Passive",
                                 "check: two runs (Passive1 0223, Passive2 0224) for one Excel recording"),
}

EXCEL_ID_COLS = ["filename", "prep", "length", "treatment", "muscle", "activation", "length2", "time",
                 "muscle ID", "time 2"]
QUANTITIES = [("d_nm", "d (nm)"), ("height", "height"), ("area", "area"), ("sigma_q", "sigma (nm-1)"),
              ("fwhm_q", "FWHM (nm-1)")]


def is_m2_m3(name):
    return bool(re.match(r"M[23](?![0-9])", name or ""))


def peak_sort_key(name):
    """M2 before M3; the main peak first, then the satellites by name."""
    return (name[:2], name not in ("M2", "M3"), name)


def ramp_frame(kymo):
    path = os.path.join(kymo, f"meridian_w{WIDTH}_g1_events.csv")
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                if row["event"] == "Ramp Length Out start":
                    return int(round(float(row["frame_exact"]))), "events.csv"
    return RAMP_FRAME_DEFAULT, "default (no events.csv)"


def excel_frame(time_ms, ramp, frames=()):
    """Frame of an Excel time point: 'preramp' (0) = the frame before the ramp; t ms = the frame
    ending t ms after the ramp starts; 'postramp' (150) = first frame after the beam-off gap that the
    tracker kept (frame 60 is usually dropped with the dark frames)."""
    if time_ms == 0:
        return ramp - 1
    if time_ms == 150:
        return min((f for f in frames if f >= POSTRAMP_FRAME), default=POSTRAMP_FRAME)
    return ramp + int(round(time_ms / 5)) - 1


def read_gauss(path):
    """frame -> name -> values, from gaussian_fits_s1.csv."""
    with open(path) as f:
        text = f.read().splitlines()
    header = [ln.lstrip("# ") for ln in text if ln.startswith("#")]
    out = {}
    for row in csv.DictReader(ln for ln in text if not ln.startswith("#")):
        if not row.get("name") or row.get("ok") not in ("1", "True", "true"):
            continue
        fwhm = float(row["fwhm_q"])
        out.setdefault(int(row["frame"]), {})[row["name"]] = dict(
            d_nm=float(row["d_nm"]), q=float(row["q"]), height=float(row["height"]), fwhm_q=fwhm,
            sigma_q=fwhm / (2 * np.sqrt(2 * np.log(2))), area=float(row["area"]))
    return out, " | ".join(header)


def read_npz(track_dir, tracker):
    """frame -> name -> values (position and track height only), scale 0 of the tracker's .npz."""
    run_inv = None
    run_path = os.path.join(track_dir, "run.json")
    if os.path.exists(run_path):
        import json
        with open(run_path) as f:
            run_inv = json.load(f).get("inv_nm_per_pixel")
    with open(os.path.join(track_dir, "labels.csv")) as f:
        labels = {int(r["anchor"]): r["label"] for r in csv.DictReader(f)}
    with np.load(os.path.join(track_dir, f"{tracker}.npz")) as data:
        frames, r, height = data["frames"], data["r"][0], data["height"][0]
    out = {}
    for a, name in labels.items():
        if a >= r.shape[0]:
            continue
        for j, fr in enumerate(frames):
            if np.isfinite(r[a, j]) and r[a, j] > 0:
                q = r[a, j] * run_inv
                out.setdefault(int(fr), {})[name] = dict(d_nm=1 / q, q=q, height=float(height[a, j]),
                                                         fwhm_q=None, sigma_q=None, area=None)
    return out, f"{tracker}.npz scale 0 (no Gaussian fit: no area/width)"


def load_module(folder, trackers):
    kymo = os.path.join(folder, "qf_results", "kymo")
    info = dict(kymo=kymo, tracker="", source="", has_area=False, note="")
    for tracker in trackers:  # a Gaussian fit first
        path = os.path.join(kymo, f"{tracker}_w{WIDTH}", "gaussian_fits_s1.csv")
        if os.path.exists(path):
            data, header = read_gauss(path)
            info.update(tracker=tracker, source=path, has_area=True, note=header,
                        modified=datetime.datetime.fromtimestamp(os.path.getmtime(path)))
            return data, info
    for tracker in trackers:  # else the tracks
        d = os.path.join(kymo, f"{tracker}_w{WIDTH}")
        if os.path.exists(os.path.join(d, f"{tracker}.npz")) and os.path.exists(os.path.join(d, "labels.csv")):
            data, note = read_npz(d, tracker)
            path = os.path.join(d, f"{tracker}.npz")
            info.update(tracker=tracker, source=path, note=note,
                        modified=datetime.datetime.fromtimestamp(os.path.getmtime(path)))
            return data, info
    info["note"] = "not tracked yet"
    return {}, info


def find_recordings():
    out = []
    for root in ROOTS:
        for d in sorted(glob.glob(os.path.join(root, "*"))):
            if os.path.isdir(os.path.join(d, "qf_results", "kymo")):
                out.append(d)
    return out


def style_header(ws, row=1, fill="DDEBF7"):
    for c in ws[row]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor=fill)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = ws.cell(row=row + 1, column=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracker", choices=TRACKERS, help="read only this tracker (default: first found of "
                                                        + ", ".join(TRACKERS) + ")")
    ap.add_argument("-o", "--out", default=OUT_XLSX)
    args = ap.parse_args()
    trackers = [args.tracker] if args.tracker else TRACKERS

    wb = openpyxl.load_workbook(SOURCE_XLSX)
    src = wb.worksheets[0]
    head = [c.value for c in src[1]]
    excel = {}
    for row in src.iter_rows(min_row=2, values_only=True):
        if row[0] is not None:
            excel.setdefault(row[0], []).append(dict(zip(head, row)))
    excel_m = [h for h in head if h and re.match(r"M[23][ _]", str(h))]

    recs, peaks_seen = [], set()
    for folder in find_recordings():
        name = os.path.basename(folder)
        xname, match_note = RECORDING_MAP.get(name, (None, "not in RECORDING_MAP: add it"))
        data, info = load_module(folder, trackers)
        ramp, ramp_src = ramp_frame(info["kymo"])
        names = {n for fr in data.values() for n in fr if is_m2_m3(n)}
        peaks_seen |= names
        recs.append(dict(name=name, folder=folder, muscle="EDL" if "/EDL_Lo/" in folder else "Soleus",
                         excel=xname, match_note=match_note, data=data, info=info, ramp=ramp, ramp_src=ramp_src,
                         names=names, in_excel=bool(xname and xname in excel)))
    peaks = sorted(peaks_seen, key=peak_sort_key)

    # --- comparison: Excel time points x module values
    ws = wb.create_sheet("comparison")
    mod_cols = [f"{p} {lab}" for p in peaks for _, lab in QUANTITIES]
    ws.append(["module recording", "match note", "tracker", "has area", "frame", "frame time (s)"]
              + EXCEL_ID_COLS + excel_m + mod_cols)
    n_excel_cols = 6 + len(EXCEL_ID_COLS) + len(excel_m)
    for rec in recs:
        rows = excel.get(rec["excel"]) if rec["in_excel"] else None
        if rows is None:  # no Excel recording: still give the 22 time points
            rows = [dict(zip(EXCEL_ID_COLS, [rec["excel"] or "", "", "100", "", rec["muscle"], "passive", "2L0", t,
                                             "", "preramp" if t == 0 else "postramp" if t == 150 else f"{t:02d} ms"]))
                    for t in [0] + list(range(5, 105, 5)) + [150]]
        for xr in rows:
            fr = excel_frame(int(xr["time"]), rec["ramp"], rec["data"])
            vals = rec["data"].get(fr, {})
            line = [rec["name"], rec["match_note"], rec["info"]["tracker"], "yes" if rec["info"]["has_area"] else "no",
                    fr, round(fr * FRAME_S, 4)]
            line += [xr.get(c) for c in EXCEL_ID_COLS] + [xr.get(c) for c in excel_m]
            for p in peaks:
                v = vals.get(p)
                line += [(v or {}).get(k) for k, _ in QUANTITIES]
            ws.append(line)
    style_header(ws)
    for i in range(1, ws.max_column + 1):
        ws.column_dimensions[get_column_letter(i)].width = 13
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 24
    for c in ws[1][n_excel_cols:]:
        c.fill = PatternFill("solid", fgColor="E2EFDA")  # module columns green, Excel blue
    ws.auto_filter.ref = ws.dimensions

    # --- module_all_frames: long format
    wl = wb.create_sheet("module_all_frames")
    wl.append(["module recording", "Excel filename", "muscle", "tracker", "frame", "frame time (s)",
               "ms after ramp start (frame end)", "Excel time point", "peak", "d (nm)", "q (nm-1)", "height",
               "area", "sigma (nm-1)", "FWHM (nm-1)"])
    for rec in recs:
        back = {excel_frame(t, rec["ramp"], rec["data"]): t for t in [0] + list(range(5, 105, 5)) + [150]}
        for fr in sorted(rec["data"]):
            for p in sorted((n for n in rec["data"][fr] if is_m2_m3(n)), key=peak_sort_key):
                v = rec["data"][fr][p]
                wl.append([rec["name"], rec["excel"], rec["muscle"], rec["info"]["tracker"], fr, round(fr * FRAME_S, 4),
                           round((fr + 1 - rec["ramp"]) * FRAME_S * 1000, 1), back.get(fr), p, v["d_nm"], v["q"],
                           v["height"], v["area"], v["sigma_q"], v["fwhm_q"]])
    style_header(wl)
    wl.auto_filter.ref = wl.dimensions
    for i, w in enumerate([30, 30, 9, 11, 7, 10, 12, 10, 14, 10, 11, 12, 12, 12, 12], 1):
        wl.column_dimensions[get_column_letter(i)].width = w

    # --- recordings
    wr = wb.create_sheet("recordings")
    wr.append(["module recording", "muscle", "Excel filename", "in Excel", "match note", "tracker read",
               "has area (Gaussian fit)", "M2/M3 peaks found", "ramp start frame", "ramp frame from",
               "source file", "source modified", "source notes", "folder"])
    for rec in recs:
        i = rec["info"]
        wr.append([rec["name"], rec["muscle"], rec["excel"], "yes" if rec["in_excel"] else "no", rec["match_note"],
                   i["tracker"] or "-", "yes" if i["has_area"] else "no",
                   ", ".join(sorted(rec["names"], key=peak_sort_key)) or "-", rec["ramp"], rec["ramp_src"],
                   i["source"], i.get("modified"), i["note"], rec["folder"]])
    style_header(wr)
    for i, w in enumerate([30, 8, 32, 8, 50, 11, 12, 40, 9, 16, 60, 18, 60, 60], 1):
        wr.column_dimensions[get_column_letter(i)].width = w

    # --- README
    wd = wb.create_sheet("README", 0)
    notes = [
        ("M2/M3 comparison: passive, 100 % Lo", True),
        (f"Built {datetime.datetime.now():%Y-%m-%d %H:%M} by scripts/build_passive_lo_comparison.py "
         "(rerun it after re-tracking; it rewrites this file).", False),
        ("", False),
        ("Sheets", True),
        ("comparison: one row per Excel time point of each processed recording. Blue columns: identifiers and the "
         "Excel's M2/M3 columns as they were; green columns: this module's values for every M2*/M3* peak found.", False),
        ("module_all_frames: every frame and M2*/M3* peak of each processed recording (long format, for plotting).", False),
        ("recordings: folder -> Excel recording, which tracker output was read, its date.", False),
        (f"{src.title}: the original sheet, unchanged.", False),
        ("", False),
        ("Sources", True),
        (f"Folders: {'; '.join(ROOTS)}", False),
        (f"Per recording, the first found of qf_results/kymo/<tracker>_w{WIDTH}/gaussian_fits_s1.csv for tracker in "
         f"{', '.join(trackers)}: position, height, FWHM and area from the Gaussian fits (grouping 1).", False),
        ("If no Gaussian fit exists: the tracker's .npz (scale 0) and labels.csv: position and track height only "
         "(height is the kymograph's peak height, not a Gaussian amplitude); area and width blank.", False),
        ("Peaks are the labels from config/expected_peaks.csv whose name starts with M2 or M3 (M2, M2-L-21, M3, "
         "M3-H-14.55, ...). Only fits with ok = 1 are kept.", False),
        ("", False),
        ("Frame <-> Excel time mapping (assumption: please check)", True),
        ("Frames are 5 ms. The ramp starts at 0.100 s = frame 20 (frame_exact of 'Ramp Length Out start' in "
         "meridian_w20_g1_events.csv; 20 in every recording here), lasts 50 ms (frames 20-29).", False),
        ("Excel 'preramp' (time 0) -> frame (ramp - 1) = 19.", False),
        ("Excel t = 5 ... 100 ms -> frame ramp + t/5 - 1, the frame ending t ms after the ramp starts "
         "(5 ms -> 20, 100 ms -> 39). The Excel's equator d10 falls over the first ~50 ms and then levels off, "
         "consistent with t counted from the ramp start.", False),
        (f"Excel 'postramp' (time 150) -> frame {POSTRAMP_FRAME}: 150 ms after the ramp start (frame 49) is inside the "
         f"beam-off gap (frames 41-59), so the first frame from {POSTRAMP_FRAME} on that the tracker kept is used "
         f"(usually 61, ~210 ms after the ramp start; frame 60 is dropped with the dark frames). "
         f"The 'frame' column shows the frame used for every row.", False),
        ("Change excel_frame() / POSTRAMP_FRAME in the script if the Excel was made differently.", False),
        ("", False),
        ("Units", True),
        ("d in nm; sigma and FWHM in nm^-1 (sigma = FWHM / 2.355, comparable to the Excel's sigma columns); area in "
         "I nm^-1 (detector counts, normalised if the fit was made normalised: see 'source notes' in recordings). "
         "The Excel's areas are in its own count scale: compare ratios (e.g. to preramp), not absolute areas.", False),
        ("", False),
        ("Recording matches to check", True),
    ]
    for rec in recs:
        if rec["match_note"]:
            notes.append((f"{rec['name']}: {rec['match_note']}", False))
    missing = [r["name"] for r in recs if not r["info"]["has_area"]]
    notes += [("", False), ("Recordings without a Gaussian fit yet (no area)", True), (", ".join(missing) or "none", False)]
    for text, bold in notes:
        wd.append([text])
        wd.cell(row=wd.max_row, column=1).font = Font(bold=bold, size=13 if bold else 11)
        wd.cell(row=wd.max_row, column=1).alignment = Alignment(wrap_text=True, vertical="top")
    wd.column_dimensions["A"].width = 140

    wb.save(args.out)
    print(f"wrote {args.out}")
    for rec in recs:
        i = rec["info"]
        print(f"  {rec['name']:32s} -> {str(rec['excel']):34s} {i['tracker'] or '-':10s} "
              f"area={'yes' if i['has_area'] else 'no ':3s} peaks={','.join(sorted(rec['names'], key=peak_sort_key))}")


if __name__ == "__main__":
    main()
