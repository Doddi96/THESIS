r"""
Repeatability study, Ø30 mm cylinder on the centreline (the design case):
OPEN (reference), ENCLOSED (optimized) and BASELINE (the optimizer's start design),
5 runs each, plus a stage stroke with no contact geometry (force noise).  Videos in
MP4/CYL_30_Comparison, DAQ files in CSV/CYL_30_Comparison; the sync is the main
study's (stage part tracked in the video, piecewise time map of the LabVIEW log).

Uses THESIS_fre_test_analysis.py (hole tracking, board / camera pose, the residual
definitions), so the numbers are comparable with the main study.

Comparisons (contact slope + apex, as in the main study):
  ENCLOSED_i vs OPEN_j and BASELINE_i vs OPEN_j  : all 25 cross pairs each
  same finger, run vs run (10 pairs per finger)  : the measurement / repeat noise floor

Run:
  python THESIS_fre_repeat_study.py track MP4/CYL_30_Comparison/OPEN_1.mp4   # one video -> cache
  python THESIS_fre_repeat_study.py run [--video]                             # everything else
Out: results/repeat_CYL_30/
"""
import os
import sys
import json
import pickle
import time
import itertools

import numpy as np
import pandas as pd
import cv2
from scipy.signal import savgol_filter

import THESIS_fre_test_analysis as fa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# Settings
# =============================================================================
HERE = os.path.dirname(os.path.abspath(__file__))
VID_DIR = os.path.join(HERE, "MP4", "CYL_30_Comparison")
DAQ_DIR = os.path.join(HERE, "CSV", "CYL_30_Comparison")
NOISE_DAQ = os.path.join(DAQ_DIR, "NO_GEOMETRY_NOISE_TEST.csv")   # stage stroke, nothing touching
OUT = os.path.join(HERE, "results", "repeat_CYL_30")
CACHE = os.path.join(OUT, "cache")
FINGERS = ("OPEN", "ENCLOSED", "BASELINE")
N_RUNS = 5
REF = "OPEN"
CALIB = None                      # None = fa.CALIB_FILE (camera_calib.json)

# stage track scale check (stage_scale).  Main study (18 DAQ-synced tests): 9.104-9.153
# px/mm, median 9.12, camera -> board 318.2-319.3 mm.  With STAGE_SCALE_FROM_HOLDS the
# scale is fitted to the protocol's hold levels instead, if the tracked holds match them.
STAGE_PX_PER_MM_MAIN = 9.12
STAGE_D_MAIN_MM = 318.8
NOMINAL_HOLDS_MM = (4.5, 10.5, 15.0)        # protocol holds below the maximum stroke
STAGE_SCALE_FROM_HOLDS = True
STAGE_SMOOTH_S = 0.2                        # Savitzky-Golay window of the stage track
HOLD_SPEED_MM_S = 0.08                      # slower than this for >= HOLD_MIN_S = a hold
HOLD_MIN_S = 0.4

COL = {"OPEN": fa.C_REF, "ENCLOSED": fa.C_OPT, "BASELINE": "#1baf7a"}
LABEL = {"OPEN": "Open (reference)", "ENCLOSED": "Enclosed (optimized)",
         "BASELINE": "Baseline (optimizer start)"}
BGR = {"OPEN": (214, 120, 42), "ENCLOSED": fa.ORANGE_BGR, "BASELINE": (122, 175, 27)}
UNDEF_BGR = (200, 200, 200)


def cache_path(name):
    return os.path.join(CACHE, name + ".pkl")


def names(finger=None):
    fs = FINGERS if finger is None else (finger,)
    return [f"{f}_{i}" for f in fs for i in range(1, N_RUNS + 1)]


# =============================================================================
# 1. Tracking (one process per video)
# =============================================================================

def cmd_track(video):
    """read_video (the expensive single pass over the frames) -> cache pickle."""
    os.makedirs(CACHE, exist_ok=True)
    name = os.path.splitext(os.path.basename(video))[0]
    t0 = time.time()
    print(f"{name}: reading {video}", flush=True)
    V = fa.read_video(video)
    with open(cache_path(name), "wb") as fh:
        pickle.dump(V, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"{name}: {len(V['t'])} frames, cached in {time.time() - t0:.0f} s", flush=True)


# =============================================================================
# 2. One test: holes in mm, stage -> indentation, phases
# =============================================================================

def _segments(mask):
    """[start, end) index runs where mask is True."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def stage_track(V):
    """Stage position [px] along x, relative to the start, sign = loading positive,
    bad matches interpolated; smoothed copy; hold segments."""
    st = V["stage_px"]
    s = st[:, 0].astype(float)
    bad = st[:, 2] < 0.5
    if bad.any():
        s[bad] = np.interp(np.nonzero(bad)[0], np.nonzero(~bad)[0], s[~bad])
    n0 = max(5, int(0.5 * V["fps"]))
    s = s - np.median(s[:n0])
    if s[np.argmax(np.abs(s))] < 0:
        s = -s
    win = max(5, int(STAGE_SMOOTH_S * V["fps"]) | 1)
    ss = savgol_filter(s, win, 2)
    return s, ss, int(bad.sum())


def hold_segments(t, s_mm, fps):
    v = np.gradient(savgol_filter(s_mm, max(5, int(0.3 * fps) | 1), 2), t)
    slow = np.abs(v) < HOLD_SPEED_MM_S
    return [(a, b) for a, b in _segments(slow) if t[b - 1] - t[a] >= HOLD_MIN_S]


def prepare(name, calib_path):
    """Steps 2-3 of fa.analyze_test plus the stage-based indentation.  Returns the
    result dict (same keys as results.npz of the main study where they exist)."""
    with open(cache_path(name), "rb") as fh:
        V = pickle.load(fh)
    calib = fa.load_calib(calib_path, V["size"])
    init = V["init"]
    p0 = init["p0"]
    ids0, px0 = init["board"]
    ppm = init["ppm"]
    keep0 = fa.outside(px0, fa.dot_boxes(p0, fa.BOARD_EXCLUDE_MARGIN_MM * ppm))
    m0 = fa.fit_mapper(ids0[keep0], px0[keep0], calib)
    sl = fa.assign_slopes(fa.px_to_mm(p0, m0, fa.GRID_TO_DOTS_MM))
    labels, poly = sl["labels"], sl["poly"]
    pos_px = V["pos_px"][:, sl["order"]]
    boxes = fa.dot_boxes(pos_px, fa.BOARD_EXCLUDE_MARGIN_MM * ppm)
    mappers, stable, n_fail = fa.board_mappers(V["boards"], boxes, calib)
    mappers, n_pose_out = fa.clean_mappers(mappers, p0[sl["order"]], fa.GRID_TO_DOTS_MM)
    D_eff = float(np.median([m["D"] for m in mappers]))
    gap = fa.GRID_TO_DOTS_MM
    pos_mm = fa.map_all(pos_px, mappers, gap)

    t = V["t"]
    fps = V["fps"]
    s_px, ss_px, n_bad = stage_track(V)
    return dict(V=V, name=name, labels=labels, poly=poly, pos_px=pos_px, pos_mm=pos_mm,
                mappers=mappers, gap=gap, D=D_eff, t=t, fps=fps, s_px=s_px, ss_px=ss_px,
                n_stage_bad=n_bad, n_pose_out=n_pose_out, n_fail=n_fail,
                stable=len(stable), fit_rms=float(np.median([m["fit_rms"] for m in mappers])),
                cam_motion_px=fa.camera_motion_px(V["boards"], set(stable)),
                hidden=float(np.isnan(pos_px[..., 0]).mean()))


def finish(P):
    """DAQ sync exactly as fa.analyze_test (stage tracked in the video, piecewise), then
    indentation, force and phases per frame; result dict r and a summary."""
    t, fps = P["t"], P["fps"]
    t_raw, disp_raw, force_raw, time_known = fa.load_daq(os.path.join(DAQ_DIR, P["name"] + ".csv"),
                                                         verbose=False)
    t_sec, sync = fa.sync_piecewise(t, P["V"]["stage_px"][:, 0], fps, t_raw, disp_raw)
    daq = fa.process_daq(t_sec, disp_raw, force_raw)
    k = fa.stiffness(daq)
    t_c, t_m, t_u = daq["t_contact"], daq["t"][daq["i_max"]], daq["t_unload"]
    delta = np.interp(t, daq["t"], daq["delta"])
    disp_f = np.interp(t, daq["t"], daq["disp"])
    force_f = np.interp(t, daq["t"], daq["force"])
    loading = (t >= t_c) & (t <= t_m)
    hold = (t > t_m) & (t < t_u)
    unloading = (t >= t_u) & (delta > 0)
    pre = t < t_c
    if not pre.any():
        pre = np.arange(len(t)) == 0
    i_max = int(np.searchsorted(t, t_m))
    i_unload = int(np.searchsorted(t, t_u))
    s = P["s_px"] / sync["stage_px_per_mm"]
    hold_lv = [float(np.median(daq["disp"][a:b])) for a, b in
               hold_segments(daq["t"], daq["disp"], 10.0)]
    pos_mm, pos_px = P["pos_mm"], P["pos_px"]
    ref = np.nanmedian(pos_mm[pre], axis=0)
    ref_px = np.nanmedian(pos_px[pre], axis=0)
    # --- noise measures --------------------------------------------------------
    still = pos_mm[pre] - ref
    static_um = np.sqrt(np.nanmean(np.sum(still ** 2, axis=2), axis=0)) * 1000   # per hole
    a, b = i_max, i_unload
    hold_u = pos_mm[a:b] - ref
    creep = (np.nanmedian(hold_u[-max(3, int(0.3 * fps)):], 0)
             - np.nanmedian(hold_u[:max(3, int(0.3 * fps))], 0))                   # (n, 2)
    r = dict(name=P["name"], t_video=t, t_daq=t, delta=delta, disp=disp_f, force=force_f,
             stage_raw_mm=s, loading=loading, hold=hold, unloading=unloading, pos_mm=pos_mm,
             pos_px=pos_px, ref_mm=ref, ref_px=ref_px, labels=list(P["labels"]),
             poly=np.asarray(P["poly"]), gap=P["gap"], fps=fps, size=np.array(P["V"]["size"]),
             tau=0.0, daq_t=daq["t"], daq_disp=daq["disp"], daq_delta=daq["delta"],
             daq_force=daq["force"], i_contact=daq["i_contact"], i_max=daq["i_max"],
             i_unload=daq["i_unload"], f_i_max=i_max, f_i_unload=i_unload,
             **fa.pack_mappers(P["mappers"]))
    summ = {"name": P["name"], "n_frames": int(len(t)), "fps": float(fps),
            "duration_s": float(t[-1] - t[0]), "camera_to_board_mm": P["D"],
            "board_fit_rms": P["fit_rms"], "stable_corners": P["stable"],
            "camera_motion_px": P["cam_motion_px"], "pose_outlier_frames": P["n_pose_out"],
            "hidden_fraction": P["hidden"], "stage_bad_matches": P["n_stage_bad"],
            "stage_px_per_mm": sync["stage_px_per_mm"], "max_indentation_mm": float(daq["delta"].max()),
            "hold_levels_mm": hold_lv, "hold_at_max_s": float(daq["hold_s"]),
            "speed_mm_s": sync["stage_speed_mm_s"],
            "sync_check_rms_um": sync["stage_check_rms_mm"] * 1000,
            "sync_check_frames": sync["unload_check_frames"],
            "force_rest_N": daq["force_rest_N"], "force_noise_N": daq["force_noise_N"],
            "force_onset_mm": daq["force_onset_mm"], **k,
            "static_jitter_um_median": float(np.nanmedian(static_um)),
            "static_jitter_um_max": float(np.nanmax(static_um)),
            "static_jitter_um_per_hole": dict(zip(P["labels"], np.round(static_um, 1).tolist())),
            "creep_at_max_hold_mm_rms_contact": float(np.sqrt(np.nanmean(np.sum(
                creep[fa.slope_groups(P["labels"])["contact"]] ** 2, axis=1)))),
            "still_frames": int(pre.sum())}
    return r, summ


def stage_scale(prep):
    """Check of the stage track scale [px/mm]: the main study's value (camera-distance
    corrected) or, if all runs show the protocol's holds, a fit of the hold levels to
    them.  Reported only; the analysis uses the scale of each run's DAQ sync."""
    D = np.median([P["D"] for P in prep.values()])
    k_main = STAGE_PX_PER_MM_MAIN * STAGE_D_MAIN_MM / D
    info = {"main_study_px_per_mm": STAGE_PX_PER_MM_MAIN, "camera_to_board_mm": float(D),
            "distance_corrected_px_per_mm": float(k_main)}
    lv_px, nom = [], []
    for P in prep.values():
        s = P["s_px"]
        holds = hold_segments(P["t"], s / k_main, P["fps"])
        lv = sorted({round(float(np.median(s[a:b])), 2) for a, b in holds if np.median(s[a:b]) > 5 * k_main / 10})
        for L in lv:
            j = int(np.argmin([abs(L / k_main - n) for n in NOMINAL_HOLDS_MM]))
            if abs(L / k_main - NOMINAL_HOLDS_MM[j]) < 0.5:
                lv_px.append(L)
                nom.append(NOMINAL_HOLDS_MM[j])
    info["holds_matched"] = len(lv_px)
    if STAGE_SCALE_FROM_HOLDS and len(lv_px) >= 3 * len(prep) * 0.8:
        k = float(np.sum(np.array(lv_px) * nom) / np.sum(np.square(nom)))   # through 0
        res = np.array(lv_px) / k - np.array(nom)
        info.update(method="fit to the protocol hold levels", px_per_mm=k,
                    hold_fit_rms_mm=float(np.sqrt(np.mean(res ** 2))),
                    ratio_to_main=float(k / k_main))
    else:
        info.update(method="main study scale, camera-distance corrected", px_per_mm=float(k_main))
    return info


# =============================================================================
# 3. Comparisons
# =============================================================================

def compare_all(R):
    labels = R[names()[0]]["labels"]
    for n in names():
        assert R[n]["labels"] == labels, f"{n}: different hole labels"
    dmax = min(fa.branch_max(r) for r in R.values())
    stroke = fa.DESIGN_STROKE_MM if dmax >= fa.DESIGN_STROKE_MM - 0.05 else dmax
    lv = [min(f * stroke, dmax) for f in fa.OPTIMIZER_FRACS]
    levels = np.unique(np.round(np.r_[np.arange(fa.RESIDUAL_STEP_MM, dmax + 1e-6,
                                                fa.RESIDUAL_STEP_MM), lv], 4))
    U = {n: fa.disp_curve(R[n], levels) for n in names()}
    Uo = {n: fa.disp_curve(R[n], lv) for n in names()}
    groups = fa.slope_groups(labels)

    def pair(ref, test, kind):
        rows = {}
        for g, idx in groups.items():
            rr = [fa.residual_terms(U[ref][i, idx], U[test][i, idx]) for i in range(len(levels))]
            rows[g] = np.array([x[0] for x in rr])
            rows[g + "_rms"] = np.array([x[1] for x in rr])
        comb = {g: fa.weighted_residual(Uo[ref][:, idx], Uo[test][:, idx], fa.OPTIMIZER_WEIGHTS)
                for g, idx in groups.items()}
        return dict(ref=ref, test=test, kind=kind, curve=rows, combined=comb)

    P = []
    for f in ("ENCLOSED", "BASELINE"):
        for a, b in itertools.product(names(REF), names(f)):
            P.append(pair(a, b, f))
    for f in FINGERS:                                        # repeat noise, same finger
        for a, b in itertools.combinations(names(f), 2):
            P.append(pair(a, b, f + "_repeat"))
    # against the mean of the 5 open runs
    mean_open = np.nanmean(np.stack([U[n] for n in names(REF)]), axis=0)
    mean_open_o = np.nanmean(np.stack([Uo[n] for n in names(REF)]), axis=0)
    U["OPEN_mean"], Uo["OPEN_mean"] = mean_open, mean_open_o
    for f in ("ENCLOSED", "BASELINE"):
        for b in names(f):
            P.append(pair("OPEN_mean", b, f + "_vs_mean"))
    return dict(levels=levels, lv=lv, stroke=stroke, dmax=dmax, U=U, Uo=Uo, pairs=P,
                labels=labels, groups=groups)


# =============================================================================
# 4. Figures
# =============================================================================

def _pct_axis(a):
    fa._log_percent(a)


def _mark_lv(a, lv):
    for x, fr in zip(lv, fa.OPTIMIZER_FRACS):
        a.axvline(x, color=fa.INK2, lw=0.8, ls=":", zorder=1)
        a.text(x, 0.01, f" {fr * 100:.0f} %", transform=a.get_xaxis_transform(), ha="left",
               va="bottom", fontsize=9, color=fa.INK2)


C2_NOTE = ("step at 18-19 mm: hole C2 (hidden under the cylinder in the open runs from ~15 mm)\n"
           "reappears in OPEN_1/2/3/5 and enters the residual; OPEN_4 keeps it hidden")


def pick_bwa(C, kind):
    """best / worst pair (combined contact residual) and the per-level mean curve."""
    ps = [p for p in C["pairs"] if p["kind"] == kind]
    comb = np.array([p["combined"]["contact"] for p in ps])
    curves = np.stack([p["curve"]["contact"] for p in ps])
    return dict(pairs=ps, comb=comb, best=ps[int(np.argmin(comb))], worst=ps[int(np.argmax(comb))],
                mean=np.nanmean(curves, 0), lo=np.nanmin(curves, 0), hi=np.nanmax(curves, 0),
                curves=curves)


def make_figures(R, S, C, figdir):
    os.makedirs(figdir, exist_ok=True)
    x = C["levels"]
    lv = C["lv"]
    E, B = pick_bwa(C, "ENCLOSED"), pick_bwa(C, "BASELINE")
    noise = {f: pick_bwa(C, f + "_repeat") for f in FINGERS}
    li = [int(np.argmin(np.abs(x - v))) for v in lv]

    # --- best / average / worst: one graph each, enclosed and baseline -----------------
    for tag, title in (("best", "Best pair"), ("avg", "Average of all 25 pairs"),
                       ("worst", "Worst pair")):
        fig, a = plt.subplots(figsize=(9, 5.5))
        for f, D in (("ENCLOSED", E), ("BASELINE", B)):
            if tag == "avg":
                y, lab = D["mean"], f"{LABEL[f]} vs open, mean of 25 pairs"
                comb = float(np.mean(D["comb"]))
                a.fill_between(x, D["lo"] * 100, D["hi"] * 100, color=COL[f], alpha=0.12, lw=0)
            else:
                p = D[tag]
                y, comb = p["curve"]["contact"], p["combined"]["contact"]
                lab = f"{p['test']} vs {p['ref']}"
            a.plot(x, y * 100, "-o", ms=4, lw=2, color=COL[f],
                   label=f"{lab}  (combined {comb * 100:.1f} %)")
            for i in li:
                if np.isfinite(y[i]):
                    a.plot(x[i], y[i] * 100, "o", ms=12, mfc="none", mec=COL[f], mew=1.8)
                    a.annotate(f"{y[i] * 100:.1f}", (x[i], y[i] * 100), xytext=(7, 6),
                               textcoords="offset points", fontsize=8, color=fa.INK)
        nf = noise[REF]
        a.plot(x, nf["mean"] * 100, "--", color=fa.INK2, lw=1.4,
               label="open vs open (repeat noise), mean of 10 pairs")
        a.text(0.99, 0.30, C2_NOTE, transform=a.transAxes, ha="right", va="bottom", fontsize=8,
               color=fa.INK2)
        a.set(xlabel="indentation [mm]", ylabel="contact-slope residual  [%]",
              title=f"{title}: residual vs indentation, Ø30 mm cylinder on the centreline")
        _pct_axis(a)
        _mark_lv(a, lv)
        a.legend(frameon=False, fontsize=9, loc="upper right")
        fa._style(a)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, f"residual_{tag}.png"), dpi=150)
        plt.close(fig)

    # --- overview: all pairs thin, best / mean / worst bold, noise floors -----------------
    fig, a = plt.subplots(figsize=(10, 6))
    for f, D in (("ENCLOSED", E), ("BASELINE", B)):
        for c in D["curves"]:
            a.plot(x, c * 100, color=COL[f], lw=0.6, alpha=0.25)
        a.plot(x, D["mean"] * 100, "-", color=COL[f], lw=2.6, label=f"{LABEL[f]}: mean")
        a.plot(x, D["best"]["curve"]["contact"] * 100, "--", color=COL[f], lw=1.4,
               label=f"  best  ({D['best']['test']} vs {D['best']['ref']})")
        a.plot(x, D["worst"]["curve"]["contact"] * 100, ":", color=COL[f], lw=1.8,
               label=f"  worst ({D['worst']['test']} vs {D['worst']['ref']})")
    for f, ls in zip(FINGERS, ("-", "--", "-.")):
        a.plot(x, noise[f]["mean"] * 100, ls, color="#8a8984", lw=1.2,
               label=f"repeat noise, {f.lower()} vs {f.lower()} (mean)")
    a.set(xlabel="indentation [mm]", ylabel="contact-slope residual vs open  [%]",
          title="All 25 pairs per design (thin), with best / mean / worst, and the repeat noise floor")
    a.text(0.99, 0.30, C2_NOTE, transform=a.transAxes, ha="right", va="bottom", fontsize=8, color=fa.INK2)
    _pct_axis(a)
    _mark_lv(a, lv)
    a.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    fa._style(a)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "residual_overview.png"), dpi=150)
    plt.close(fig)

    # --- combined residual, every pair (strip plot) --------------------------------------
    fig, a = plt.subplots(figsize=(9, 5))
    groups = [("ENCLOSED\nvs open", E["comb"], COL["ENCLOSED"]),
              ("BASELINE\nvs open", B["comb"], COL["BASELINE"])] + \
             [(f"{f.lower()}\nvs {f.lower()}\n(repeat)", noise[f]["comb"], "#8a8984") for f in FINGERS]
    rng = np.random.default_rng(0)
    for k, (lab, v, c) in enumerate(groups):
        a.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v * 100, s=22, color=c, alpha=0.8, zorder=3)
        a.plot([k - 0.25, k + 0.25], [np.mean(v) * 100] * 2, color=fa.INK, lw=2, zorder=4)
        a.text(k + 0.28, np.mean(v) * 100, f"{np.mean(v) * 100:.1f} %", va="center", fontsize=9)
    a.set_xticks(range(len(groups)))
    a.set_xticklabels([g[0] for g in groups], fontsize=9)
    a.set(ylabel="combined residual, contact slope  [%]",
          title="Combined residual (optimizer weights, 4.5 / 10.5 / 15 mm) of every pair")
    a.set_yscale("log")
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    fa._style(a)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "combined_residual_pairs.png"), dpi=150)
    plt.close(fig)

    # --- RMS hole difference [mm] (absolute) -----------------------------------------------
    fig, a = plt.subplots(figsize=(9, 5.2))
    for f, D in (("ENCLOSED", E), ("BASELINE", B)):
        rms = np.stack([p["curve"]["contact_rms"] for p in D["pairs"]])
        a.fill_between(x, np.nanmin(rms, 0), np.nanmax(rms, 0), color=COL[f], alpha=0.15, lw=0)
        a.plot(x, np.nanmean(rms, 0), "-o", ms=3, color=COL[f], lw=2, label=f"{LABEL[f]} vs open")
    for f, ls in zip(FINGERS, ("-", "--", "-.")):
        rms = np.stack([p["curve"]["contact_rms"] for p in noise[f]["pairs"]])
        a.plot(x, np.nanmean(rms, 0), ls, color="#8a8984", lw=1.2, label=f"repeat noise, {f.lower()}")
    a.set(xlabel="indentation [mm]", ylabel="RMS hole position difference [mm]",
          title="Absolute difference, contact slope + apex (mean, band = min-max of the pairs)")
    _mark_lv(a, lv)
    a.legend(frameon=False, fontsize=9)
    fa._style(a)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "rms_difference.png"), dpi=150)
    plt.close(fig)

    # --- shapes at 4.5 / 10.5 / 15 mm: every run --------------------------------------------
    labels = C["labels"]
    poly = np.array(fa.assign_poly(labels))
    ref = np.nanmean(np.stack([R[n]["ref_mm"] for n in names(REF)]), 0)
    fig, ax = plt.subplots(1, 3, figsize=(15, 6.2), sharey=True)
    for k, (v, a) in enumerate(zip(lv, ax)):
        fa._shape(a, ref, poly, color="#b9b8b2", lw=1.2, marker="o", ms=2.5, label="undeformed (open, mean)")
        for f in FINGERS:
            for j, n in enumerate(names(f)):
                u = C["Uo"][n][k]
                fa._shape(a, ref + u, poly, color=COL[f], lw=1.1, marker="o", ms=2.2, alpha=0.85,
                          label=LABEL[f] + " (5 runs)" if j == 0 else None)
        a.set(title=f"indentation {v:.1f} mm ({fa.OPTIMIZER_FRACS[k] * 100:.0f} %)", xlabel="x [mm]")
        a.set_aspect("equal", adjustable="datalim")
        fa._style(a)
    ax[0].set_ylabel("y [mm]")
    ax[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Hole positions of every run (displacements on the open finger's mean undeformed shape)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "shapes_all_runs.png"), dpi=150)
    plt.close(fig)

    noise_figures(R, S, C, figdir, noise)
    force = force_figures(R, S, figdir)
    return E, B, noise, force


def noise_figures(R, S, C, figdir, noise):
    labels = C["labels"]
    x = C["levels"]
    nh = len(labels)
    # --- static jitter per hole -------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    w = 0.27
    for k, f in enumerate(FINGERS):
        v = np.array([[S[n]["static_jitter_um_per_hole"][l] for l in labels] for n in names(f)])
        ax[0].bar(np.arange(nh) + (k - 1) * w, v.mean(0), w, yerr=v.std(0), color=COL[f],
                  label=LABEL[f], error_kw=dict(lw=0.8, ecolor=fa.INK2))
    ax[0].set_xticks(range(nh))
    ax[0].set_xticklabels(labels, fontsize=8)
    ax[0].set(ylabel="static jitter, RMS [µm]",
              title="Hole position jitter while nothing moves (before the stage starts), mean of 5 runs")
    ax[0].legend(frameon=False, fontsize=9)
    # repeatability of the displacement: std over the 5 runs per hole, contact slope, vs indentation
    for f in FINGERS:
        Us = np.stack([C["U"][n] for n in names(f)])          # (5, L, n, 2)
        sd = np.sqrt(np.nansum(np.nanvar(Us, axis=0, ddof=1), axis=2))   # (L, n)
        ci = C["groups"]["contact"]
        ax[1].plot(x, np.sqrt(np.nanmean(sd[:, ci] ** 2, axis=1)) * 1000, "-o", ms=3, color=COL[f],
                   label=LABEL[f])
    ax[1].set(xlabel="indentation [mm]", ylabel="run-to-run scatter, RMS over holes [µm]",
              title="Displacement scatter over the 5 runs\n(contact slope + apex)")
    _mark_lv(ax[1], C["lv"])
    ax[1].legend(frameon=False, fontsize=8)
    for a in ax:
        fa._style(a)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "noise_jitter_and_repeatability.png"), dpi=150)
    plt.close(fig)

    # --- per hole run-to-run scatter at 15 mm --------------------------------------------
    k15 = int(np.argmin(np.abs(x - C["lv"][-1])))
    fig, a = plt.subplots(figsize=(13, 4.5))
    for k, f in enumerate(FINGERS):
        Us = np.stack([C["U"][n][k15] for n in names(f)])     # (5, n, 2)
        sd = np.sqrt(np.nansum(np.nanvar(Us, axis=0, ddof=1), axis=1))
        a.bar(np.arange(nh) + (k - 1) * w, sd * 1000, w, color=COL[f], label=LABEL[f])
    a.set_xticks(range(nh))
    a.set_xticklabels(labels, fontsize=8)
    a.set(ylabel="std over 5 runs [µm]",
          title=f"Run-to-run scatter of each hole's displacement at {x[k15]:.1f} mm indentation")
    a.legend(frameon=False, fontsize=9)
    fa._style(a)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "noise_per_hole_15mm.png"), dpi=150)
    plt.close(fig)

    # --- repeat-noise residual curves per finger ------------------------------------------
    fig, a = plt.subplots(figsize=(9, 5.2))
    for f in FINGERS:
        D = noise[f]
        a.fill_between(x, D["lo"] * 100, D["hi"] * 100, color=COL[f], alpha=0.13, lw=0)
        a.plot(x, D["mean"] * 100, "-o", ms=3, color=COL[f], lw=2,
               label=f"{LABEL[f]}: run vs run, 10 pairs (combined {np.mean(D['comb']) * 100:.2f} %)")
    a.set(xlabel="indentation [mm]", ylabel="contact-slope residual, same finger [%]",
          title="Repeat noise: residual between runs of the same finger (mean, band = min-max)")
    _pct_axis(a)
    _mark_lv(a, C["lv"])
    a.legend(frameon=False, fontsize=9)
    fa._style(a)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "noise_repeat_residual.png"), dpi=150)
    plt.close(fig)

    # --- run order: first-cycle effect ----------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ci = C["groups"]["contact"]
    runs = np.arange(1, N_RUNS + 1)
    for f in FINGERS:
        dev = []
        for n in names(f):
            others = np.nanmean(np.stack([C["Uo"][m] for m in names(f) if m != n]), 0)
            dev.append(fa.weighted_residual(others[:, ci], C["Uo"][n][:, ci], fa.OPTIMIZER_WEIGHTS))
        ax[0].plot(runs, np.array(dev) * 100, "-o", color=COL[f], label=LABEL[f])
        F15 = np.array([S[n].get("F_at_15mm_N", np.nan) for n in names(f)])
        ax[1].plot(runs, (F15 / np.nanmean(F15[1:]) - 1) * 100, "-o", color=COL[f],
                   label=f"{LABEL[f]} (runs 2-5: {np.nanmean(F15[1:]):.2f} N)")
    ax[0].set(xlabel="run", ylabel="combined residual vs mean of the other 4 runs [%]",
              title="Shape: each run against the other runs of the same finger")
    ax[1].axhline(0, color=fa.INK2, lw=0.8)
    ax[1].set(xlabel="run", ylabel="ΔF at 15 mm, relative to runs 2-5 [%]",
              title="Force at 15 mm by run order")
    for a in ax:
        a.set_xticks(runs)
        a.legend(frameon=False, fontsize=8)
        fa._style(a)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "noise_run_order.png"), dpi=150)
    plt.close(fig)

    # --- stage: indentation vs time of every run --------------------------------------------
    fig, a = plt.subplots(figsize=(10, 4.6))
    for f in FINGERS:
        for j, n in enumerate(names(f)):
            r = R[n]
            t0 = r["daq_t"][r["i_contact"]]
            a.plot(r["daq_t"] - t0, r["daq_disp"], color=COL[f], lw=0.9, alpha=0.8,
                   label=LABEL[f] if j == 0 else None)
    a.set(xlabel="time from the start of the motion [s]", ylabel="stage travel (DAQ) [mm]",
          title="Stage travel, every run (DAQ, on the video clock)")
    a.legend(frameon=False, fontsize=9)
    fa._style(a)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "stage_all_runs.png"), dpi=150)
    plt.close(fig)


def force_figures(R, S, figdir):
    """ΔF vs indentation of every run, the scatter of ΔF at the levels, and the
    no-geometry stage stroke (force read while nothing touches the load cell)."""
    lv = [f * fa.DESIGN_STROKE_MM for f in fa.OPTIMIZER_FRACS]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.6, 1]})
    a = ax[0]
    for f in FINGERS:
        for j, n in enumerate(names(f)):
            r = R[n]
            a.plot(*fa._fd(r["daq_delta"], r["daq_force"], r["i_contact"], r["i_unload"]),
                   color=COL[f], lw=1.1, alpha=0.85, label=LABEL[f] + " (5 runs)" if j == 0 else None)
    for v in lv:
        a.axvline(v, color=fa.INK2, lw=0.8, ls=":")
    a.set(xlabel="indentation [mm]", ylabel="force change  ΔF [N]",
          title="ΔF vs indentation, every run (return stroke included)")
    a.legend(frameon=False, fontsize=9)
    a = ax[1]
    w = 0.25
    rows = {}
    for k, f in enumerate(FINGERS):
        v = np.array([[S[n].get(f"F_at_{x:g}mm_N", np.nan) for x in fa.SECANT_AT_MM] for n in names(f)])
        rows[f] = v
        xs = np.arange(len(fa.SECANT_AT_MM)) + (k - 1) * w
        a.bar(xs, v.mean(0), w, color=COL[f], label=LABEL[f], yerr=v.std(0, ddof=1),
              error_kw=dict(lw=1, ecolor=fa.INK, capsize=3))
        for xi, col in zip(xs, v.T):
            a.scatter(np.full(len(col), xi), col, s=9, color=fa.INK, zorder=3)
        for xi, m, sd in zip(xs, v.mean(0), v.std(0, ddof=1)):
            a.text(xi, m + sd + 0.08, f"{m:.2f}\n±{sd:.2f}", ha="center", fontsize=7, color=fa.INK)
    a.set_xticks(range(len(fa.SECANT_AT_MM)))
    a.set_xticklabels([f"{x:g} mm" for x in fa.SECANT_AT_MM])
    a.set(ylabel="ΔF on loading [N]", title="ΔF at 5 / 10 / 15 mm: mean ± std of 5 runs (dots = runs)")
    a.legend(frameon=False, fontsize=8)
    for a in ax:
        fa._style(a)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "force_indentation_all_runs.png"), dpi=150)
    plt.close(fig)
    out = {f: {"F_mean_N": rows[f].mean(0).tolist(), "F_std_N": rows[f].std(0, ddof=1).tolist(),
               "at_mm": list(fa.SECANT_AT_MM)} for f in FINGERS}

    # --- no-geometry stroke --------------------------------------------------------
    if os.path.exists(NOISE_DAQ):
        _, d, F, _ = fa.load_daq(NOISE_DAQ, verbose=False)
        d = d - d[0]
        if d[np.argmax(np.abs(d))] < 0:
            d = -d
        rest = np.median(F[:max(5, int(np.argmax(np.abs(d) > 0.02)))])
        dF = F - rest
        moving = np.r_[0, np.abs(np.diff(d))] > 1e-4
        steps = np.unique(np.round(np.abs(np.diff(F)), 5))
        steps = steps[steps > 0]
        fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
        ax[0].plot(np.arange(len(d)), dF, color=fa.INK2, lw=1, label="ΔF (no geometry)")
        ax[0].set(xlabel="DAQ sample", ylabel="ΔF [N]", title="Force read while the stage strokes with nothing attached")
        a2 = ax[0].twinx()
        a2.plot(np.arange(len(d)), d, color=fa.C_REF, lw=1, alpha=0.6)
        a2.set_ylabel("stage travel [mm]", color=fa.C_REF)
        ax[1].plot(d[moving], dF[moving], ".", ms=3, color=fa.C_OPT, label="stage moving")
        ax[1].plot(d[~moving], dF[~moving], ".", ms=3, color=fa.INK2, label="stage still")
        ax[1].set(xlabel="stage travel [mm]", ylabel="ΔF [N]",
                  title=f"ΔF vs travel: std {dF.std() * 1000:.0f} mN, range {dF.min() * 1000:.0f} to "
                        f"{dF.max() * 1000:+.0f} mN")
        ax[1].legend(frameon=False, fontsize=9)
        for a in ax:
            fa._style(a)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, "noise_force_no_geometry.png"), dpi=150)
        plt.close(fig)
        out["no_geometry"] = {"n_samples": int(len(F)), "stroke_mm": float(np.abs(d).max()),
                              "dF_std_N": float(dF.std()), "dF_min_N": float(dF.min()),
                              "dF_max_N": float(dF.max()),
                              "dF_std_moving_N": float(dF[moving].std()) if moving.any() else None,
                              "dF_std_still_N": float(dF[~moving].std()) if (~moving).any() else None,
                              "adc_step_N": float(steps.min()) if len(steps) else None,
                              "slope_N_per_mm": float(np.polyfit(d, dF, 1)[0])}
    return out


# =============================================================================
# 5. Dashboard video: ENCLOSED run with the open run and the baseline overlaid
# =============================================================================

def overlay_px(O, sources, R):
    """Per frame of O's video: where the holes of the source runs (averaged if several)
    would be at the same indentation, drawn on O's undeformed shape, in O's pixels."""
    T = len(O["t_video"])
    load = O["loading"] | O["hold"]
    acc = []
    for n in sources:
        S = R[n]
        u = np.full((T,) + O["ref_mm"].shape, np.nan)
        for mask, branch in ((load, "loading"), (O["unloading"], "unloading")):
            idx = np.nonzero(mask)[0]
            if len(idx) and S[branch].sum() >= 2:
                u[idx] = fa.disp_curve(S, O["delta"][idx], branch)
        acc.append(u)
    u = np.nanmean(np.stack(acc), axis=0) if len(acc) > 1 else acc[0]
    mappers = fa.unpack_mappers(O)
    px = np.full_like(u, np.nan)
    for f in range(T):
        if not np.isnan(u[f]).all():
            px[f] = fa.mm_to_px(O["ref_mm"] + u[f], mappers[f], float(O["gap"]))
    return px


def mean_loading_fd(R, runs, step=0.1):
    """Mean ΔF of several runs on the loading branch, on a common indentation grid."""
    dmax = min(float(R[n]["daq_delta"][R[n]["i_max"]]) for n in runs)
    g = np.arange(0, dmax + 1e-9, step)
    F = []
    for n in runs:
        r = R[n]
        sl = slice(int(r["i_contact"]), int(r["i_max"]) + 1)
        d, f = r["daq_delta"][sl], r["daq_force"][sl]
        o = np.argsort(d, kind="stable")
        F.append(np.interp(g, d[o], f[o]))
    return g, np.mean(F, axis=0)


class RepeatDashboard:
    def __init__(self, w, h, r, title, sub, curves, levels, lv, fd_refs=None):
        plt.rcParams.update({"font.size": 11})
        BG, INK, INK2 = fa.BG, fa.PANEL_INK, fa.PANEL_INK2
        self.fig = fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=BG)
        self.r = r
        fig.text(0.06, 0.965, title, color=INK, fontsize=18, weight="bold", va="top")
        fig.text(0.06, 0.925, sub, color=INK2, fontsize=12, va="top")
        heads = [("time", 0.06), ("stage", 0.29), ("indentation", 0.52), ("force", 0.77)]
        for txt, x in heads:
            fig.text(x, 0.88, txt, color=INK2, fontsize=11, va="top")
        self.vals = [fig.text(x, 0.855, "", color=INK, fontsize=21, weight="bold", va="top",
                              family="monospace", animated=True) for _, x in heads]
        fig.text(0.06, 0.79, "orange: this enclosed run   |   blue dashed: open run   |   green dashed: "
                 "baseline (mean of 5 runs)   |   grey: undeformed", color=INK2, fontsize=8.5, va="top")
        fig.text(0.06, 0.415, "ΔF vs indentation  (dashed: open run, baseline mean of 5 runs on loading)",
                 color=INK2, fontsize=9, va="top")
        self.res_txt = [fig.text(0.06, 0.76 - 0.032 * i, "", color=c, fontsize=12, va="top", animated=True)
                        for i, c in enumerate((COL["ENCLOSED"], COL["BASELINE"]))]
        ax = [fig.add_axes(rc, facecolor=BG) for rc in
              ((0.12, 0.47, 0.83, 0.22), (0.12, 0.06, 0.83, 0.10), (0.12, 0.22, 0.83, 0.18))]
        self.ax = ax
        self.curves = curves
        for key, (y, lab) in curves.items():
            ax[0].plot(levels, y * 100, "-o", ms=3, lw=1.8, color=COL[key], label=lab)
        ax[0].set(xlabel="indentation [mm]", ylabel="residual vs open [%]")
        fa._log_percent(ax[0])
        for v in lv:
            ax[0].axvline(v, color=INK2, lw=0.6, ls=":")
        ax[0].legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right")
        ax[0].set_title("contact-slope residual vs the open run", color=INK2, fontsize=10, loc="left")
        self.levels = levels
        self.pts = {k: ax[0].plot([], [], "o", color=COL[k], ms=8, mec=INK, animated=True)[0]
                    for k in curves}
        tv = r["t_video"]
        ax[1].plot(tv, r["delta"], color=INK2, lw=1, alpha=0.35)
        ax[1].set(xlabel="video time [s]", ylabel="indentation [mm]", xlim=(tv[0], tv[-1]))
        self.l_d, = ax[1].plot([], [], color=COL["ENCLOSED"], lw=2, animated=True)
        self.cur = ax[1].axvline(tv[0], color=INK, lw=0.8, animated=True)
        # force - indentation: the other fingers as grey references, this run traced
        for key, (dd, ff) in (fd_refs or {}).items():
            ax[2].plot(dd, ff, color=COL[key], lw=1.2, ls="--", alpha=0.8, label=key.lower())
        ic = int(r["i_contact"])
        td, dd, ff = fa._decimate(r["daq_t"][ic:], r["daq_delta"][ic:], r["daq_force"][ic:])
        keep = dd >= -0.2
        self.fd = (td[keep], dd[keep], ff[keep])
        ax[2].plot(dd[keep], ff[keep], color=INK2, lw=1, alpha=0.35)
        ax[2].set(xlabel="indentation [mm]", ylabel="ΔF [N]")
        ax[2].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
        self.l_fd, = ax[2].plot([], [], color=COL["ENCLOSED"], lw=2.2, animated=True)
        self.p_fd, = ax[2].plot([], [], "o", color=COL["ENCLOSED"], ms=7, animated=True)
        for a in ax:
            a.grid(True, color=fa.PANEL_GRID, lw=0.6)
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                a.spines[s].set_color(INK2)
            a.tick_params(colors=INK2, labelsize=9)
            a.xaxis.label.set_color(INK2)
            a.yaxis.label.set_color(INK2)
        fig.canvas.draw()
        self.bg = fig.canvas.copy_from_bbox(fig.bbox)

    def render(self, k):
        r, fig = self.r, self.fig
        t, d, s, F = (float(r["t_video"][k]), float(r["delta"][k]), float(r["disp"][k]),
                      float(r["force"][k]))
        fig.canvas.restore_region(self.bg)
        td, dd, ff = self.fd
        n_fd = int(np.searchsorted(td, t))
        self.l_fd.set_data(dd[:n_fd], ff[:n_fd])
        self.p_fd.set_data([max(d, 0)] if d > 0 else [], [F] if d > 0 else [])
        self.ax[2].draw_artist(self.l_fd)
        self.ax[2].draw_artist(self.p_fd)
        for txt, v in zip(self.vals, (f"{t:6.2f} s", f"{s:6.2f} mm", f"{max(d, 0):6.2f} mm",
                                      f"{F:6.2f} N")):
            txt.set_text(v)
            fig.draw_artist(txt)
        on_load = bool(r["loading"][k] or r["hold"][k])
        x = self.levels
        for (key, (y, lab)), txt in zip(self.curves.items(), self.res_txt):
            ok = np.isfinite(y)
            if on_load and ok.any() and x[ok][0] <= d:
                v = float(np.interp(min(d, x[ok][-1]), x[ok], y[ok]))
                txt.set_text(f"{lab}:  {v * 100:.1f} %")
                self.pts[key].set_data([min(d, x[ok][-1])], [v * 100])
            else:
                txt.set_text(f"{lab}:  -  (loading only)")
                self.pts[key].set_data([], [])
            fig.draw_artist(txt)
            self.ax[0].draw_artist(self.pts[key])
        n = k + 1
        self.l_d.set_data(r["t_video"][:n], r["delta"][:n])
        self.ax[1].draw_artist(self.l_d)
        self.cur.set_xdata([t, t])
        self.ax[1].draw_artist(self.cur)
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def render_dashboard(R, C, pair, base_curve, out_path, tag):
    O = R[pair["test"]]
    W, H = fa.VIDEO_SIZE
    cw, pw = H, W - H
    video = os.path.join(VID_DIR, pair["test"] + ".mp4")
    cap = cv2.VideoCapture(video)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    x, y, w, h = fa._crop_box(O, tuple(int(v) for v in O["size"]))
    sc = cw / w
    ov_open = overlay_px(O, [pair["ref"]], R)
    ov_base = overlay_px(O, names("BASELINE"), R)
    poly = np.asarray(O["poly"])
    curves = {"ENCLOSED": (pair["curve"]["contact"], f"{pair['test']} vs {pair['ref']}"),
              "BASELINE": (base_curve, f"baseline (mean) vs {pair['ref']}")}
    Ro = R[pair["ref"]]
    fd_refs = {"OPEN": fa._fd(Ro["daq_delta"], Ro["daq_force"], Ro["i_contact"], Ro["i_unload"]),
               "BASELINE": mean_loading_fd(R, names("BASELINE"))}
    dash = RepeatDashboard(pw, H, O, f"{tag} comparison: enclosed vs open",
                           f"Ø30 mm cylinder, centreline  -  {pair['test']} vs {pair['ref']}, "
                           f"combined residual {pair['combined']['contact'] * 100:.1f} %",
                           curves, C["levels"], C["lv"], fd_refs)
    tmp = out_path + ".tmp.mp4"
    wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), float(O["fps"]), (W, H))
    ref_img = (O["ref_px"] - [x, y]) * sc
    th = max(2, int(round(H / 360)))
    k, t0 = 0, time.time()
    T = len(O["t_video"])
    while k < T:
        ok, frame = cap.read()
        if not ok:
            break
        frame = fa.fit_frame(frame)
        crop = frame[y:y + h, x:x + w]
        cam = np.full((H, cw, 3), 20, np.uint8)
        im = cv2.resize(crop, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
        oy, ox = (H - im.shape[0]) // 2, (cw - im.shape[1]) // 2
        cam[oy:oy + im.shape[0], ox:ox + im.shape[1]] = im
        shift = np.array([ox, oy])
        fa._poly(cam, (ref_img + shift)[poly], UNDEF_BGR, max(1, th - 1))
        for ov, col in ((ov_base, BGR["BASELINE"]), (ov_open, BGR["OPEN"])):
            q = (ov[k] - [x, y]) * sc + shift
            fa._dashed(cam, q[poly], col, th)
        p = (O["pos_px"][k] - [x, y]) * sc + shift
        fa._poly(cam, p[poly], BGR["ENCLOSED"], th + 1)
        for q in p:
            if np.isnan(q).any():
                continue
            c = tuple(np.round(q).astype(int))
            cv2.circle(cam, c, 2 * th + 2, (255, 255, 255), max(1, th - 1), cv2.LINE_AA)
            cv2.circle(cam, c, th, BGR["ENCLOSED"], -1, cv2.LINE_AA)
        wr.write(np.hstack([cam, dash.render(k)]))
        if k % 50 == 0:
            fa.progress(k, n_total, t0)
        k += 1
    cap.release()
    wr.release()
    plt.close(dash.fig)
    print()
    os.replace(tmp, out_path)
    return out_path


# =============================================================================
# 6. Run
# =============================================================================

def run(make_video=False):
    calib_path = fa.resolve(CALIB or fa.CALIB_FILE)
    missing = [n for n in names() if not os.path.exists(cache_path(n))]
    if missing:
        raise SystemExit(f"not tracked yet: {missing}")
    print("preparing the 15 tests (board pose, holes in mm, stage track) ...", flush=True)
    prep = {}
    for n in names():
        prep[n] = prepare(n, calib_path)
        print(f"  {n}: {len(prep[n]['t'])} frames, D {prep[n]['D']:.1f} mm, board rms "
              f"{prep[n]['fit_rms']:.3f}, {prep[n]['hidden'] * 100:.1f} % hidden, "
              f"stage max {prep[n]['s_px'].max():.1f} px", flush=True)
    sc = stage_scale(prep)
    print(f"stage scale: {sc['px_per_mm']:.3f} px/mm ({sc['method']})"
          + (f", hold fit rms {sc['hold_fit_rms_mm'] * 1000:.0f} um, {sc['ratio_to_main']:.4f} x the "
             f"main study's" if "hold_fit_rms_mm" in sc else ""), flush=True)
    R, S = {}, {}
    for n in names():
        R[n], S[n] = finish(prep[n])
        s = S[n]
        print(f"  {n}: max {s['max_indentation_mm']:.2f} mm, holds "
              f"{', '.join(f'{v:.2f}' for v in s['hold_levels_mm'])} mm, {s['speed_mm_s']:.2f} mm/s, "
              f"sync rms {s['sync_check_rms_um']:.0f} um, stage {s['stage_px_per_mm']:.3f} px/mm, "
              f"Fmax {s['force_max_N']:.2f} N, jitter {s['static_jitter_um_median']:.1f} um "
              f"(max {s['static_jitter_um_max']:.1f})", flush=True)
    del prep
    C = compare_all(R)
    figdir = os.path.join(OUT, "figures")
    E, B, noise, force = make_figures(R, S, C, figdir)

    # ---- tables ---------------------------------------------------------------
    rows = []
    for p in C["pairs"]:
        row = {"kind": p["kind"], "reference": p["ref"], "test": p["test"],
               **{f"combined_{g}": v for g, v in p["combined"].items()}}
        for v in C["lv"]:
            i = int(np.argmin(np.abs(C["levels"] - v)))
            row[f"contact_at_{v:g}mm"] = p["curve"]["contact"][i]
            row[f"contact_rms_mm_at_{v:g}mm"] = p["curve"]["contact_rms"][i]
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "pairs.csv"), index=False, encoding="utf-8-sig")
    curves = {"indentation_mm": C["levels"]}
    for key, D in (("enclosed", E), ("baseline", B), *((f"{f.lower()}_repeat", noise[f]) for f in FINGERS)):
        curves[f"{key}_mean"], curves[f"{key}_min"], curves[f"{key}_max"] = D["mean"], D["lo"], D["hi"]
        if key in ("enclosed", "baseline"):
            curves[f"{key}_best"] = D["best"]["curve"]["contact"]
            curves[f"{key}_worst"] = D["worst"]["curve"]["contact"]
    pd.DataFrame(curves).to_csv(os.path.join(OUT, "residual_curves.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame([{k: v for k, v in s.items() if k != "static_jitter_um_per_hole"} | {
        "hold_levels_mm": " / ".join(f"{x:.2f}" for x in s["hold_levels_mm"])} for s in S.values()]
    ).to_csv(os.path.join(OUT, "tests.csv"), index=False, encoding="utf-8-sig")

    def stat(D):
        c = D["comb"]
        return {"mean": float(c.mean()), "std": float(c.std(ddof=1)), "min": float(c.min()),
                "max": float(c.max()), "best": [D["best"]["test"], D["best"]["ref"]],
                "worst": [D["worst"]["test"], D["worst"]["ref"]], "n": int(len(c))}
    vs_mean = {f: {p["test"]: p["combined"]["contact"] for p in C["pairs"] if p["kind"] == f + "_vs_mean"}
               for f in ("ENCLOSED", "BASELINE")}
    summary = {"stage_scale_check": sc, "force": force,
               "common_max_indentation_mm": C["dmax"], "levels_mm": C["lv"],
               "enclosed_vs_open": stat(E), "baseline_vs_open": stat(B),
               "repeat": {f: stat(noise[f]) for f in FINGERS},
               "vs_mean_open": vs_mean,
               "at_levels": {key: {f"{v:g}": {"mean": float(D["mean"][i]), "min": float(D["lo"][i]),
                                              "max": float(D["hi"][i])}
                                   for v, i in zip(C["lv"], [int(np.argmin(np.abs(C["levels"] - v))) for v in C["lv"]])}
                             for key, D in (("enclosed", E), ("baseline", B),
                                            *((f"{f.lower()}_repeat", noise[f]) for f in FINGERS))}}
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    print(json.dumps({k: summary[k] for k in ("enclosed_vs_open", "baseline_vs_open", "repeat")},
                     indent=1, default=float))

    if make_video:
        vdir = os.path.join(OUT, "videos")
        os.makedirs(vdir, exist_ok=True)
        for tag, p in (("smallest", E["best"]), ("largest", E["worst"])):
            ref = p["ref"]
            # the baseline curve against the same open run, from the baseline mean
            U = C["U"]
            ub = np.nanmean(np.stack([U[n] for n in names("BASELINE")]), 0)
            idx = C["groups"]["contact"]
            base_curve = np.array([fa.residual_terms(U[ref][i, idx], ub[i, idx])[0]
                                   for i in range(len(C["levels"]))])
            out = os.path.join(vdir, f"{tag}_{p['test']}_vs_{p['ref']}_dashboard.mp4")
            print(f"rendering {out}", flush=True)
            render_dashboard(R, C, p, base_curve, out, tag.capitalize())


def main(argv):
    if len(argv) >= 2 and argv[0] == "track":
        cmd_track(argv[1])
    elif argv and argv[0] == "run":
        run("--video" in argv)
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
