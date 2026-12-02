r"""
FRE finger indentation tests: optimized (enclosed) finger vs the standard (open)
reference finger.  Phone video of the inked holes on the finger side + PI-stage
displacement + load-cell force (LabVIEW export, no time column).

Test names: FINGER_GEOMETRY_SIZE_OFFSET[_TAG], e.g. ENCLOSED_CYL_30_0 (enclosed finger,
cylinder, diameter 30 mm, on the centreline).  Video in MP4/, DAQ file of the same name
in CSV/.  Folders are relative to this script.

COMMANDS
  run [VIDEO_DIR] [--csv DIR] [--out DIR] [--redo] [--no-video] [--only TEXT[,TEXT]]
      [--calib FILE]
        analyse every test, compare every enclosed test with its open reference, make
        the figures and the dashboard videos.  Finished tests are reused (--redo).
  check VIDEO [--calib FILE]   first frame only: holes, slopes, board, scale
  pick VIDEO [--default]       draw the hole search box / the stage box
  board                        print-ready red/white A6 ChArUco board (PDF)
  calibrate CALIB_VIDEO        lens calibration -> camera_calib.json

OUTPUT  (OUTPUT_DIR)
  figures/       force-indentation curves, residual vs indentation / contact size /
                 contact position; figures/inspection/: rear slope, all holes
  videos/        NAME_dashboard.mp4
  tests/NAME/    summary.json, tracks.csv, overview.png, check_frame0.png, results.npz
  pairs/KEY/     compare.json, residual_vs_indentation.csv, compare.png
  summary_tests.csv, summary_pairs.csv

PIPELINE (one test)
  1. Board     : red/white ChArUco found in the green channel; camera pose per frame
                 (lens calibration); every hole's sight line is intersected with the hole
                 plane -> true mm.  Camera motion cancels out.
  2. Holes     : dark spots (black-hat in the red channel), two evenly spaced rows.
  3. Slopes    : the "^" is split into the CONTACT slope and the REAR slope, numbered
                 base -> apex: C1..Cn, R1..Rm, A = shared apex hole.
  4. Tracking  : darkness-weighted centroid in a small window around each hole.
  5. Sync      : a stage part tracked in the video (template match) vs the DAQ stage
                 position; every DAQ sample gets its own video time (piecewise map).
  6. Mechanics : indentation = stage travel from the start, force = change from rest.
  7. Compare   : enclosed vs open at every mm of indentation with the optimizer's residual
                 formula.  Reported: contact slope + apex.

DEPS: numpy, scipy, pandas, matplotlib, opencv-python >= 4.7.  Optional: ffmpeg on PATH
      (H.264 dashboard videos).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import warnings
from collections import Counter

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

# hidden holes are NaN; averaging a frame where all of them are hidden is expected
warnings.filterwarnings("ignore", message=r"(Mean of empty slice|All-NaN slice|Degrees of freedom)")

# =============================================================================
# Section 1 - parameters
# =============================================================================

# --- folders (relative to this script's folder)
DATA_DIR = "MP4"                  # videos
DAQ_DIR = "CSV"                   # DAQ files (same names as the videos)
OUTPUT_DIR = "results"
WORK_WIDTH_PX = 2160              # frame width the settings and the lens calibration are made
                                  # for (4K portrait); a narrower video is upscaled to it
STAGE_TEMPLATE = "stage_template.png"
                                  # picture of a part that moves with the stage (load-cell
                                  # holder), searched in frame 0 and tracked for the sync.
                                  # A "stage" box from `pick` overrides it.
STAGE_TEMPLATE_MIN_SCORE = 0.6    # below this the part was not found

# --- test names: FINGER_GEOMETRY_SIZE_OFFSET[_TAG]
OPTIMIZED_FINGER = "ENCLOSED"
REFERENCE_FINGER = "OPEN"
FINGER_NAMES = {"ENCLOSED": "Optimized finger (enclosed)", "OPEN": "Standard finger (open)"}
GEOMETRY_NAMES = {"CYL": "Cylinder"}
SIZE_IS_DIAMETER = ("CYL",)       # size shown as "Ø25 mm"
DESIGN_CASE = ("CYL", 30.0, 0.0)  # geometry, size, offset the finger was optimized for
DESIGN_STROKE_MM = 15.0           # indentation the finger was optimized for
MAX_TEST_STROKE_MM = 30.0         # largest stage stroke (search range of the stage tracker)
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".avi")
DAQ_EXT = (".csv", ".txt", ".tsv", ".dat")

# --- calibration board: red/white ChArUco on A6, flat, flush with the hole face, beside
#     the finger on the rear side
BOARD_SQUARES = (9, 13)           # squares along x, y: 90 x 130 mm
BOARD_SQUARE_MM = 10.0
BOARD_MARKER_MM = 7.5
BOARD_DICT = cv2.aruco.DICT_5X5_100
BOARD_SHEET_MM = (105.0, 148.0)   # A6 portrait
BOARD_MEASURED_MM = (None, None)  # measured print size (width, height) in mm; None = nominal
BOARD_PRINT_RGB = (255, 0, 0)     # colour of the dark cells in the printed PDF
BOARD_CHANNEL = "green"           # the red board is found in the green channel

GRID_TO_DOTS_MM = 0.0             # board surface -> hole face, + = board behind the holes
CALIB_FILE = "camera_calib.json"  # lens calibration written by `calibrate` (required)

# --- board corners used for the camera pose
BOARD_EVERY = 1                   # find the board every n-th processed frame
BOARD_EXCLUDE_MARGIN_MM = 10.0    # ignore corners this close to the holes' paths
STABLE_CORNER_FRACTION = 0.9      # use only corners found in >= 90 % of the frames
MIN_CORNERS = 10                  # fewer usable corners -> previous pose is kept

# --- holes on the finger side ("^" shape: contact slope + rear slope)
N_DOTS = 25                       # 12 + 12 + the shared apex hole
TIP_DIRECTION = (0.0, 1.0)        # base -> apex direction, x right / y up
CONTACT_SIDE = "right"            # side the presser comes from in the video
APEX_TOL_MM = 1.5                 # top hole on both slope lines (within this) = shared apex
INCLUDE_APEX_IN_SLOPES = True     # the shared apex hole belongs to both slopes
RESIDUAL_SLOPE = "contact"        # reported residual: contact slope + apex (rear and all
                                  # holes are saved as inspection values)
DOT_SPACING_MM = 10.0             # hole pitch along a slope (scale check)
DOT_DETECT = {"channel": "red", "kernel_px": 31, "blur_px": 5, "threshold": 15, "close_px": 7}
#   spots darker than their surroundings (black-hat, kernel ~3x the hole size); threshold
#   = darkness above the surroundings (0-255); close_px merges the ink fragments of a hole
DOT_AREA_PX = (40, 900)           # accepted blob area range [px^2] (frame-0 candidates)
MIN_CIRCULARITY = 0.3             # 4*pi*A/P^2
LOCAL_WIN_MM = 1.6                # tracking window radius around a hole
LOCAL_DARK_RANGE = (0.6, 1.8)     # darkness / frame-0 darkness outside this = hole hidden
LOCAL_MAX_STEP_MM = 0.25          # larger step between two frames = mistrack -> skipped
POSE_OUTLIER_MM = 0.05            # camera pose moving the holes more than this from the
                                  # running median is replaced by its neighbour
LINE_TOL_MM = 0.8                 # frame 0: holes lie within this of their slope line
FRAME_STEP = 1                    # process every n-th frame

# --- force onset (reported as force_onset_mm) and video motion onset
ONSET_FRACTION = 0.05             # threshold: this fraction of the peak signal ...
CONTACT_FORCE_N = 0.05            # ... but at least this force (and 5x the noise)
VIDEO_MOTION_MM = 0.05            # ... and at least this hole motion in the video
KNEE_WINDOW_S = 1.5               # window before the threshold crossing for the hinge fit
KNEE_TOP_FRACTION = 0.15          # fit the rise up to this fraction of the peak

# --- DAQ file (delimiter and decimal comma are detected automatically)
DAQ_COLUMNS = {"time": "auto", "disp": "auto", "force": "auto"}
#   "auto" = found by name; or a column name / 0-based index
DAQ_SCALE = {"time": "auto", "disp": "auto", "force": "auto"}
#   factors to s, mm, N; "auto" = from the unit in the column name
PLOT_UNLOADING = True             # force-indentation plots: also draw the return stroke

# --- mechanics: indentation = stage travel from the start (presser just touching),
#     force = change from the resting force (delta F)
MOTION_START_MM = 0.02            # stage motion larger than this = test has started
HOLD_TOL_MM = 0.02                # within this of the max stroke = hold at max
FIT_RANGE_MM = (0.0, None)        # indentation range for the linear stiffness fit
SECANT_AT_MM = (5.0, 10.0, 15.0)  # secant stiffness F/delta at these indentations

# --- comparison enclosed vs open
RESIDUAL_STEP_MM = 1.0            # residual at every ... mm of indentation
RESIDUAL_LOG = True               # residual-vs-indentation graphs: log y axis
MAX_INTERP_GAP_MM = 0.5           # no interpolation of a hole across a longer hidden gap
OPTIMIZER_FRACS = (0.3, 0.7, 1.0) # combined residual as in fre_optimize_nonlinear.py:
OPTIMIZER_WEIGHTS = (1.0, 1.0, 1.5)  # fractions of DESIGN_STROKE_MM and their weights

# --- dashboard videos
MAKE_VIDEOS = True
VIDEO_SIZE = (1920, 1080)         # output size; the left square is the camera view
VIDEO_CROP_MARGIN = 0.6           # extra space around the holes (fraction)
VIDEO_SPEED = 1.0
SHOW_UNDEFORMED = True            # green line: undeformed shape
SHOW_REFERENCE = True             # enclosed videos: dashed open finger, same indentation


# =============================================================================
# Section 2 - board, lens calibration, image px <-> mm in the dot plane
# =============================================================================

_CH = {"blue": 0, "green": 1, "red": 2}
_DET = None
HERE = os.path.dirname(os.path.abspath(__file__))


def channel(bgr, name):
    if bgr.ndim == 2:
        return bgr
    if name == "gray":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return bgr[:, :, _CH[name]]


def make_board():
    return cv2.aruco.CharucoBoard(BOARD_SQUARES, BOARD_SQUARE_MM, BOARD_MARKER_MM,
                                  cv2.aruco.getPredefinedDictionary(BOARD_DICT))


def board_scale():
    """Measured / nominal print size per axis."""
    s = [1.0 if m is None else m / (n * BOARD_SQUARE_MM)
         for m, n in zip(BOARD_MEASURED_MM, BOARD_SQUARES)]
    return np.array([s[0], s[1], 1.0])


def _detector():
    global _DET
    if _DET is None:
        b = make_board()
        cp, dp = cv2.aruco.CharucoParameters(), cv2.aruco.DetectorParameters()
        cp.minMarkers = 1                   # also corners next to ONE marker: more corners
        dp.adaptiveThreshWinSizeMax = 53    # when the board is cut off by the image edge
        dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        _DET = (b, cv2.aruco.CharucoDetector(b, cp, dp), b.getChessboardCorners() * board_scale())
    return _DET


def find_board(frame, roi=None):
    """ChArUco corners in one frame (optionally only inside roi = x0, y0, x1, y1):
    ids (N,), pixel positions (N,2)."""
    _, det, _ = _detector()
    x0 = y0 = 0
    img = channel(frame, BOARD_CHANNEL)
    if roi is not None:
        x0, y0, x1, y1 = roi
        img = img[y0:y1, x0:x1]
    corners, ids, _, _ = det.detectBoard(np.ascontiguousarray(img))
    if ids is None:
        return np.zeros(0, int), np.zeros((0, 2))
    return ids.ravel().astype(int), corners.reshape(-1, 2).astype(float) + [x0, y0]


def board_roi(px, frame_shape, pad_px):
    """Box around the board corners (+ pad) for the following frames: much faster at 4K."""
    h, w = frame_shape[:2]
    (x0, y0), (x1, y1) = px.min(0) - pad_px, px.max(0) + pad_px
    return (int(max(0, x0)), int(max(0, y0)), int(min(w, x1)), int(min(h, y1)))


def board_points(ids):
    """Board coordinates [mm] of corner ids: x right, y down on the paper, z into the wall."""
    return _detector()[2][np.asarray(ids, int)]


def load_calib(path, frame_size=None):
    if not path or not os.path.exists(path):
        raise RuntimeError(f"lens calibration {path} not found: run `calibrate` first")
    with open(path) as fh:
        c = json.load(fh)
    if frame_size is not None and tuple(c["image_size"]) != tuple(frame_size):
        raise RuntimeError(f"{path} was made for {c['image_size']} px video, this video is "
                           f"{list(frame_size)}: record both with the same settings.")
    return {"K": np.array(c["camera_matrix"]), "dist": np.array(c["dist_coeffs"]),
            "file": path, "rms_px": c["rms_px"]}


def fit_mapper(ids, px, calib):
    """Camera pose (R, t) of one frame from solvePnP (IPPE, then Levenberg-Marquardt),
    one round of outlier removal; None if too few corners."""
    if len(ids) < max(MIN_CORNERS, 6):
        return None
    obj = board_points(ids)
    K, dist = calib["K"], calib["dist"]

    def pose(sel):
        ok, rv, tv = cv2.solvePnP(obj[sel], px[sel], K, dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        rv, tv = cv2.solvePnPRefineLM(obj[sel], px[sel], K, dist, rv, tv)
        e = np.linalg.norm(cv2.projectPoints(obj, rv, tv, K, dist)[0].reshape(-1, 2) - px, axis=1)
        return rv, tv, e

    sel = np.ones(len(ids), bool)
    res = pose(sel)
    if res is None:
        return None
    keep = res[2] < max(1.0, 3 * np.median(res[2]))
    if 6 <= keep.sum() < len(keep):
        sel, res = keep, pose(keep) or res
    rv, tv, e = res
    R, t = cv2.Rodrigues(rv)[0], tv.ravel()
    return {"R": R, "t": t, "K": K, "dist": dist, "n": int(sel.sum()),
            "fit_rms": float(np.sqrt(np.mean(e[sel] ** 2))), "fit_unit": "px",
            "D": float((R.T @ t)[2])}           # camera centre (-R^T t) -> board plane distance


def px_to_mm(pts_px, m, gap_mm):
    """Pixel points -> mm in the plane gap_mm in front of the board.
    Output frame: board x right, y UP (so plots look like the rig)."""
    pts = np.asarray(pts_px, float).reshape(-1, 2)
    out = np.full_like(pts, np.nan)
    ok = ~np.isnan(pts).any(1)
    if m is None or not ok.any():
        return out
    # sight line of each pixel, intersected with the plane z = -gap (board frame):
    # camera coords of plane point (X, Y, -gap) = X r1 + Y r2 + (t - gap r3)
    n = cv2.undistortPoints(pts[ok].reshape(-1, 1, 2), m["K"], m["dist"]).reshape(-1, 2)
    R, t = m["R"], m["t"]
    Hp = np.c_[R[:, 0], R[:, 1], t - gap_mm * R[:, 2]]
    g = cv2.perspectiveTransform(n.reshape(-1, 1, 2), np.linalg.inv(Hp)).reshape(-1, 2)
    out[ok] = g * np.array([1.0, -1.0])
    return out


def mm_to_px(pts_mm, m, gap_mm):
    """Inverse of px_to_mm: mm in the dot plane (x right, y up) -> image pixels."""
    p = np.asarray(pts_mm, float).reshape(-1, 2)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p).any(1)
    if m is None or not ok.any():
        return out
    b = p[ok] * np.array([1.0, -1.0])
    obj = np.c_[b, np.full(len(b), -gap_mm)]
    out[ok] = cv2.projectPoints(obj, cv2.Rodrigues(m["R"])[0], m["t"], m["K"],
                                m["dist"])[0].reshape(-1, 2)
    return out


def px_per_mm(ids, px):
    """Rough image scale at the board (for margins)."""
    obj = board_points(ids)[:, :2]
    h_px, h_mm = cv2.convexHull(px.astype(np.float32)), cv2.convexHull(obj.astype(np.float32))
    return float(np.sqrt(cv2.contourArea(h_px) / max(cv2.contourArea(h_mm), 1e-9)))


def outside(px, boxes):
    keep = np.ones(len(px), bool)
    for x0, y0, x1, y1 in boxes:
        keep &= ~((px[:, 0] >= x0) & (px[:, 0] <= x1) & (px[:, 1] >= y0) & (px[:, 1] <= y1))
    return keep


def board_mappers(boards, boxes, calib):
    """Per-frame mappers from the corners found in >= STABLE_CORNER_FRACTION of the
    frames and outside the excluded boxes (a fixed corner set avoids jumps when the
    presser covers and uncovers parts of the board)."""
    frames = [b for b in boards if b is not None]
    count = Counter()
    for ids, px in frames:
        count.update(ids[outside(px, boxes)].tolist())
    stable = {i for i, c in count.items() if c >= STABLE_CORNER_FRACTION * len(frames)}
    mappers, last, n_fail = [], None, 0
    for b in boards:
        if b is not None:
            ids, px = b
            sel = np.isin(ids, list(stable)) & outside(px, boxes)
            m = fit_mapper(ids[sel], px[sel], calib)
            if m is None:
                n_fail += 1
            else:
                last = m
        mappers.append(last)
    first = next((m for m in mappers if m is not None), None)
    if first is None:
        raise RuntimeError(f"board: no frame has {MIN_CORNERS} stable corners outside the "
                           f"finger region ({len(stable)} stable corners in total). "
                           f"Is enough of the board visible?")
    return [m if m is not None else first for m in mappers], sorted(stable), n_fail


def clean_mappers(mappers, probe_px, gap, win=15):
    """Replace frames whose camera pose is an outlier: the probe points (the holes'
    frame-0 pixel positions) mapped through each frame's pose are compared with their
    running median over `win` frames; the camera moves slowly, so a jump is a bad fit."""
    from scipy.ndimage import median_filter
    P = np.stack([px_to_mm(probe_px, m, gap) for m in mappers])          # (T, k, 2)
    if len(P) < win:
        return mappers, 0
    med = median_filter(P, size=(win, 1, 1), mode="nearest")
    dev = np.nanmax(np.linalg.norm(P - med, axis=2), axis=1)
    bad = dev > max(POSE_OUTLIER_MM, 5 * np.nanmedian(dev))
    good = np.nonzero(~bad)[0]
    if not len(good):
        return mappers, 0
    out = list(mappers)
    for f in np.nonzero(bad)[0]:
        out[f] = mappers[good[np.argmin(np.abs(good - f))]]
    return out, int(bad.sum())


def camera_motion_px(boards, stable):
    """Largest image motion of the stable corners relative to the first frame [px]."""
    ref = dict(zip(*boards[0])) if boards[0] is not None else {}
    worst = 0.0
    for b in boards:
        if b is None:
            continue
        for i, p in zip(*b):
            if i in ref and i in stable:
                worst = max(worst, float(np.linalg.norm(p - ref[i])))
    return worst


def pack_mappers(mappers):
    """Per-frame camera poses -> plain arrays (for results.npz)."""
    return {"map_R": np.stack([m["R"] for m in mappers]),
            "map_t": np.stack([m["t"] for m in mappers]),
            "map_K": mappers[0]["K"], "map_dist": mappers[0]["dist"]}


def unpack_mappers(r):
    return [{"R": R, "t": t, "K": r["map_K"], "dist": r["map_dist"]}
            for R, t in zip(r["map_R"], r["map_t"])]


# =============================================================================
# Section 3 - hole detection, slopes, scale check
# =============================================================================

def darkness_map(bgr, spec=None):
    """How much darker each pixel is than its surroundings (black-hat), blurred."""
    spec = spec or DOT_DETECT
    k = int(spec.get("kernel_px", 31)) | 1
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bh = cv2.morphologyEx(channel(bgr, spec.get("channel", "red")), cv2.MORPH_BLACKHAT, se)
    b = int(spec.get("blur_px", 5)) | 1
    return cv2.GaussianBlur(bh, (b, b), 0)


def threshold_mask(bgr, spec):
    mask = (darkness_map(bgr, spec) > spec.get("threshold", 15)).astype(np.uint8) * 255
    c = int(spec.get("close_px", 7)) | 1
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c, c)))


def detect_blobs(frame, spec, roi=None, area=DOT_AREA_PX, min_circ=MIN_CIRCULARITY):
    """Return (N,2) sub-pixel centroids [px] (darkness-weighted), (N,) areas, and the mask
    of the search box."""
    x0 = y0 = 0
    if roi is not None:
        x0, y0, w, h = [int(v) for v in roi]
        frame = frame[y0:y0 + h, x0:x0 + w]
    mask = threshold_mask(frame, spec)
    dark = darkness_map(frame, spec)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts, areas = [], []
    for c in contours:
        a, p = cv2.contourArea(c), cv2.arcLength(c, True)
        if not (area[0] <= a <= area[1]) or p == 0 or 4 * np.pi * a / p ** 2 < min_circ:
            continue
        x, y, w, h = cv2.boundingRect(c)
        inside = np.zeros((h, w), np.uint8)
        cv2.drawContours(inside, [c - [x, y]], -1, 1, -1)
        m = cv2.moments(dark[y:y + h, x:x + w].astype(np.float32) * inside)
        if m["m00"] <= 0:
            continue
        pts.append((m["m10"] / m["m00"] + x + x0, m["m01"] / m["m00"] + y + y0))
        areas.append(a)
    return np.array(pts, float).reshape(-1, 2), np.array(areas), mask


def local_centroid(frame, p, r_px, spec=None, iters=3):
    """Darkness-weighted centre of one hole in a window of radius r_px around p.
    Returns (x, y, darkness) or (nan, nan, 0).  No threshold: the weights are the
    darkness above the window's 30th percentile, so the result moves smoothly."""
    spec = spec or DOT_DETECT
    if np.isnan(p).any():
        return np.nan, np.nan, 0.0
    pad = int(spec.get("kernel_px", 31)) // 2 + int(r_px) + 4
    H, W = frame.shape[:2]
    cx, cy = int(round(p[0])), int(round(p[1]))
    x0, y0, x1, y1 = cx - pad, cy - pad, cx + pad + 1, cy + pad + 1
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return np.nan, np.nan, 0.0
    dark = darkness_map(frame[y0:y1, x0:x1], spec).astype(np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    qx, qy = float(p[0]), float(p[1])
    s = 0.0
    for _ in range(iters):
        win = (xx - qx) ** 2 + (yy - qy) ** 2 <= r_px ** 2
        vals = dark[win]
        w = np.clip(vals - np.percentile(vals, 30), 0, None)
        s = float(w.sum())
        if s <= 0:
            return np.nan, np.nan, 0.0
        qx, qy = float((xx[win] * w).sum() / s), float((yy[win] * w).sum() / s)
    return qx, qy, s


def _lattice(p, i, j, tol_px):
    """Holes on the line through p[i], p[j], at multiples of |p[j] - p[i]| from p[i].
    Returns {k: index} (one point per lattice node), direction u, origin, pitch."""
    d = p[j] - p[i]
    pitch = float(np.linalg.norm(d))
    u = d / pitch
    nrm = np.array([-u[1], u[0]])
    q = p - p[i]
    near = np.nonzero(np.abs(q @ nrm) < tol_px)[0]
    t = q[near] @ u
    k = np.round(t / pitch)
    ok = np.abs(t - k * pitch) < 0.15 * pitch
    nodes = {}
    for kk, tt, idx in zip(k[ok].astype(int), t[ok], near[ok]):
        if kk not in nodes or abs(tt - kk * pitch) < abs(q[nodes[kk]] @ u - kk * pitch):
            nodes[kk] = idx
    return nodes, u, p[i], pitch


def _best_lattice(p, pitch0, tol_px, banned=()):
    """The line of evenly spaced points (spacing ~pitch0) with the most nodes."""
    banned = set(banned)
    best = ({}, None, None, None)
    dist = cdist(p, p)
    for i, j in zip(*np.nonzero((dist > 0.75 * pitch0) & (dist < 1.3 * pitch0))):
        if i > j or i in banned or j in banned:
            continue
        nodes, u, o, pitch = _lattice(p, i, j, tol_px)
        ks = sorted(nodes)
        # longest run of nodes with at most one empty node between neighbours
        runs, cur = [], [ks[0]]
        for a, b in zip(ks[:-1], ks[1:]):
            if b - a <= 2:
                cur.append(b)
            else:
                runs.append(cur)
                cur = [b]
        runs.append(cur)
        run = max(runs, key=len)
        if len(run) > len(best[0]):
            best = ({k: nodes[k] for k in run}, u, o, pitch)
    return best


def select_holes(frame, cand, ppm):
    """Frame 0: pick the finger's holes among the candidate blobs - two straight rows of
    evenly spaced holes (DOT_SPACING_MM) that meet at the apex.  Rows found with a hole
    missing (no candidate at a lattice node) are completed by a local darkness search.
    Returns (N,2) hole positions and a dict with diagnostics."""
    pitch0 = (DOT_SPACING_MM or 10.0) * ppm
    tol = LINE_TOL_MM * ppm
    r = LOCAL_WIN_MM * ppm
    per_row = (N_DOTS + 1) // 2                           # 13 = 12 + the shared apex
    rows = []
    banned = []
    for _ in range(2):
        nodes, u, o, pitch = _best_lattice(cand, pitch0, tol, banned)
        if len(nodes) < 3:
            break
        ks = sorted(nodes)
        found = {k: cand[nodes[k]] for k in ks}
        dark = np.median([local_centroid(frame, q, r)[2] for q in found.values()])

        def predict(k):                                   # position of node k, fitted on
            kk = np.array(sorted(found), float)           # all holes found so far
            P = np.array([found[int(v)] for v in kk])
            return np.array([np.polyval(np.polyfit(kk, P[:, c], 1), k) for c in (0, 1)])

        for k in range(ks[0], ks[-1] + 1):                # fill empty nodes inside the row
            if k not in found:
                x, y, s = local_centroid(frame, predict(k), r)
                if s > 0.4 * dark:
                    found[k] = np.array([x, y])
        grown = True                                      # missing holes at the row ends
        while grown and len(found) < per_row:
            grown = False
            lo, hi = min(found), max(found)
            for k in (lo - 1, hi + 1):
                if len(found) >= per_row:
                    break
                x, y, s = local_centroid(frame, predict(k), r)
                if s > 0.4 * dark:
                    found[k] = np.array([x, y])
                    grown = True
        rows.append(np.array([found[k] for k in sorted(found)]))
        banned += list(nodes.values())
    info = {"rows": [len(r) for r in rows], "pitch_px": pitch0}
    if len(rows) < 2:
        return np.concatenate(rows) if rows else np.zeros((0, 2)), info
    a, b = rows
    # shared apex: a point of row b that coincides with one of row a is the same hole
    # (holes of the two rows next to the apex are only ~3.5 mm apart: keep this tight)
    allp = list(a)
    for q in b:
        if np.min(np.linalg.norm(a - q, axis=1)) > 0.12 * pitch0:
            allp.append(q)
    return np.array(allp), info


def find_initial_holes(frame, roi=None, seeds=None):
    """Board and holes in the first frame.  Returns dict(p0, dark0, cand, board, ppm,
    info) - p0 is None when the holes could not be found.  seeds: optional (N_DOTS, 2)
    frame-0 hole positions [px] ("holes" in VIDEO.roi.json, e.g. copied from another run
    with the same camera and finger) used instead of the row search; each seed is refined
    by the local centroid."""
    ids, px = find_board(frame)
    ppm = px_per_mm(ids, px) if len(ids) >= 6 else None
    cand, areas, mask = detect_blobs(frame, DOT_DETECT, roi)
    # holes next to a dark edge merge with it at a low threshold and come out separately
    # at a higher one: pool the candidates of several thresholds
    thr = DOT_DETECT.get("threshold", 15)
    for f in (1.6, 2.4):
        c2 = detect_blobs(frame, dict(DOT_DETECT, threshold=thr * f), roi)[0]
        if len(c2):
            far = cdist(c2, cand).min(1) > 4 if len(cand) else np.ones(len(c2), bool)
            cand = np.vstack([cand, c2[far]])
    out = {"board": (ids, px), "ppm": ppm, "cand": cand, "mask": mask, "p0": None,
           "dark0": None, "info": {}}
    if ppm is None:
        out["info"]["error"] = f"board not found ({len(ids)} corners)"
        return out
    if seeds is not None and len(seeds) == N_DOTS:
        p0 = np.asarray(seeds, float)
        out["info"] = {"rows": "seeded", "pitch_px": None}
        r = LOCAL_WIN_MM * ppm
        for _ in range(3):                    # walk each seed onto its hole
            p0 = np.array([local_centroid(frame, q, r)[:2] for q in p0])
    else:
        p0, info = select_holes(frame, cand, ppm)
        out["info"] = info
    if len(p0) != N_DOTS:
        out["info"]["error"] = (f"found {len(p0)} holes in two evenly spaced rows "
                                f"{out['info'].get('rows')}, expected N_DOTS = {N_DOTS}")
        out["p0"] = p0
        return out
    # refine every hole with the same local centroid that is used for tracking
    r = LOCAL_WIN_MM * ppm
    ref = np.array([local_centroid(frame, q, r) for q in p0])
    good = ref[:, 2] > 0
    p0 = np.where(good[:, None], ref[:, :2], p0)
    out.update(p0=p0, dark0=ref[:, 2])
    return out


def _line(p):
    """Total-least-squares line through points: centroid, unit direction."""
    c = p.mean(0)
    return c, np.linalg.svd(p - c, full_matrices=False)[2][0]


def _line_dist(p, line):
    c, d = line
    q = np.atleast_2d(p) - c
    return np.abs(q[:, 0] * d[1] - q[:, 1] * d[0])


def assign_slopes(p_mm):
    """Split the holes of the "^" into the contact slope and the rear slope.

    The lower half of the holes is clearly split into left and right (largest gap across
    the finger); a line is fitted to each side, then every hole is assigned to the nearer
    line until nothing changes.  The top hole is a shared apex ("A") if it lies on both
    lines.  Each slope is numbered from the base: C1..Cn, R1..Rm.
    Returns the order of the input points, their labels, and the polyline through them
    (contact base -> apex -> rear base) as indices into the ordered list."""
    p = np.asarray(p_mm, float)
    n = len(p)
    a = np.asarray(TIP_DIRECTION, float)
    a /= np.linalg.norm(a)
    right = np.array([a[1], -a[0]])                 # right when looking from base to apex
    s, q = p @ a, p @ right
    top = int(np.argmax(s))
    rest = np.array([i for i in range(n) if i != top])
    if len(rest) < 4:
        raise RuntimeError("need at least 2 holes on each slope")
    low = rest[s[rest] <= np.median(s[rest])]
    o = low[np.argsort(q[low])]
    cut = int(np.argmax(np.diff(q[o]))) + 1
    lr, ll = _line(p[o[cut:]]) if len(o) - cut >= 2 else None, _line(p[o[:cut]]) if cut >= 2 else None
    if lr is None or ll is None:                    # too few low holes on one side: split by q
        side = q[rest] > np.median(q[rest])
    else:
        side = _line_dist(p[rest], lr) < _line_dist(p[rest], ll)   # True = right-hand slope
    for _ in range(20):
        if side.sum() < 2 or (~side).sum() < 2:
            raise RuntimeError("could not split the holes into two slopes - check TIP_DIRECTION")
        lr, ll = _line(p[rest[side]]), _line(p[rest[~side]])
        new = _line_dist(p[rest], lr) < _line_dist(p[rest], ll)
        if np.array_equal(new, side):
            break
        side = new
    lr, ll = _line(p[rest[side]]), _line(p[rest[~side]])
    dr, dl = float(_line_dist(p[top], lr)[0]), float(_line_dist(p[top], ll)[0])
    apex_shared = max(dr, dl) < APEX_TOL_MM
    right_idx, left_idx = list(rest[side]), list(rest[~side])
    if not apex_shared:
        (right_idx if dr < dl else left_idx).append(top)
    contact, rear = (right_idx, left_idx) if CONTACT_SIDE == "right" else (left_idx, right_idx)
    contact = sorted(contact, key=lambda i: s[i])
    rear = sorted(rear, key=lambda i: s[i])
    order = contact + ([top] if apex_shared else []) + rear
    labels = ([f"C{k + 1}" for k in range(len(contact))] + (["A"] if apex_shared else [])
              + [f"R{k + 1}" for k in range(len(rear))])
    nc = len(contact)
    poly = list(range(nc)) + ([nc] if apex_shared else []) + \
        list(range(len(order) - 1, len(order) - 1 - len(rear), -1))
    return {"order": np.array(order), "labels": labels, "poly": np.array(poly),
            "apex_shared": bool(apex_shared), "n_contact": nc, "n_rear": len(rear)}


def slope_groups(labels):
    """Indices of the contact slope, rear slope and all holes."""
    lab = [str(x) for x in labels]
    apex = [i for i, l in enumerate(lab) if l == "A"] if INCLUDE_APEX_IN_SLOPES else []
    return {"contact": [i for i, l in enumerate(lab) if l.startswith("C")] + apex,
            "rear": [i for i, l in enumerate(lab) if l.startswith("R")] + apex,
            "all": list(range(len(lab)))}


def spacing_check(ref_mm, labels, D_eff, gap):
    """Measured hole pitch vs DOT_SPACING_MM -> scale in the dot plane and the g it implies.
    measured = true * (D - g_set) / (D - g_true)  ->  g_true = D - (D - g_set) / scale"""
    if not DOT_SPACING_MM:
        return None
    sp = []
    for pre in ("C", "R"):
        idx = [i for i, l in enumerate(labels) if str(l).startswith(pre)]
        dd = np.linalg.norm(np.diff(ref_mm[idx], axis=0), axis=1)
        sp += dd[np.isfinite(dd)].tolist()
    if len(sp) < 2:
        return None
    sp = np.array(sp)
    s = float(np.median(sp) / DOT_SPACING_MM)
    return {"pitch_median_mm": float(np.median(sp)), "pitch_min_mm": float(sp.min()),
            "pitch_max_mm": float(sp.max()), "pitch_nominal_mm": DOT_SPACING_MM,
            "scale_measured_over_nominal": s, "implied_gap_mm": float(D_eff - (D_eff - gap) / s),
            "gap_used_mm": gap}


# =============================================================================
# Section 4 - video pass (hole tracking, board, stage)
# =============================================================================

def roi_file(video):
    return os.path.splitext(video)[0] + ".roi.json"


def default_roi_file(video):
    return os.path.join(os.path.dirname(os.path.abspath(video)), "default.roi.json")


def load_rois(video, key):
    """Entry of VIDEO.roi.json, else of default.roi.json in the folder: "dots" (search
    box [x, y, w, h] for the holes), "stage" (box on a part that moves with the stage),
    "holes" (frame-0 hole positions [px] used as seeds)."""
    r = {}
    for f in (default_roi_file(video), roi_file(video)):        # own file overrides
        if os.path.exists(f):
            with open(f) as fh:
                r.update(json.load(fh))
    return r.get(key)


def match_template(frame, tmpl, box, search_px):
    """Sub-pixel shift (dx, dy) of template tmpl (green channel, taken at box = x, y, w, h
    in frame 0) in this frame, searched +-search_px along x and +-25 px along y, and the
    match score (1 = identical)."""
    H, W = frame.shape[:2]
    x, y, w, h = box
    sx0, sy0 = max(0, x - search_px), max(0, y - 25)
    sx1, sy1 = min(W, x + w + search_px), min(H, y + h + 25)
    res = cv2.matchTemplate(np.ascontiguousarray(frame[sy0:sy1, sx0:sx1, 1]).astype(np.float32),
                            tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (px, py) = cv2.minMaxLoc(res)

    def sub(a, i):                                   # parabola through the peak
        if 0 < i < len(a) - 1:
            d = a[i - 1] - 2 * a[i] + a[i + 1]
            return i + (0.5 * (a[i - 1] - a[i + 1]) / d if d != 0 else 0.0)
        return float(i)
    return sx0 + sub(res[py, :], px) - x, sy0 + sub(res[:, px], py) - y, float(score)


def fit_frame(frame):
    """Upscale a frame that is narrower than WORK_WIDTH_PX (see Section 1)."""
    if frame is None or not WORK_WIDTH_PX or frame.shape[1] >= 0.95 * WORK_WIDTH_PX:
        return frame
    f = WORK_WIDTH_PX / frame.shape[1]
    return cv2.resize(frame, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)


def find_stage_box(first):
    """Stage box [x, y, w, h] in frame 0 from the STAGE_TEMPLATE picture, and the match
    score; (None, score) when the file is missing or the part is not found."""
    path = resolve(STAGE_TEMPLATE) if STAGE_TEMPLATE else None
    if not path or not os.path.exists(path):
        return None, 0.0
    tmpl = cv2.imread(path)
    if tmpl is None:
        return None, 0.0
    best = (-1.0, None)
    g = first[:, :, 1]
    for s in (0.94, 0.97, 1.0, 1.03, 1.06):          # camera distance varies a little
        t = cv2.resize(tmpl[:, :, 1], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        # coarse search at 1/4 resolution, then refine at full resolution around the peak
        q = 0.25
        res = cv2.matchTemplate(cv2.resize(g, None, fx=q, fy=q, interpolation=cv2.INTER_AREA),
                                cv2.resize(t, None, fx=q, fy=q, interpolation=cv2.INTER_AREA),
                                cv2.TM_CCOEFF_NORMED)
        _, _, _, (cx, cy) = cv2.minMaxLoc(res)
        x0, y0 = max(0, int(cx / q) - 12), max(0, int(cy / q) - 12)
        win = g[y0:y0 + t.shape[0] + 24, x0:x0 + t.shape[1] + 24]
        if win.shape[0] < t.shape[0] or win.shape[1] < t.shape[1]:
            continue
        res = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED)
        _, sc, _, (px, py) = cv2.minMaxLoc(res)
        if sc > best[0]:
            best = (float(sc), [x0 + px, y0 + py, t.shape[1], t.shape[0]])
    if best[1] is None or best[0] < STAGE_TEMPLATE_MIN_SCORE:
        return None, max(best[0], 0.0)
    return best[1], best[0]


class HoleSetupError(RuntimeError):
    """Frame 0 did not give N_DOTS holes; carries the frame-0 result for the check image."""

    def __init__(self, msg, init, frame):
        super().__init__(msg)
        self.init, self.frame = init, frame


def read_video(video):
    """Single pass over the video: holes (local centroid tracking), board corners, stage
    part, time stamps."""
    roi_dots = load_rois(video, "dots")
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video} (convert it to H.264 mp4 if needed)")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first = cap.read()
    if not ok:
        raise RuntimeError(f"no frames could be read from {video}")
    if first.shape[1] < 0.95 * WORK_WIDTH_PX:
        print(f"        video is {first.shape[1]} px wide: upscaled to {WORK_WIDTH_PX} px")
    first = fit_frame(first)
    init = find_initial_holes(first, roi_dots, load_rois(video, "holes"))
    if init["info"].get("error"):
        cap.release()
        raise HoleSetupError(f"frame 0: {init['info']['error']}. See check_frame0.png; "
                             f"`check` shows the candidates.", init, first)
    ppm, p0 = init["ppm"], init["p0"]
    r_px = LOCAL_WIN_MM * ppm
    step_px = LOCAL_MAX_STEP_MM * ppm * FRAME_STEP
    broi = board_roi(init["board"][1], first.shape, 30 * ppm)   # board + 3 squares
    stage_box = load_rois(video, "stage")
    if not stage_box:
        stage_box, sc = find_stage_box(first)
        if not stage_box:
            cap.release()
            raise RuntimeError(f"stage part ({STAGE_TEMPLATE}) not found in frame 0 (match "
                               f"{sc:.2f}): `pick` a 'stage' box")
        print(f"        stage part found at x {stage_box[0]}, y {stage_box[1]} (match {sc:.2f})")
    sx, sy, sw, sh = [int(v) for v in stage_box]
    stage_box = (sx, sy, sw, sh)
    stage_tmpl = np.ascontiguousarray(first[sy:sy + sh, sx:sx + sw, 1]).astype(np.float32)
    stage_search = int((max(DESIGN_STROKE_MM, MAX_TEST_STROKE_MM) + 8) * ppm)
    n = len(p0)
    dist0 = cdist(p0, p0)
    neighbours = np.argsort(dist0, axis=1)[:, 1:]
    hist, dark_hist = [], []
    last, seen = p0.copy(), np.zeros(n, int)       # last visible position / frame index
    t, boards, stage = [], [], []
    i, t_start, frame = 0, time.time(), first
    while ok:
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if i % FRAME_STEP == 0:
            k = len(t)
            t.append(ms / 1000.0 if ms > 0 or i == 0 else i / fps)
            pos = np.full((n, 2), np.nan)
            drk = np.zeros(n)
            visible_prev = seen == k - 1 if k else np.ones(n, bool)
            for h in range(n):
                pred = last[h]
                if k and not visible_prev[h]:          # hidden: move with a neighbour
                    nb = [j for j in neighbours[h] if visible_prev[j]
                          and not np.isnan(hist[seen[h]][j, 0])]
                    if nb:
                        pred = last[h] + (last[nb[0]] - hist[seen[h]][nb[0]])
                x, y, s = local_centroid(frame, pred, r_px)
                ratio = s / init["dark0"][h] if init["dark0"][h] > 0 else 0
                jump = (k and visible_prev[h]
                        and np.hypot(x - last[h][0], y - last[h][1]) > step_px)
                if LOCAL_DARK_RANGE[0] <= ratio <= LOCAL_DARK_RANGE[1] and not jump:
                    pos[h] = (x, y)
                    last[h], seen[h] = (x, y), k
                drk[h] = ratio
            hist.append(pos)
            dark_hist.append(drk)
            stage.append(match_template(frame, stage_tmpl, stage_box, stage_search))
            if k % BOARD_EVERY == 0:
                b = find_board(frame, broi)
                if len(b[0]) < MIN_CORNERS:                # lost: search the whole frame
                    b = find_board(frame)
                    if len(b[0]) >= MIN_CORNERS:
                        broi = board_roi(b[1], frame.shape, 30 * ppm)
                boards.append(b)
            else:
                boards.append(None)
            if k % 50 == 0:
                progress(i, n_total, t_start)
        i += 1
        ok, frame = cap.read()
        frame = fit_frame(frame) if ok else frame
    cap.release()
    print()
    t = np.array(t)
    if len(t) > 1 and np.any(np.diff(t) <= 0):          # broken time stamps -> use fps
        t = np.arange(len(t)) * FRAME_STEP / fps
    return {"t": t, "init": init, "boards": boards, "first": first, "fps": fps,
            "size": (first.shape[1], first.shape[0]),
            "stage_px": np.array(stage, float).reshape(-1, 3),
            "pos_px": np.stack(hist), "darkness": np.stack(dark_hist)}


def dot_boxes(pts_px, margin_px):
    """Exclusion box (x0, y0, x1, y1): the holes' full path + margin."""
    p = np.asarray(pts_px, float).reshape(-1, 2)
    p = p[~np.isnan(p).any(1)]
    return [(*(p.min(0) - margin_px), *(p.max(0) + margin_px))] if len(p) else []


def progress(i, n, t0):
    el = time.time() - t0
    if n > 0 and i > 0:
        eta = el / i * (n - i)
        print(f"\r        frame {i}/{n}  ({100 * i / n:4.1f} %, ~{eta:4.0f} s left)   ",
              end="", flush=True)
    else:
        print(f"\r        frame {i}", end="", flush=True)


# =============================================================================
# Section 5 - DAQ data, sync, onset detection, stiffness
# =============================================================================

_UNITS = {"time": {"s": 1.0, "sec": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "min": 60.0},
          "disp": {"mm": 1.0, "um": 1e-3, "µm": 1e-3, "μm": 1e-3, "micron": 1e-3,
                   "m": 1e3, "cm": 10.0},
          "force": {"n": 1.0, "kn": 1e3, "mn": 1e-3, "g": 9.80665e-3, "kg": 9.80665}}
_KEYS = {"force": ("force", "load", "kraft", "newton", "[n]", "(n)"),
         "time": ("time", "zeit", "tid", "[s]", "(s)", "[ms]", "(ms)", "sec"),
         "disp": ("disp", "pos", "stroke", "travel", "dist", "ext", "stage", "[mm]",
                  "(mm)", "[um]", "(um)", "µm")}


def _numeric(col):
    if col.dtype == object or str(col.dtype).startswith("str"):
        col = col.astype(str).str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(col, errors="coerce")


def _unit_scale(key, name):
    m = re.search(r"[\[\(]\s*([^\]\)]+?)\s*[\]\)]", str(name))
    unit = m.group(1).lower() if m else None
    if unit is None:
        low = str(name).lower()
        for u in sorted(_UNITS[key], key=len, reverse=True):
            if re.search(rf"(^|[_\s]){re.escape(u)}$", low):
                unit = u
                break
    return _UNITS[key].get(unit, 1.0), unit


def load_daq(path, verbose=True):
    """Read the DAQ file -> t [s] from 0, stage displacement [mm], force [N]."""
    sep = None                              # ';' or tab win over ',' (decimal commas)
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            if line.strip() and not line.lstrip().startswith("#"):
                sep = ";" if ";" in line else "\t" if "\t" in line else None
                break
    df = pd.read_csv(path, sep=sep, engine="python", comment="#")
    df.columns = [str(c).strip() for c in df.columns]
    try:                                    # header row is numbers -> there is no header
        [float(c.replace(",", ".")) for c in df.columns]
        df = pd.read_csv(path, sep=sep, engine="python", comment="#", header=None)
        df.columns = [f"col{i}" for i in range(df.shape[1])]
    except ValueError:
        pass
    cols = list(df.columns)
    num = {c: _numeric(df[c]) for c in cols}
    num_cols = [c for c in cols if num[c].notna().mean() > 0.9]
    chosen = {}
    for key in ("force", "time", "disp"):
        c = DAQ_COLUMNS.get(key, "auto")
        if c is None:
            continue
        if isinstance(c, int):
            chosen[key] = cols[c]
        elif c != "auto":
            if c not in cols:
                raise RuntimeError(f"{os.path.basename(path)}: column '{c}' not found. "
                                   f"Columns are {cols}. Fix DAQ_COLUMNS in Section 1.")
            chosen[key] = c
        else:
            hits = [x for x in num_cols if x not in chosen.values()
                    and any(k in x.lower() for k in _KEYS[key])]
            if hits:
                chosen[key] = hits[0]
    wanted = [k for k in ("time", "disp", "force") if DAQ_COLUMNS.get(k, "auto") is not None]
    left = [k for k in wanted if k not in chosen]
    free = [c for c in num_cols if c not in chosen.values()]
    if "time" in left and len(free) < len(left):   # e.g. LabVIEW export: no time column
        left.remove("time")
    if left and len(free) == len(left):     # unnamed columns: take them in order
        chosen.update(dict(zip(left, free)))
    elif left:
        raise RuntimeError(f"{os.path.basename(path)}: could not tell which column is "
                           f"{left}. Columns are {cols}. Set DAQ_COLUMNS in Section 1.")
    out, units = {}, {}
    for key in chosen:
        sc = DAQ_SCALE.get(key, "auto")
        unit = None
        if sc == "auto":
            sc, unit = _unit_scale(key, chosen[key])
        out[key] = num[chosen[key]].to_numpy(float) * sc
        units[key] = f"'{chosen[key]}' x {sc:g}" + (f" (unit {unit})" if unit else "")
    time_known = True
    if "time" not in out:                    # sample index; the timing comes from the video
        out["time"] = np.arange(len(df), dtype=float)
        units["time"] = "none -> timing from the video"
        time_known = False
    t, disp, force = out["time"], out["disp"], out["force"]
    ok = np.isfinite(t) & np.isfinite(disp) & np.isfinite(force)
    t, disp, force = t[ok], disp[ok], force[ok]
    o = np.argsort(t, kind="stable")
    t, disp, force = t[o], disp[o], force[o]
    if verbose:
        span = f"{t[-1] - t[0]:.1f} s" if time_known else f"{len(t)} samples"
        print(f"        DAQ columns: time {units['time']}, disp {units['disp']}, "
              f"force {units['force']}; {len(t)} samples, {span}")
    rng = np.ptp(disp)
    if rng > 200 and DAQ_SCALE.get("disp") == "auto":
        print(f"        WARNING: stage moves {rng:.0f} 'mm' - is it in um? Set DAQ_SCALE['disp'].")
    if rng < 0.5:
        print(f"        WARNING: stage moves only {rng:.3f} mm - wrong column or unit?")
    return t - t[0], disp, force, time_known


def ramp_events(t, y, merge_gap, win, smooth=1, min_frac=0.05):
    """Starts and ends of the ramps of a ramp-and-hold signal (stage position, or hole
    motion).  Each ramp's middle part (20-80 % of its step) is fitted with a line and
    intersected with the levels of the holds before and after it, so the times are
    sub-sample.  t, merge_gap and win in the signal's own time unit.
    Returns a list of (t_start, t_end, step)."""
    y = np.asarray(y, float).copy()
    bad = np.isnan(y)
    if bad.all():
        return []
    if bad.any():
        y[bad] = np.interp(t[bad], t[~bad], y[~bad])
    ys = np.convolve(y, np.ones(smooth) / smooth, mode="same") if smooth > 1 else y
    dy = np.abs(np.gradient(ys, t))
    thr = 0.3 * np.percentile(dy, 99)
    mv = dy > thr
    idx = np.nonzero(mv)[0]
    if not len(idx):
        return []
    segs, a, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if t[i] - t[p] > merge_gap:
            segs.append((a, p))
            a = i
        p = i
    segs.append((a, p))
    rng = np.ptp(ys)
    events = []
    for n, (a, b) in enumerate(segs):
        lo_lim = t[segs[n - 1][1]] if n > 0 else -np.inf
        hi_lim = t[segs[n + 1][0]] if n + 1 < len(segs) else np.inf
        before = (t >= max(t[a] - win, lo_lim)) & (t < t[a])
        after = (t > t[b]) & (t <= min(t[b] + win, hi_lim))
        if before.sum() < 2 or after.sum() < 2:
            continue
        lb, la = np.median(y[before]), np.median(y[after])
        step = la - lb
        if abs(step) < min_frac * rng:
            continue
        frac = (y - lb) / step
        mid = (t >= t[a] - win) & (t <= t[b] + win) & (frac > 0.2) & (frac < 0.8)
        if mid.sum() < 3:
            continue
        q, c = np.polyfit(t[mid], y[mid], 1)
        events.append(((lb - c) / q, (la - c) / q, float(step)))
    return events


def sync_piecewise(t_vid, s_vid, fps, idx, disp):
    """DAQ without a time column, logged at an uneven rate (LabVIEW runs slower while the
    stage moves): give every DAQ sample its own video time.
      ramps : sample i gets the time at which the stage, tracked in the video (s_vid), is
              at the same fraction of the ramp as the DAQ position d(i)
      holds : times interpolated between the ramp ends, by sample number
      before the first / after the last ramp: the median sample period of the holds.
    Check: the stage position predicted from the DAQ vs the one measured in the video.
    Returns (t_daq_seconds in video time, info)."""
    d = disp - disp[0]
    if d[np.argmax(np.abs(d))] < 0:
        d = -d
    ev_d = ramp_events(idx, d, merge_gap=4, win=10)
    sm = max(3, int(0.08 * fps))
    ev_v = ramp_events(t_vid, s_vid, merge_gap=0.4, win=1.0, smooth=sm)
    if ev_v and ev_d and np.sign(ev_v[0][2]) != np.sign(ev_d[0][2]):
        s_vid = -s_vid
        ev_v = ramp_events(t_vid, s_vid, merge_gap=0.4, win=1.0, smooth=sm)
    n = 0
    while n < min(len(ev_d), len(ev_v)) and np.sign(ev_d[n][2]) == np.sign(ev_v[n][2]):
        n += 1
    if n < 1:
        raise RuntimeError(f"sync: {len(ev_d)} stage ramps in the DAQ file, {len(ev_v)} in the "
                           f"video stage track - no common ramp")
    ss = np.convolve(s_vid, np.ones(sm) / sm, mode="same")
    ki, kt = [], []                                       # knots: sample number -> video time
    lv_d, lv_v = [], []                                   # hold levels, for the scale check
    for k in range(n):
        (ai, bi, _), (at, bt, _) = ev_d[k], ev_v[k]
        lb_d = np.median(d[(idx >= ai - 10) & (idx < ai)])
        la_d = np.median(d[(idx > bi) & (idx <= bi + 10)])
        lb_v = np.median(s_vid[(t_vid >= at - 1.0) & (t_vid < at)])
        la_v = np.median(s_vid[(t_vid > bt) & (t_vid <= bt + 1.0)])
        lv_d += [lb_d, la_d]
        lv_v += [lb_v, la_v]
        win = (t_vid >= at - 0.3) & (t_vid <= bt + 0.3)
        fv = (ss[win] - lb_v) / (la_v - lb_v)
        fv = np.maximum.accumulate(fv) + np.arange(win.sum()) * 1e-9   # strictly increasing
        sel = (idx > ai) & (idx < bi)
        fd = (d[sel] - lb_d) / (la_d - lb_d)
        inner = (fd > 0.03) & (fd < 0.97)
        ki += [ai] + list(idx[sel][inner]) + [bi]
        kt += [at] + list(np.interp(fd[inner], fv, t_vid[win])) + [bt]
    ki, kt = np.array(ki), np.array(kt)
    o = np.argsort(ki)
    ki, kt = ki[o], np.maximum.accumulate(kt[o])
    holds = [(ev_v[k + 1][0] - ev_v[k][1]) / (ev_d[k + 1][0] - ev_d[k][1]) for k in range(n - 1)]
    period = float(np.median(holds)) if holds else (kt[-1] - kt[0]) / (ki[-1] - ki[0])
    t_sec = np.interp(idx, ki, kt)
    t_sec[idx < ki[0]] = kt[0] - (ki[0] - idx[idx < ki[0]]) * period
    t_sec[idx > ki[-1]] = kt[-1] + (idx[idx > ki[-1]] - ki[-1]) * period
    # check: stage position in the video predicted from the DAQ through this time map
    a, b = np.polyfit(lv_d, lv_v, 1)                       # px per mm (scale and offset)
    inv = (t_vid >= t_sec[0]) & (t_vid <= t_sec[-1])
    pred = a * np.interp(t_vid[inv], t_sec, d) + b
    err_mm = (s_vid[inv] - pred) / a
    moving = np.abs(np.gradient(pred, t_vid[inv])) > 0.2 * a   # > 0.2 mm/s
    speed = np.median(np.abs(np.gradient(pred, t_vid[inv]))[moving]) / a if moving.any() else np.nan
    e = err_mm[moving] if moving.any() else err_mm
    rates_ramp = [(ev_d[k][1] - ev_d[k][0]) / (ev_v[k][1] - ev_v[k][0]) for k in range(n)]
    info = {"method": "events-piecewise (stage tracked in the video)",
            "n_ramps_daq": len(ev_d), "n_ramps_video": len(ev_v), "n_ramps_used": n,
            "offset_s": float(t_sec[0]),
            "daq_rate_hz_ramps": [float(v) for v in rates_ramp],
            "daq_rate_hz_holds": [float(1 / v) for v in holds],
            "daq_rate_hz": float(1 / period),
            "stage_px_per_mm": float(a),
            "stage_check_rms_mm": float(np.sqrt(np.mean(e ** 2))),
            "stage_check_p99_mm": float(np.percentile(np.abs(e), 99)),
            "stage_check_max_mm": float(np.max(np.abs(e))),
            "stage_speed_mm_s": float(speed)}
    # the rms, not the maximum / 99th percentile: template glitches (e.g. a cable moving
    # through the stage box) are not a timing error; p99 and max are still reported
    worst_s = info["stage_check_rms_mm"] / speed if speed and np.isfinite(speed) else np.nan
    info.update(unload_check_s=float(worst_s), unload_check_frames=float(worst_s * fps / FRAME_STEP),
                rms_ms=float(info["stage_check_rms_mm"] / speed * 1000) if speed else np.nan,
                max_ms=float(worst_s * 1000), events=[])
    return t_sec, info


def hinge_fit(t, y, t0_lo, t0_hi, t_lo, t_hi, free_pre_slope=False):
    """Least-squares hinge y = a + b1*min(0, t - t0) + b2*max(0, t - t0) on [t_lo, t_hi],
    t0 searched in [t0_lo, t0_hi].  b1 = 0 unless free_pre_slope.  Returns (t0, a, b2)."""
    m = (t >= t_lo) & (t <= t_hi) & np.isfinite(y)
    tt, yy = t[m], y[m]
    if len(tt) < 5 or t0_hi <= t0_lo:
        return None

    def sse(t0):
        cols = [np.ones_like(tt), np.maximum(0.0, tt - t0)]
        if free_pre_slope:
            cols.append(np.minimum(0.0, tt - t0))
        X = np.stack(cols, 1)
        coef = np.linalg.lstsq(X, yy, rcond=None)[0]
        r = yy - X @ coef
        return float(r @ r), coef

    grid = np.linspace(t0_lo, t0_hi, 200)
    e = [sse(x)[0] for x in grid]
    i = int(np.argmin(e))
    fine = np.linspace(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)], 101)
    t0 = float(fine[int(np.argmin([sse(x)[0] for x in fine]))])
    coef = sse(t0)[1]
    return t0, float(coef[0]), float(coef[1])


def find_onset(t, y, noise, min_thr, t_start=None, t_end=None):
    """Start of the rise of y: threshold crossing, refined by a hinge fit
    (flat before the onset - e.g. the friction level - and rising after it)."""
    sel = np.isfinite(y)
    if t_start is not None:
        sel &= t >= t_start
    if t_end is not None:
        sel &= t <= t_end
    tt, yy = t[sel], y[sel]
    if len(tt) < 5:
        return None
    y_max = float(yy.max())
    thr = max(min_thr, 5 * noise, ONSET_FRACTION * y_max)
    if y_max <= thr:
        return None
    t_x = float(tt[np.argmax(yy > thr)])
    top = max(KNEE_TOP_FRACTION * y_max, 2 * thr)
    above = np.nonzero((yy >= top) & (tt >= t_x))[0]
    t_hi = float(tt[above[0]]) if len(above) else t_x + KNEE_WINDOW_S
    t_lo = max(t_x - KNEE_WINDOW_S, float(tt[0]))
    fit = hinge_fit(tt, yy, t_lo, t_x, t_lo, max(t_hi, t_x + 1e-6))
    t0, a, b = fit if fit else (t_x, 0.0, float("nan"))
    return {"t_onset": t0, "baseline": a, "slope": b, "threshold": thr, "t_cross": t_x}


def process_daq(t, disp, force):
    """Signs (loading = positive), resting force removed, indentation = stage travel from
    the start, force onset, phases."""
    moved = np.nonzero(np.abs(disp - disp[0]) > MOTION_START_MM)[0]
    i_move = int(moved[0]) if len(moved) else len(t) // 10
    pre = slice(0, max(i_move, 5))
    disp = disp - np.median(disp[pre])
    if disp[np.argmax(np.abs(disp))] < 0:
        disp = -disp
    rest = float(np.median(force[pre]))               # resting load of the set-up
    force = force - rest
    near_max =np.nonzero(disp >= disp.max() - HOLD_TOL_MM)[0]
    i_max, i_unload = int(near_max[0]), int(near_max[-1])
    seg = force[i_move:i_max + 1]
    if len(seg) and seg[np.argmax(np.abs(seg))] < 0:
        force = -force
    noise = float(np.std(force[pre])) if i_move >= 5 else 0.0
    # the contact can coincide with the start of the motion (finger touched at rest):
    # search from shortly before the motion starts
    t_search = max(float(t[0]), float(t[i_move]) - 1.0)
    on = find_onset(t, force, noise, CONTACT_FORCE_N, t_start=t_search, t_end=t[i_max])
    # the test starts at the neutral position (presser just touching)
    i_c = max(i_move - 1, 0)
    t_c = float(t[i_c])
    delta = disp.copy()
    on = on or {"t_onset": t_c, "threshold": float("nan")}
    onset_mm = float(np.interp(on["t_onset"], t, disp))
    # start of unloading as a sub-sample time (hinge on the displacement); the window
    # before the corner stays inside the hold, or the ramp before it biases the fit
    hold_s = float(t[i_unload] - t[i_max])
    pre = _pre_window(hold_s)
    fit = hinge_fit(t, disp, t[i_unload] - pre, t[i_unload] + 0.3,
                    t[i_unload] - pre, t[i_unload] + 0.6, free_pre_slope=True)
    t_unload = fit[0] if fit else float(t[i_unload])
    return {"t": t, "disp": disp, "force": force, "delta": delta, "i_move": i_move,
            "i_contact": i_c, "i_max": i_max, "i_unload": i_unload, "t_contact": t_c,
            "t_unload": t_unload, "hold_s": hold_s, "force_noise_N": noise,
            "contact_thr_N": on["threshold"], "force_onset_mm": onset_mm,
            "force_rest_N": rest}


def video_motion(t, pos_mm, fps):
    """Hole motion signal per frame and its onset.  Only holes that stay visible are
    used (a hole hidden by the presser would make the signal jump), and each hole's
    displacement is projected on its own peak displacement, so the signal is signed and
    has no noise floor (an RMS magnitude would round off the knee)."""
    n0 = int(np.clip(round(0.5 * fps / FRAME_STEP), 3, max(3, len(t) // 10)))
    ref = np.nanmedian(pos_mm[:n0], axis=0)
    u = pos_mm - ref
    miss = np.isnan(u[..., 0]).mean(0)
    keep = miss <= 0.01
    if keep.sum() < 2:
        keep = miss <= np.sort(miss)[min(1, len(miss) - 1)]
    u = u[:, keep]
    mag = np.sqrt(np.nanmean(np.sum(u ** 2, axis=2), axis=1))
    peak = mag >= 0.95 * np.nanmax(mag)
    U = np.nanmedian(u[peak], axis=0)                       # (n,2) peak displacement
    w = np.linalg.norm(U, axis=1)
    r = np.nansum(np.sum(u * U, axis=2), axis=1) / max(w.sum(), 1e-9)
    r[np.isnan(u[..., 0]).all(1)] = np.nan
    noise = float(np.nanstd(r[:max(n0, int(fps / FRAME_STEP))]))
    on = find_onset(t, r, noise, VIDEO_MOTION_MM)
    out = {"r": r, "noise": noise, "onset": on, "n_still": n0}
    if on is not None and on["t_cross"] <= t[min(n0, len(t) - 1)]:
        print("        WARNING: the holes move right at the start of the video - start "
              "recording BEFORE the stage moves")
    return out


def _pre_window(hold_s):
    """Fit window before the unloading corner: inside the hold at max stroke."""
    return float(np.clip(0.8 * hold_s, 0.3, 1.0)) if hold_s > 0.3 else 1.0


def stiffness(daq):
    d, f = daq["delta"], daq["force"]
    load = slice(daq["i_contact"], daq["i_max"] + 1)
    d, f = d[load], f[load]
    lo, hi = FIT_RANGE_MM[0], FIT_RANGE_MM[1] if FIT_RANGE_MM[1] is not None else d.max()
    m = (d >= lo) & (d <= hi)
    k, c = np.polyfit(d[m], f[m], 1)
    r2 = 1 - np.sum((f[m] - (k * d[m] + c)) ** 2) / np.sum((f[m] - f[m].mean()) ** 2)
    out = {"k_fit_N_per_mm": float(k), "fit_intercept_N": float(c), "fit_r2": float(r2),
           "fit_range_mm": [float(lo), float(hi)], "delta_max_mm": float(d.max()),
           "force_max_N": float(f.max())}
    order = np.argsort(d)
    for x in SECANT_AT_MM:
        if x <= d.max():
            fx = float(np.interp(x, d[order], f[order]))
            out[f"F_at_{x:g}mm_N"] = fx
            out[f"k_secant_{x:g}mm_N_per_mm"] = fx / x
    return out


# =============================================================================
# Section 6 - test names and analysing one test
# =============================================================================

def _num(s):
    return float(s.replace(",", ".").replace("p", "."))


def parse_name(stem):
    """FINGER_GEOMETRY_SIZE_OFFSET[_TAG] -> dict, or None if the name does not fit."""
    parts = stem.split("_")
    if len(parts) < 4:
        return None
    try:
        size, offset = _num(parts[2]), _num(parts[3])
    except ValueError:
        return None
    finger, geom = parts[0].upper(), parts[1].upper()
    size_txt = (f"Ø{size:g} mm" if geom in SIZE_IS_DIAMETER else f"{size:g} mm")
    off_txt = "on the centreline" if offset == 0 else f"offset {offset:+g} mm"
    tag = "_".join(parts[4:])
    scenario = f"{GEOMETRY_NAMES.get(geom, geom)} {size_txt}, {off_txt}" + (f" ({tag})" if tag else "")
    return {"name": stem, "finger": finger, "geom": geom, "size": size, "offset": offset,
            "tag": tag, "key": "_".join(parts[1:]).upper(), "scenario": scenario,
            "finger_label": FINGER_NAMES.get(finger, finger),
            "is_design": (geom, size, offset) == (DESIGN_CASE[0], float(DESIGN_CASE[1]),
                                                  float(DESIGN_CASE[2])) and not tag}


def map_all(pos_px, mappers, gap):
    return np.stack([px_to_mm(pos_px[f], mappers[f], gap) for f in range(len(pos_px))])


def analyze_test(test, outdir, calib_path=CALIB_FILE):
    video, daq_path = test["video"], test["daq"]
    os.makedirs(outdir, exist_ok=True)
    print("  [1/6] reading the video (holes, board)")
    try:
        V = read_video(video)
    except HoleSetupError as e:
        save_check_image(e.frame, e.init["p0"] if e.init["p0"] is not None else np.zeros((0, 2)),
                         None, e.init["board"], set(), [], None,
                         os.path.join(outdir, "check_frame0.png"), cand=e.init["cand"])
        raise
    calib = load_calib(calib_path, V["size"])
    print(f"        {len(V['t'])} frames at {V['fps']:.2f} fps; lens calibration: "
          f"{calib['file']} (rms {calib['rms_px']:.2f} px)")

    print("  [2/6] holes and slopes")
    init = V["init"]
    p0 = init["p0"]
    ids0, px0 = init["board"]
    ppm = init["ppm"]
    boxes0 = dot_boxes(p0, BOARD_EXCLUDE_MARGIN_MM * ppm)
    keep0 = outside(px0, boxes0)
    m0 = fit_mapper(ids0[keep0], px0[keep0], calib)
    if m0 is None:
        raise RuntimeError("too few board corners outside the finger region in frame 0 "
                           f"({keep0.sum()}); lower BOARD_EXCLUDE_MARGIN_MM")
    sl = assign_slopes(px_to_mm(p0, m0, GRID_TO_DOTS_MM))
    labels, poly = sl["labels"], sl["poly"]
    p0 = p0[sl["order"]]
    print(f"        contact slope {sl['n_contact']} holes, rear slope {sl['n_rear']}, "
          f"shared apex hole: {'yes' if sl['apex_shared'] else 'no'}")
    gate_px = LOCAL_WIN_MM * ppm
    pos_px = V["pos_px"][:, sl["order"]]
    hidden = np.isnan(pos_px[..., 0])
    print(f"        tracked (local centroid, window {gate_px:.1f} px); "
          f"{hidden.mean() * 100:.1f} % of samples hidden (e.g. behind the presser)")

    print("  [3/6] board / camera pose per frame")
    boxes = dot_boxes(pos_px, BOARD_EXCLUDE_MARGIN_MM * ppm)
    mappers, stable, n_fail = board_mappers(V["boards"], boxes, calib)
    mappers, n_pose_out = clean_mappers(mappers, p0, GRID_TO_DOTS_MM)
    if n_pose_out:
        print(f"        {n_pose_out} frames with an outlier camera pose replaced by a neighbour")
    motion_px = camera_motion_px(V["boards"], set(stable))
    D_eff = float(np.median([m["D"] for m in mappers]))
    fit_rms = float(np.median([m["fit_rms"] for m in mappers]))
    print(f"        {len(stable)} stable corners, fit rms {fit_rms:.3f} {mappers[0]['fit_unit']}, "
          f"{n_fail} frames without a fit, camera moved up to {motion_px:.2f} px, D = {D_eff:.1f} mm")
    gap = GRID_TO_DOTS_MM
    pos_mm = map_all(pos_px, mappers, gap)
    motion = video_motion(V["t"], pos_mm, V["fps"])
    ref0 = np.nanmedian(pos_mm[:motion["n_still"]], axis=0)
    spc = spacing_check(ref0, labels, D_eff, gap)
    if spc:
        print(f"        hole pitch {spc['pitch_median_mm']:.3f} mm (nominal {DOT_SPACING_MM:g}, "
              f"range {spc['pitch_min_mm']:.2f}-{spc['pitch_max_mm']:.2f}) -> implied g = "
              f"{spc['implied_gap_mm']:.2f} mm (set {gap:g})")

    print("  [4/6] DAQ file and sync")
    t_raw, disp_raw, force_raw, time_known = load_daq(daq_path)
    if time_known:
        raise RuntimeError("the sync expects the LabVIEW export without a time column")
    t_sec, sync = sync_piecewise(V["t"], V["stage_px"][:, 0], V["fps"], t_raw, disp_raw)
    tau = 0.0                                     # the DAQ is now on the video clock
    daq = process_daq(t_sec, disp_raw, force_raw)
    print(f"        synced on the stage tracked in the video ({sync['n_ramps_used']} ramps); "
          f"DAQ logged {', '.join(f'{v:.2f}' for v in sync['daq_rate_hz_ramps'])} samples/s "
          f"in the ramps, {', '.join(f'{v:.2f}' for v in sync['daq_rate_hz_holds'])} in the holds")
    print(f"        check, stage position video vs DAQ while moving: rms "
          f"{sync['stage_check_rms_mm'] * 1000:.0f} um (= {sync['unload_check_frames']:.1f} frames "
          f"at {sync['stage_speed_mm_s']:.2f} mm/s), 99 % within "
          f"{sync['stage_check_p99_mm'] * 1000:.0f} um, max {sync['stage_check_max_mm'] * 1000:.0f} um")
    if sync["unload_check_frames"] > 3:
        print("        WARNING: stage in video and DAQ disagree by more than 3 frames - "
              "look at overview.png (sync panel)")
    print(f"        zero = start of the test: resting force {daq['force_rest_N']:+.3f} N removed "
          f"(delta F); the force starts to rise {daq['force_onset_mm']:.2f} mm after the start")
    t_daq = V["t"] + tau

    print("  [5/6] mechanics")
    k = stiffness(daq)
    t_c, t_m, t_u = daq["t_contact"], daq["t"][daq["i_max"]], daq["t_unload"]
    delta_f = np.interp(t_daq, daq["t"], daq["delta"])
    disp_f = np.interp(t_daq, daq["t"], daq["disp"])
    force_f = np.interp(t_daq, daq["t"], daq["force"])
    loading = (t_daq >= t_c) & (t_daq <= t_m)
    hold = (t_daq > t_m) & (t_daq < t_u)
    unloading = (t_daq >= t_u) & (delta_f > 0)
    before = t_daq < t_c
    if not before.any():
        print("        WARNING: video starts after contact; frame 0 used as undeformed state")
        before = np.arange(len(t_daq)) == 0
    ref = np.nanmedian(pos_mm[before], axis=0)
    ref_px = np.nanmedian(pos_px[before], axis=0)
    print(f"        k_fit = {k['k_fit_N_per_mm']:.4f} N/mm (r^2 {k['fit_r2']:.4f}), "
          f"max indentation {k['delta_max_mm']:.2f} mm, max force {k['force_max_N']:.3f} N")
    if not loading.any():
        print("        WARNING: no video frame on the loading branch - check the sync")

    print("  [6/6] saving")
    np.savez(os.path.join(outdir, "results.npz"), t_video=V["t"], t_daq=t_daq, delta=delta_f,
             disp=disp_f, force=force_f, loading=loading, hold=hold, unloading=unloading,
             pos_mm=pos_mm, pos_px=pos_px, ref_mm=ref, ref_px=ref_px, labels=np.array(labels),
             poly=poly, gap=gap, fps=V["fps"], size=np.array(V["size"]), tau=tau,
             motion_r=motion["r"], daq_t=daq["t"], daq_disp=daq["disp"], daq_delta=daq["delta"],
             daq_force=daq["force"], i_contact=daq["i_contact"], i_max=daq["i_max"],
             i_unload=daq["i_unload"], **pack_mappers(mappers))
    cols = {"t_video_s": V["t"], "t_daq_s": t_daq, "stage_mm": disp_f, "indentation_mm": delta_f,
            "force_N": force_f, "loading": loading, "hold": hold, "unloading": unloading}
    for j, lab in enumerate(labels):
        cols[f"{lab}_x_mm"], cols[f"{lab}_y_mm"] = pos_mm[:, j, 0], pos_mm[:, j, 1]
        cols[f"{lab}_ux_mm"], cols[f"{lab}_uy_mm"] = pos_mm[:, j, 0] - ref[j, 0], pos_mm[:, j, 1] - ref[j, 1]
    pd.DataFrame(cols).to_csv(os.path.join(outdir, "tracks.csv"), index=False, encoding="utf-8-sig")
    summary = {"name": test["name"], "video": video, "daq": daq_path,
               "finger": test["finger"], "scenario": test["scenario"],
               "n_frames": int(len(V["t"])), "fps": V["fps"],
               "lens_calibration": calib["file"],
               "holes": {"labels": labels, "apex_shared": sl["apex_shared"],
                         "hidden_fraction": float(np.isnan(pos_px[..., 0]).mean()),
                         "hidden_fraction_per_hole": dict(zip(labels, np.isnan(pos_px[..., 0])
                                                              .mean(0).round(3).tolist())),
                         "search_radius_px": float(gate_px)},
               "board": {"stable_corners": len(stable), "fit_rms": fit_rms,
                         "fit_unit": mappers[0]["fit_unit"], "frames_without_fit": n_fail,
                         "camera_motion_px": motion_px, "px_per_mm_at_board": ppm},
               "camera_to_board_mm": D_eff, "gap_mm": gap, "pitch_check": spc,
               "sync": sync, "contact_threshold_N": daq["contact_thr_N"],
               "force_noise_N": daq["force_noise_N"],
               "force_rest_N": daq["force_rest_N"], "force_onset_mm": daq["force_onset_mm"], **k}
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    save_check_image(V["first"], p0, labels, V["boards"][0], set(stable), boxes, poly,
                     os.path.join(outdir, "check_frame0.png"))
    plot_test(outdir, test, V, daq, k, motion, pos_mm, ref, labels, poly, tau)
    return summary


# =============================================================================
# Section 7 - compare an enclosed test with its open reference
# =============================================================================

def load_result(d):
    r = dict(np.load(os.path.join(d, "results.npz")))
    r["labels"] = [str(s) for s in r["labels"]]
    with open(os.path.join(d, "summary.json"), encoding="utf-8") as fh:
        r["summary"] = json.load(fh)
    return r


def disp_curve(r, deltas, branch="loading"):
    """Hole displacements (len(deltas), n, 2) [mm] at the given indentations on one branch
    ("loading" includes the holds at intermediate and maximum stroke).  Frames with the
    same indentation (a hold) are averaged into one state.  NaN where a hole was not
    tracked around that indentation (no extrapolation, no interpolation across a hidden
    gap longer than MAX_INTERP_GAP_MM)."""
    deltas = np.atleast_1d(np.asarray(deltas, float))
    m = (r["loading"] | r["hold"]) if branch == "loading" else r[branch]
    d = np.round(r["delta"][m], 4)
    u = r["pos_mm"][m] - r["ref_mm"]
    o = np.argsort(d, kind="stable")
    d, u = d[o], u[o]
    out = np.full((len(deltas),) + r["ref_mm"].shape, np.nan)
    for i in range(u.shape[1]):
        v = ~np.isnan(u[:, i, 0])
        if v.sum() < 2:
            continue
        dv, inv = np.unique(d[v], return_inverse=True)      # average frames at equal delta
        cnt = np.bincount(inv)
        uv = np.stack([np.bincount(inv, weights=u[v, i, c]) / cnt for c in range(2)], 1)
        if len(dv) < 2:
            continue
        j = np.clip(np.searchsorted(dv, deltas), 1, len(dv) - 1)
        ok = (deltas >= dv[0]) & (deltas <= dv[-1]) & (dv[j] - dv[j - 1] <= MAX_INTERP_GAP_MM)
        for c in range(2):
            out[ok, i, c] = np.interp(deltas[ok], dv, uv[:, c])
    return out


def branch_max(r):
    """Deepest indentation of the loading branch (holds included) seen by a video frame."""
    return float(np.max(r["delta"][r["loading"] | r["hold"]]))


def residual_terms(u_ref, u_test):
    """Relative residual |u_test - u_ref| / |u_ref| over the holes valid in both, the
    RMS error [mm] and the number of holes used."""
    v = ~np.isnan(u_ref).any(1) & ~np.isnan(u_test).any(1)
    if not v.any():
        return np.nan, np.nan, 0
    num = float(np.sum((u_test[v] - u_ref[v]) ** 2))
    den = float(np.sum(u_ref[v] ** 2))
    rel = np.sqrt(num / den) if den > 0 else np.nan
    return rel, float(np.sqrt(num / v.sum())), int(v.sum())


def weighted_residual(u_ref, u_test, weights):
    """The optimizer's residual (fre_optimize_nonlinear.match_residual):
    sqrt(sum_f w_f sum_i |x_enc - x_open|^2) / sqrt(sum_f w_f sum_i |u_open|^2)."""
    num = den = 0.0
    for ur, ut, w in zip(u_ref, u_test, weights):
        v = ~np.isnan(ur).any(1) & ~np.isnan(ut).any(1)
        num += w * np.sum((ut[v] - ur[v]) ** 2)
        den += w * np.sum(ur[v] ** 2)
    return float(np.sqrt(num / den)) if den > 0 else float("nan")


def compare_pair(R, O, outdir):
    """R = reference (open) result, O = optimized result."""
    os.makedirs(outdir, exist_ok=True)
    common = [l for l in R["labels"] if l in O["labels"]]
    if set(common) != set(R["labels"]) or set(common) != set(O["labels"]):
        print(f"        WARNING: different holes in the two tests; comparing {common}")
    iR = [R["labels"].index(l) for l in common]
    iO = [O["labels"].index(l) for l in common]
    groups = slope_groups(common)
    dmax = min(branch_max(r) for r in (R, O))
    stroke = DESIGN_STROKE_MM if dmax >= DESIGN_STROKE_MM - 0.05 else dmax
    lv = [min(f * stroke, dmax) for f in OPTIMIZER_FRACS]
    # every RESIDUAL_STEP_MM plus the optimizer's fractions (30 / 70 / 100 % of the stroke)
    levels = np.unique(np.round(np.r_[np.arange(RESIDUAL_STEP_MM, dmax + 1e-6, RESIDUAL_STEP_MM),
                                      lv], 4))
    uR, uO = disp_curve(R, levels)[:, iR], disp_curve(O, levels)[:, iO]
    rows = []
    for li, x in enumerate(levels):
        frac = [f for f, v in zip(OPTIMIZER_FRACS, lv) if abs(v - x) < 1e-3]
        row = {"indentation_mm": float(x),
               "optimizer_fraction": frac[0] if frac else None}
        for g, idx in groups.items():
            rel, rms, n = residual_terms(uR[li, idx], uO[li, idx])
            row[f"{g}_residual"], row[f"{g}_rms_mm"], row[f"{g}_n_holes"] = rel, rms, n
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "residual_vs_indentation.csv"), index=False, encoding="utf-8-sig")
    uRo, uOo = disp_curve(R, lv)[:, iR], disp_curve(O, lv)[:, iO]
    combined = {g: weighted_residual(uRo[:, idx], uOo[:, idx], OPTIMIZER_WEIGHTS)
                for g, idx in groups.items()}
    at_design = None
    if dmax >= DESIGN_STROKE_MM - 0.05:
        a, b = disp_curve(R, [DESIGN_STROKE_MM])[0, iR], disp_curve(O, [DESIGN_STROKE_MM])[0, iO]
        at_design = {g: residual_terms(a[idx], b[idx])[0] for g, idx in groups.items()}
    out = {"reference": R["summary"]["name"], "optimized": O["summary"]["name"],
           "scenario": O["summary"]["scenario"], "labels": common,
           "common_max_indentation_mm": dmax,
           "combined_residual": combined, "combined_stroke_mm": stroke,
           "combined_fracs": list(OPTIMIZER_FRACS), "combined_weights": list(OPTIMIZER_WEIGHTS),
           "residual_at_design_stroke": at_design,
           "k_reference_N_per_mm": R["summary"]["k_fit_N_per_mm"],
           "k_optimized_N_per_mm": O["summary"]["k_fit_N_per_mm"],
           "k_ratio_opt_over_ref": O["summary"]["k_fit_N_per_mm"] / R["summary"]["k_fit_N_per_mm"],
           "per_mm": rows}
    with open(os.path.join(outdir, "compare.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=lambda v: None if v != v else v)
    plot_pair(outdir, R, O, iR, iO, common, lv, uRo, uOo, out)
    return out, df


# =============================================================================
# Section 8 - figures
# =============================================================================

C_REF, C_OPT = "#2a78d6", "#eb6834"          # reference (open) blue, optimized orange
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6",
          "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def _fd(delta, force, i_contact, i_unload=None):
    """Force-indentation curve from contact on, including the return stroke down to 0
    (PLOT_UNLOADING True, shows the hysteresis), or loading and holds only."""
    end = None if (PLOT_UNLOADING or i_unload is None) else int(i_unload) + 1
    d, f = np.asarray(delta)[int(i_contact):end], np.asarray(force)[int(i_contact):end]
    keep = d >= -0.2
    return d[keep], f[keep]


def _log_percent(ax):
    """Log y axis with plain labels at 1-2-5 steps (values already in %)."""
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    subs = (1.0, 2.0, 5.0) if hi / max(lo, 1e-12) > 8 else (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=subs))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def _shape(ax, xy, poly, **kw):
    p = xy[poly]
    ok = ~np.isnan(p).any(1)
    ax.plot(p[ok, 0], p[ok, 1], **kw)


def save_check_image(frame, pts, labels, board, stable, boxes, poly, path, cand=None):
    """Holes (red, labelled), orange shape line, board corners (green = used,
    orange = not used), excluded boxes (yellow), other candidate blobs (grey)."""
    img = frame.copy()
    k = max(img.shape[:2]) / 1920.0 * 0.6
    lw = max(1, int(round(2 * k)))
    if cand is not None:
        for p in cand:
            cv2.circle(img, (int(p[0]), int(p[1])), int(10 * k), (150, 150, 150), lw)
    if board is not None and len(board[0]):
        for i, p in zip(*board):
            col = (0, 200, 0) if (not stable or i in stable) else (0, 140, 255)
            cv2.drawMarker(img, (int(p[0]), int(p[1])), col, cv2.MARKER_CROSS, int(14 * k), lw)
    else:
        cv2.putText(img, "BOARD NOT FOUND", (20, int(40 * k)), cv2.FONT_HERSHEY_SIMPLEX, k,
                    (0, 0, 255), lw)
    for x0, y0, x1, y1 in boxes:
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 220, 255), lw)
    if poly is not None and len(pts):
        q = np.round(pts[poly]).astype(np.int32)
        cv2.polylines(img, [q.reshape(-1, 1, 2)], False, (0, 140, 255), lw, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(img, (int(p[0]), int(p[1])), int(14 * k), (0, 0, 255), lw)
        txt = labels[i] if labels is not None else str(i)
        cv2.putText(img, txt, (int(p[0] + 12 * k), int(p[1] - 12 * k)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7 * k, (0, 0, 255), lw)
    cv2.imwrite(path, img)


def plot_test(outdir, test, V, daq, k, motion, pos_mm, ref, labels, poly, tau):
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    f = daq["force"]
    ax[0].plot(*_fd(daq["delta"], f, daq["i_contact"], daq["i_unload"]), lw=1.5,
               color=C_REF if test["finger"] != OPTIMIZED_FINGER else C_OPT)
    xs = np.linspace(*k["fit_range_mm"], 20)
    ax[0].plot(xs, k["k_fit_N_per_mm"] * xs + k["fit_intercept_N"], "--", color=INK2, lw=1,
               label=f"linear fit, k = {k['k_fit_N_per_mm']:.3f} N/mm")
    ax[0].set(xlabel="indentation [mm]", ylabel="force change  ΔF [N]", title="force vs indentation")
    ax[0].legend(frameon=False, fontsize=9)
    # sync: stage (DAQ) and the stage / holes seen in the video, normalised, video time axis
    tv = V["t"] + tau
    sel = (daq["t"] >= tv[0] - 2) & (daq["t"] <= tv[-1] + 2)
    dn = daq["disp"] / max(np.max(daq["disp"]), 1e-9)
    ax[1].plot(daq["t"][sel], dn[sel], color=INK2, lw=1.4, label="stage position (DAQ)")
    st = V.get("stage_px")
    if st is not None:
        sv = st[:, 0] - np.median(st[:5, 0])
        sv = sv / sv[np.argmax(np.abs(sv))]
        ax[1].plot(tv, sv, ".", color=C_REF, ms=1.5, label="stage tracked in the video")
    r = motion["r"] / max(np.nanmax(motion["r"]), 1e-9)
    ax[1].plot(tv, r, ".", color=C_OPT, ms=1.5, label="hole motion (video)")
    ax[1].axvline(daq["t_contact"], color=INK2, lw=0.8, ls=":")
    ax[1].set(xlabel="video time [s]", ylabel="normalised [-]", xlim=(tv[0], tv[-1]),
              title="sync check: the curves must overlap")
    ax[1].legend(frameon=False, fontsize=8)
    n_dot = pos_mm.shape[1]
    for j in range(n_dot):
        ax[2].plot(pos_mm[:, j, 0], pos_mm[:, j, 1], lw=0.8,
                   color=C_OPT if labels[j].startswith("C") else C_REF)
        ax[2].annotate(labels[j], ref[j], xytext=(4, 4), textcoords="offset points",
                       fontsize=7, color=INK2)
    _shape(ax[2], ref, poly, color=INK2, lw=0.8, marker="o", ms=3)
    ax[2].set(xlabel="x [mm]", ylabel="y [mm]", title="hole trajectories (orange = contact slope)")
    ax[2].set_aspect("equal", adjustable="datalim")
    for a in ax:
        _style(a)
    fig.suptitle(f"{test['name']}  -  {test['finger_label']}, {test['scenario']}", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "overview.png"), dpi=130)
    plt.close(fig)


def plot_pair(outdir, R, O, iR, iO, common, levels, uR, uO, out):
    n = len(levels)
    fig, ax = plt.subplots(1, n + 1, figsize=(4.4 * (n + 1), 5.2))
    ref = R["ref_mm"][iR]
    poly = np.array(assign_poly(common))
    for i, (x, ur, uo) in enumerate(zip(levels, uR, uO)):
        a = ax[i]
        _shape(a, ref, poly, color="#00af50", lw=1.4, marker="o", ms=3, label="undeformed")
        _shape(a, ref + ur, poly, color=C_REF, lw=1.6, marker="o", ms=4, label="reference (open)")
        _shape(a, ref + uo, poly, color=C_OPT, lw=1.6, ls="--", marker="x", ms=6,
               label="optimized")
        a.set(title=f"indentation {x:.1f} mm", xlabel="x [mm]", ylabel="y [mm]")
        a.set_aspect("equal", adjustable="datalim")
        _style(a)
        if i == 0:
            a.legend(frameon=False, fontsize=8)
    for r, name, c in ((R, "reference (open)", C_REF), (O, "optimized", C_OPT)):
        ax[-1].plot(*_fd(r["daq_delta"], r["daq_force"], r["i_contact"], r["i_unload"]), lw=1.5, color=c, label=name)
    cr = out["combined_residual"]
    ax[-1].set(xlabel="indentation [mm]", ylabel="force change  ΔF [N]",
               title=f"residual ({RESIDUAL_SLOPE} slope) {cr[RESIDUAL_SLOPE] * 100:.1f} %")
    ax[-1].legend(frameon=False, fontsize=9)
    _style(ax[-1])
    fig.suptitle(f"{out['scenario']}: {out['optimized']} vs {out['reference']} "
                 f"(shapes at {', '.join(f'{v:g}' for v in levels)} mm)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "compare.png"), dpi=130)
    plt.close(fig)


def assign_poly(labels):
    """Polyline order contact base -> apex -> rear base from labels."""
    c = sorted([i for i, l in enumerate(labels) if l.startswith("C")], key=lambda i: int(labels[i][1:]))
    r = sorted([i for i, l in enumerate(labels) if l.startswith("R")], key=lambda i: -int(labels[i][1:]))
    a = [i for i, l in enumerate(labels) if l == "A"]
    return c + a + r


def _scenario_sort(info):
    return (not info["is_design"], info["geom"], info["size"], info["offset"], info["tag"])


def make_figures(results, pairs, figdir):
    """results: {name: (info, result)}; pairs: list of (key, info_opt, compare_out, df)."""
    os.makedirs(figdir, exist_ok=True)
    keys = sorted({info["key"]: info for info, _ in results.values()}.values(), key=_scenario_sort)
    # --- force vs indentation, one panel per scenario
    if keys:
        nc = min(3, len(keys))
        nr = int(np.ceil(len(keys) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(5.2 * nc, 4.0 * nr), squeeze=False)
        for a, kinfo in zip(axs.flat, keys):
            for name, (info, r) in sorted(results.items()):
                if info["key"] != kinfo["key"]:
                    continue
                is_opt = info["finger"] == OPTIMIZED_FINGER
                a.plot(*_fd(r["daq_delta"], r["daq_force"], r["i_contact"], r["i_unload"]), lw=1.5,
                       color=C_OPT if is_opt else C_REF, label=info["finger_label"])
            if kinfo["is_design"]:
                a.axvline(DESIGN_STROKE_MM, color=INK2, lw=0.8, ls=":")
            a.set(title=kinfo["scenario"] + ("  [design case]" if kinfo["is_design"] else ""),
                  xlabel="indentation [mm]", ylabel="force change  ΔF [N]")
            a.title.set_fontsize(10)
            a.legend(frameon=False, fontsize=8)
            _style(a)
        for a in list(axs.flat)[len(keys):]:
            a.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, "force_indentation_all.png"), dpi=150)
        plt.close(fig)
        for kinfo in keys:                       # one file per scenario too
            fig, a = plt.subplots(figsize=(6, 4.3))
            for name, (info, r) in sorted(results.items()):
                if info["key"] == kinfo["key"]:
                    a.plot(*_fd(r["daq_delta"], r["daq_force"], r["i_contact"], r["i_unload"]), lw=1.6,
                           color=C_OPT if info["finger"] == OPTIMIZED_FINGER else C_REF,
                           label=info["finger_label"])
            a.set(title=kinfo["scenario"], xlabel="indentation [mm]", ylabel="force change  ΔF [N]")
            a.legend(frameon=False, fontsize=9)
            _style(a)
            fig.tight_layout()
            fig.savefig(os.path.join(figdir, f"force_indentation_{kinfo['key']}.png"), dpi=150)
            plt.close(fig)
    if not pairs:
        return
    pairs = sorted(pairs, key=lambda p: _scenario_sort(p[1]))
    colors = {}
    for _, info, _, _ in pairs:              # fixed colour per scenario, design case = ink
        if info["is_design"]:
            colors[info["key"]] = INK
        else:
            colors[info["key"]] = SERIES[len([c for c in colors.values() if c != INK]) % len(SERIES)]
    styles = ["-", "--", "-.", ":"]
    # --- residual vs indentation (relative, log) and RMS error (mm).  The reported slope
    #     goes to figures/, the others to figures/inspection/ (logged, not reported)
    insp = os.path.join(figdir, "inspection")
    os.makedirs(insp, exist_ok=True)
    for slope in slope_groups(["C1", "R1", "A"]):
        fdir = figdir if slope == RESIDUAL_SLOPE else insp
        for kind, ylabel, log in (("residual", "relative residual  |u_opt - u_ref| / |u_ref|", True),
                                  ("rms_mm", "RMS hole position error [mm]", False)):
            fig, a = plt.subplots(figsize=(9, 5.5))
            marked = set()
            for n, (key, info, out, df) in enumerate(pairs):
                y = df[f"{slope}_{kind}"].to_numpy(float) * (100 if kind == "residual" else 1)
                x = df["indentation_mm"].to_numpy(float)
                a.plot(x, y, ls=styles[(n // len(SERIES)) % len(styles)],
                       marker="o", ms=4, lw=2.6 if info["is_design"] else 1.6,
                       color=colors[key], label=info["scenario"] + ("  [design]" if info["is_design"] else ""),
                       zorder=3 if info["is_design"] else 2)
                # the optimizer's load levels (30 / 70 / 100 % of the stroke): ringed + value
                hl = df["optimizer_fraction"].notna().to_numpy() if "optimizer_fraction" in df else []
                for xi, yi, fr in zip(x[hl], y[hl], df["optimizer_fraction"][hl]):
                    if not np.isfinite(yi):
                        continue
                    a.plot(xi, yi, "o", ms=13, mfc="none", mec=colors[key], mew=2, zorder=4)
                    a.annotate(f"{yi:.1f}" + (" %" if kind == "residual" else " mm"), (xi, yi),
                               xytext=(8, 8), textcoords="offset points", fontsize=8, color=INK)
                    if fr not in marked:
                        a.axvline(xi, color=INK2, lw=0.8, ls=":", zorder=1)
                        a.text(xi, 1.0, f"{fr * 100:.0f} %", transform=a.get_xaxis_transform(),
                               ha="center", va="bottom", fontsize=9, color=INK2)
                        marked.add(fr)
            if log:
                _log_percent(a)
                ylabel = "relative residual [%]  (log scale)"
            where = {"contact": "contact slope + apex", "rear": "rear slope + apex",
                     "all": "all holes"}[slope]
            a.set(xlabel="indentation (PI stage, from contact) [mm]", ylabel=ylabel)
            a.set_title(f"{where}: optimized vs reference, per mm of indentation"
                        + ("" if slope == RESIDUAL_SLOPE else "  [inspection only]"), pad=22)
            a.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
            _style(a)
            fig.tight_layout()
            fig.savefig(os.path.join(fdir, f"{'residual' if kind == 'residual' else 'rms_error'}"
                                           f"_{slope}.png"), dpi=150)
            plt.close(fig)
    # --- one number per scenario: combined (optimizer) residual of the reported slope
    fig, a = plt.subplots(figsize=(max(6, 1.0 * len(pairs) + 3), 5))
    x = np.arange(len(pairs))
    vals = [p[2]["combined_residual"][RESIDUAL_SLOPE] * 100 for p in pairs]
    a.bar(x, vals, 0.6, color=[INK if p[1]["is_design"] else C_OPT for p in pairs])
    for xi, v in zip(x, vals):
        if np.isfinite(v):
            a.text(xi, v, f"{v:.1f} %", ha="center", va="bottom", fontsize=8, color=INK2)
    a.set_xticks(x, [p[1]["scenario"].replace(", ", "\n") + ("\n[design]" if p[1]["is_design"] else "")
                     for p in pairs], fontsize=7)
    a.set(ylabel=f"residual, {RESIDUAL_SLOPE} slope + apex [%]",
          title=f"combined residual (optimizer formula: {', '.join(f'{f:g}' for f in OPTIMIZER_FRACS)}"
                f" x {DESIGN_STROKE_MM:g} mm, weights {', '.join(f'{v:g}' for v in OPTIMIZER_WEIGHTS)})")
    a.title.set_fontsize(10)
    _style(a)
    a.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "residual_by_scenario.png"), dpi=150)
    plt.close(fig)


def force_at(r, level, tol=0.05):
    """Force change [N] at an indentation level on the loading branch.  A level with a hold
    gives the median over the hold (relaxation included, like the hole positions)."""
    i0, i1 = int(r["i_contact"]), int(r["i_unload"]) + 1
    d, f = np.asarray(r["daq_delta"])[i0:i1], np.asarray(r["daq_force"])[i0:i1]
    if not len(d) or level > d.max() + tol:
        return float("nan")
    m = np.abs(d - level) <= tol
    if m.sum() >= 5:
        return float(np.median(f[m]))
    j = int(np.argmax(d >= level))
    if j == 0:
        return float(f[0])
    w = (level - d[j - 1]) / max(d[j] - d[j - 1], 1e-9)
    return float(f[j - 1] + w * (f[j] - f[j - 1]))


def _off_txt(v):
    return "centreline (0)" if v == 0 else f"offset {v:+g} mm"


def _size_txt(geom, v):
    return f"Ø{v:g} mm" if geom in SIZE_IS_DIAMETER else f"{v:g} mm"


def _mark_levels(a, levels):
    for fr in OPTIMIZER_FRACS:
        x = fr * DESIGN_STROKE_MM
        if x <= max(levels) + 1e-6:
            a.axvline(x, color=INK2, lw=0.8, ls=":", zorder=1)
            a.text(x, 1.0, f"{fr * 100:.0f} %", transform=a.get_xaxis_transform(), ha="center",
                   va="bottom", fontsize=8, color=INK2)


def make_test_figures(results, figdir):
    """One force-indentation graph per test (delta F, with the return stroke)."""
    d = os.path.join(figdir, "per_test")
    os.makedirs(d, exist_ok=True)
    for name, (info, r) in sorted(results.items()):
        fig, a = plt.subplots(figsize=(6.4, 4.5))
        col = C_OPT if info["finger"] == OPTIMIZED_FINGER else C_REF
        i0, i1 = int(r["i_contact"]), int(r["i_unload"]) + 1
        dl, f = np.asarray(r["daq_delta"]), np.asarray(r["daq_force"])
        a.plot(dl[i0:i1], f[i0:i1], color=col, lw=1.8, label="loading (with holds)")
        if PLOT_UNLOADING:
            back = dl[i1 - 1:] >= -0.2
            a.plot(dl[i1 - 1:][back], f[i1 - 1:][back], color=col, lw=1.2, ls="--",
                   label="return stroke (not used for the residual)")
        for fr in OPTIMIZER_FRACS:
            x = fr * DESIGN_STROKE_MM
            y = force_at(r, x)
            if np.isfinite(y):
                a.plot(x, y, "o", ms=9, mfc="none", mec=INK, mew=1.5, zorder=4)
                a.annotate(f"{y:.2f} N", (x, y), xytext=(-8, 8), textcoords="offset points",
                           ha="right", fontsize=8, color=INK)
        _mark_levels(a, [dl[i0:i1].max()])
        s = r["summary"]
        a.set(xlabel="indentation (stage travel from the start) [mm]",
              ylabel="force change  ΔF [N]")
        a.set_title(f"{info['finger_label']}\n{info['scenario']}"
                    + ("  [design case]" if info["is_design"] else ""), fontsize=10, pad=16)
        a.legend(frameon=False, fontsize=8, loc="upper left",
                 title=f"k = {s['k_fit_N_per_mm']:.3f} N/mm, max ΔF = {s['force_max_N']:.2f} N",
                 title_fontsize=8)
        _style(a)
        fig.tight_layout()
        fig.savefig(os.path.join(d, f"{name}_force.png"), dpi=150)
        plt.close(fig)


def make_study_figures(results, pairs, figdir):
    """Parameter study: residual (always on the y axis) and force against indentation,
    contact size and contact position.  Needs more than one size or offset."""
    if not pairs:
        return
    geoms = sorted({p[1]["geom"] for p in pairs})
    slope = RESIDUAL_SLOPE
    col = f"{slope}_residual"
    for geom in geoms:
        P = {(p[1]["size"], p[1]["offset"]): p for p in pairs if p[1]["geom"] == geom and not p[1]["tag"]}
        sizes = sorted({k[0] for k in P})
        offs = sorted({k[1] for k in P})
        if len(sizes) < 2 and len(offs) < 2:
            continue
        gname = GEOMETRY_NAMES.get(geom, geom).lower()
        tag = "" if len(geoms) == 1 else f"_{geom}"
        c_off = {o: SERIES[i % len(SERIES)] for i, o in enumerate(offs)}
        c_size = {s: ["#6250d6", "#0b0b0b", "#1baf7a", "#eda100", "#e34948"][i % 5] for i, s in enumerate(sizes)}
        dmax = min(p[2]["common_max_indentation_mm"] for p in P.values())
        levels = [f * DESIGN_STROKE_MM for f in OPTIMIZER_FRACS if f * DESIGN_STROKE_MM <= dmax + 1e-6]
        if np.floor(dmax) > DESIGN_STROKE_MM + 1:
            levels.append(float(np.floor(dmax)))
        is_design = lambda s, o: (geom, s, o) == (DESIGN_CASE[0], float(DESIGN_CASE[1]), float(DESIGN_CASE[2]))
        tests = {}                                     # (finger, size, offset) -> result
        for name, (info, r) in results.items():
            if info["geom"] == geom and not info["tag"]:
                tests[(info["finger"], info["size"], info["offset"])] = r
        fingers = [(REFERENCE_FINGER.upper(), "--", "open"), (OPTIMIZED_FINGER.upper(), "-", "enclosed")]

        def res_at(p, x):
            df = p[3]
            m = np.abs(df["indentation_mm"].to_numpy(float) - x) < 1e-3
            return float(df[col].to_numpy(float)[m][0]) * 100 if m.any() else float("nan")

        def lvl_txt(x):
            fr = [f for f in OPTIMIZER_FRACS if abs(f * DESIGN_STROKE_MM - x) < 1e-6]
            return f"{x:g} mm" + (f"  ({fr[0] * 100:.0f} % of the design stroke)" if fr else "")

        # ---------- residual vs indentation: one panel per size / per offset, and all in one
        for by, groups, lines, cmap, gtxt, ltxt in (
                ("size", sizes, offs, c_off, lambda s: f"{gname} {_size_txt(geom, s)}", _off_txt),
                ("offset", offs, sizes, c_size, _off_txt, lambda s: _size_txt(geom, s))):
            fig, axs = plt.subplots(1, len(groups), figsize=(5.0 * len(groups), 4.6), sharey=True,
                                    squeeze=False)
            for a, g in zip(axs[0], groups):
                for ln in lines:
                    s, o = (g, ln) if by == "size" else (ln, g)
                    if (s, o) not in P:
                        continue
                    df = P[(s, o)][3]
                    des = is_design(s, o)
                    a.plot(df["indentation_mm"], df[col] * 100, color=cmap[ln], marker="o", ms=3.5,
                           lw=2.8 if des else 1.6, label=ltxt(ln) + ("  [design case]" if des else ""),
                           zorder=3 if des else 2)
                _mark_levels(a, [dmax])
                a.set_title(gtxt(g), fontsize=10, pad=16)
                a.set_xlabel("indentation [mm]")
                a.legend(frameon=False, fontsize=8)
                _style(a)
            axs[0, 0].set_ylabel(f"residual, {slope} slope + apex [%]")
            if RESIDUAL_LOG:
                _log_percent(axs[0, 0])
                axs[0, 0].set_ylabel(f"residual, {slope} slope + apex [%]  (log)")
            for a in axs[0]:
                a.tick_params(labelleft=True)
            fig.suptitle(f"Residual enclosed vs open finger against indentation, one panel per "
                         f"contact {by}", fontsize=11)
            fig.tight_layout()
            fig.savefig(os.path.join(figdir, f"residual_vs_indentation_by_{by}{tag}.png"), dpi=150)
            plt.close(fig)

        # ---------- residual / force vs contact size and vs contact position, per level
        for xname, xs, lines, cmap, xtxt, ltxt in (
                ("size", sizes, offs, c_off, f"contact size: {gname} "
                 + ("diameter" if geom in SIZE_IS_DIAMETER else "size") + " [mm]", _off_txt),
                ("position", offs, sizes, c_size, "contact position: offset from the centreline [mm]",
                 lambda s: _size_txt(geom, s))):
            if len(xs) < 2:
                continue
            cols = levels + ["combined"]
            for what in ("residual", "force"):
                ncol = len(cols) if what == "residual" else len(levels)
                fig, axs = plt.subplots(1, ncol, figsize=(3.9 * ncol, 4.5), sharey=True, squeeze=False)
                for a, lv in zip(axs[0], cols):
                    for ln in lines:
                        key = lambda x: (x, ln) if xname == "size" else (ln, x)
                        if what == "residual":
                            y = [np.nan if key(x) not in P else
                                 (P[key(x)][2]["combined_residual"][slope] * 100 if lv == "combined"
                                  else res_at(P[key(x)], lv)) for x in xs]
                            a.plot(xs, y, color=cmap[ln], marker="o", ms=6, lw=1.8, label=ltxt(ln))
                        else:
                            for fng, ls, fl in fingers:
                                y = [force_at(tests[(fng, *key(x))], lv) if (fng, *key(x)) in tests
                                     else np.nan for x in xs]
                                a.plot(xs, y, color=cmap[ln], marker="o" if ls == "-" else "s", ms=6,
                                       lw=1.8, ls=ls, mfc=cmap[ln] if ls == "-" else "white",
                                       label=f"{ltxt(ln)}, {fl}")
                    if what == "residual":                # ring the design case
                        for x in xs:
                            for ln in lines:
                                s, o = key2 = ((x, ln) if xname == "size" else (ln, x))
                                if is_design(s, o) and key2 in P:
                                    yv = (P[key2][2]["combined_residual"][slope] * 100 if lv == "combined"
                                          else res_at(P[key2], lv))
                                    a.plot(x, yv, "o", ms=15, mfc="none", mec=INK, mew=1.8, zorder=5)
                    a.set_title("combined (optimizer formula)" if lv == "combined" else
                                "at " + lvl_txt(lv).replace("  (", "\n("), fontsize=9)
                    a.set_xlabel(xtxt, fontsize=9)
                    a.set_xticks(xs)
                    if xname == "position":
                        a.set_xticklabels([f"{v:+g}" if v else "0" for v in xs])
                    a.tick_params(labelleft=True)
                    _style(a)
                axs[0, 0].set_ylabel(f"residual, {slope} slope + apex [%]" if what == "residual"
                                     else "force change  ΔF [N]")
                if what == "residual":
                    axs[0, 0].set_ylim(bottom=0)
                axs[0, -1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5),
                                  title="black ring = design case" if what == "residual" else None,
                                  title_fontsize=8)
                fig.suptitle(("Residual enclosed vs open finger" if what == "residual" else
                              "Force change, enclosed (solid) and open (dashed) finger")
                             + f" against contact {xname}", fontsize=11)
                fig.tight_layout()
                fig.savefig(os.path.join(figdir, f"{what}_vs_{xname}{tag}.png"), dpi=150,
                            bbox_inches="tight")
                plt.close(fig)

        # ---------- force vs indentation (loading branch), one panel per size / per offset
        for by, groups, lines, cmap, gtxt, ltxt in (
                ("size", sizes, offs, c_off, lambda s: f"{gname} {_size_txt(geom, s)}", _off_txt),
                ("offset", offs, sizes, c_size, _off_txt, lambda s: _size_txt(geom, s))):
            fig, axs = plt.subplots(1, len(groups), figsize=(5.0 * len(groups), 4.6), sharey=True,
                                    squeeze=False)
            for a, g in zip(axs[0], groups):
                for ln in lines:
                    s, o = (g, ln) if by == "size" else (ln, g)
                    for fng, ls, fl in fingers:
                        r = tests.get((fng, s, o))
                        if r is None:
                            continue
                        i0, i1 = int(r["i_contact"]), int(r["i_unload"]) + 1
                        a.plot(np.asarray(r["daq_delta"])[i0:i1], np.asarray(r["daq_force"])[i0:i1],
                               color=cmap[ln], ls=ls, lw=1.5, label=f"{ltxt(ln)}, {fl}")
                _mark_levels(a, [dmax])
                a.set_title(gtxt(g), fontsize=10, pad=16)
                a.set_xlabel("indentation [mm]")
                a.tick_params(labelleft=True)
                a.legend(frameon=False, fontsize=7)
                _style(a)
            axs[0, 0].set_ylabel("force change  ΔF [N]")
            fig.suptitle(f"Force change against indentation (loading), enclosed (solid) and open "
                         f"(dashed) finger, one panel per contact {by}", fontsize=11)
            fig.tight_layout()
            fig.savefig(os.path.join(figdir, f"force_vs_indentation_by_{by}{tag}.png"), dpi=150)
            plt.close(fig)

        # ---------- table: residual and force per scenario and level
        rows = []
        for (s, o), p in sorted(P.items()):
            row = {"geometry": geom, "size_mm": s, "offset_mm": o, "design_case": is_design(s, o),
                   "residual_combined_%": p[2]["combined_residual"][slope] * 100}
            for lv in levels:
                row[f"residual_at_{lv:g}mm_%"] = res_at(p, lv)
            for fng, _, fl in fingers:
                r = tests.get((fng, s, o))
                for lv in levels:
                    row[f"dF_{fl}_at_{lv:g}mm_N"] = force_at(r, lv) if r is not None else np.nan
            rows.append(row)
        pd.DataFrame(rows).to_csv(os.path.join(figdir, f"study_table{tag}.csv"), index=False,
                                  encoding="utf-8-sig")


# =============================================================================
# Section 9 - dashboard video
# =============================================================================

BG, PANEL_INK, PANEL_INK2, PANEL_GRID = "#141413", "#f0efec", "#a9a8a0", "#2d2d2b"
ORANGE_BGR = (38, 104, 235)        # #eb6834
REF_BGR = (229, 135, 57)           # #3987e5 (reference finger, dashed)
GHOST_BGR = (80, 175, 0)            # #00af50 green (undeformed shape)


def _crop_box(r, frame_size):
    """Square crop [x, y, w, h] around the holes' full path."""
    W, H = frame_size
    aspect = 1.0                                    # square camera area (height x height)
    p = r["pos_px"].reshape(-1, 2)
    p = p[~np.isnan(p).any(1)]
    (x0, y0), (x1, y1) = p.min(0), p.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    h = max(y1 - y0, (x1 - x0) / aspect) * (1 + VIDEO_CROP_MARGIN)
    h = min(h, H, W / aspect)
    w = h * aspect
    x = int(np.clip(cx - w / 2, 0, W - w))
    y = int(np.clip(cy - h / 2, 0, H - h))
    return x, y, int(w), int(h)


def _dashed(img, pts, color, th, dash=14, gap=9):
    for a, b in zip(pts[:-1], pts[1:]):
        if np.isnan(a).any() or np.isnan(b).any():
            continue
        L = float(np.linalg.norm(b - a))
        if L < 1e-6:
            continue
        u = (b - a) / L
        s = 0.0
        while s < L:
            e = min(s + dash, L)
            cv2.line(img, tuple(np.round(a + u * s).astype(int)), tuple(np.round(a + u * e).astype(int)),
                     color, th, cv2.LINE_AA)
            s = e + gap


def _poly(img, pts, color, th):
    q = pts[~np.isnan(pts).any(1)]
    if len(q) >= 2:
        cv2.polylines(img, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], False, color, th,
                      cv2.LINE_AA)


class Dashboard:
    """Right-hand panel, drawn with matplotlib once; per frame only the moving parts
    are redrawn (blitting), so rendering stays fast."""

    def __init__(self, w, h, info, r, resid=None, has_ref=False):
        plt.rcParams.update({"font.size": 11})
        self.fig = fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=BG)
        self.r = r
        tau = float(r["tau"])
        is_opt = info["finger"] == OPTIMIZED_FINGER
        self.col = C_OPT if is_opt else C_REF
        fig.text(0.06, 0.965, info["finger_label"], color=PANEL_INK, fontsize=19, weight="bold", va="top")
        fig.text(0.06, 0.925, info["scenario"] + ("   [design case]" if info["is_design"] else ""),
                 color=PANEL_INK2, fontsize=13, va="top")
        fig.text(0.06, 0.895, info["name"], color=PANEL_INK2, fontsize=10, va="top", family="monospace")
        heads = [("time", 0.06), ("stage", 0.29), ("indentation", 0.52), ("force", 0.77)]
        for txt, x in heads:
            fig.text(x, 0.855, txt, color=PANEL_INK2, fontsize=11, va="top")
        self.vals = [fig.text(x, 0.83, "", color=PANEL_INK, fontsize=21, weight="bold", va="top",
                              family="monospace", animated=True) for _, x in heads]
        leg = "orange line: current shape   |   green: undeformed"
        if has_ref:
            leg += "   |   blue dashed: open finger at the same indentation"
        fig.text(0.06, 0.775, leg, color=PANEL_INK2, fontsize=9, va="top")
        self.res_txt = None
        if resid is not None:
            self.res_txt = fig.text(0.06, 0.745, "", color=PANEL_INK, fontsize=12, va="top",
                                    animated=True)
            rects = [(0.12, 0.50, 0.83, 0.20), (0.12, 0.35, 0.83, 0.09), (0.12, 0.215, 0.83, 0.09),
                     (0.12, 0.045, 0.83, 0.07)]
        else:
            rects = [(0.12, 0.44, 0.83, 0.29), (0.12, 0.25, 0.83, 0.13), (0.12, 0.06, 0.83, 0.13)]
        ax = [fig.add_axes(rc, facecolor=BG) for rc in rects]
        self.ax = ax
        ic = int(r["i_contact"])
        ie = None if PLOT_UNLOADING else int(r["i_unload"]) + 1   # off: loading + holds only
        td, dd, ff = _decimate(r["daq_t"][ic:ie], r["daq_delta"][ic:ie], r["daq_force"][ic:ie])
        pos = dd >= -0.2                                   # not the return to the start
        td, dd, ff = td[pos], dd[pos], ff[pos]
        tt, sd, sf = _decimate(r["daq_t"] - tau, r["daq_disp"], r["daq_force"])
        self.data = {"fd": (td, dd, ff), "t": tt, "sd": sd, "sf": sf}
        ax[0].plot(dd, ff, color=PANEL_INK2, lw=1, alpha=0.35)
        ax[0].set(xlabel="indentation [mm]", ylabel="ΔF [N]")
        ax[1].plot(tt, sd, color=PANEL_INK2, lw=1, alpha=0.35)
        ax[1].set(ylabel="stage [mm]")
        ax[2].plot(tt, sf, color=PANEL_INK2, lw=1, alpha=0.35)
        ax[2].set(xlabel="video time [s]", ylabel="ΔF [N]")
        tv = r["t_video"]
        for a in ax[1:3]:
            a.set_xlim(tv[0], tv[-1])
        self.l_fd, = ax[0].plot([], [], color=self.col, lw=2.2, animated=True)
        self.p_fd, = ax[0].plot([], [], "o", color=self.col, ms=8, animated=True)
        self.l_sd, = ax[1].plot([], [], color=self.col, lw=2, animated=True)
        self.l_sf, = ax[2].plot([], [], color=self.col, lw=2, animated=True)
        self.cur = [a.axvline(tv[0], color=PANEL_INK, lw=0.8, animated=True) for a in ax[1:3]]
        self.resid = resid
        if resid is not None:
            x, y = resid
            ax[3].plot(x, y * 100, color=C_OPT, lw=1.6, marker="o", ms=3)
            ax[3].set(xlabel="indentation [mm]", ylabel="resid. [%]")
            _log_percent(ax[3])
            ax[3].set_title("contact-slope residual vs open finger", color=PANEL_INK2, fontsize=10,
                            loc="left")
            self.p_res, = ax[3].plot([], [], "o", color=PANEL_INK, ms=7, animated=True)
        for a in ax:
            a.grid(True, color=PANEL_GRID, lw=0.6)
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                a.spines[s].set_color(PANEL_INK2)
            a.tick_params(colors=PANEL_INK2, labelsize=9)
            a.xaxis.label.set_color(PANEL_INK2)
            a.yaxis.label.set_color(PANEL_INK2)
        fig.canvas.draw()
        self.bg = fig.canvas.copy_from_bbox(fig.bbox)

    def render(self, k):
        r = self.r
        fig = self.fig
        t, disp, delta, force = (float(r["t_video"][k]), float(r["disp"][k]),
                                 float(r["delta"][k]), float(r["force"][k]))
        fig.canvas.restore_region(self.bg)
        for txt, v in zip(self.vals, (f"{t:6.2f} s", f"{disp:6.2f} mm",
                                      f"{max(delta, 0):6.2f} mm", f"{force:6.2f} N")):
            txt.set_text(v)
            fig.draw_artist(txt)
        td, dd, ff = self.data["fd"]
        # traced part of the force-indentation curve: DAQ samples up to this moment
        n_fd = int(np.searchsorted(td, float(r["t_daq"][k])))
        self.l_fd.set_data(dd[:n_fd], ff[:n_fd])
        self.p_fd.set_data([max(delta, 0)] if delta > 0 else [], [force] if delta > 0 else [])
        n_t = int(np.searchsorted(self.data["t"], t))
        self.l_sd.set_data(self.data["t"][:n_t], self.data["sd"][:n_t])
        self.l_sf.set_data(self.data["t"][:n_t], self.data["sf"][:n_t])
        for a, art in ((self.ax[0], self.l_fd), (self.ax[0], self.p_fd), (self.ax[1], self.l_sd),
                       (self.ax[2], self.l_sf)):
            a.draw_artist(art)
        for a, c in zip(self.ax[1:3], self.cur):
            c.set_xdata([t, t])
            a.draw_artist(c)
        if self.resid is not None:
            x, y = self.resid
            on_load = bool(r["loading"][k] or r["hold"][k])
            if on_load and len(x) and x[0] <= delta:
                v = float(np.interp(min(delta, x[-1]), x, y))
                self.res_txt.set_text(f"contact-slope residual vs open finger:  {v * 100:.1f} %")
                self.p_res.set_data([min(delta, x[-1])], [v * 100])
            else:
                self.res_txt.set_text("contact-slope residual vs open finger:  -  (loading only)")
                self.p_res.set_data([], [])
            fig.draw_artist(self.res_txt)
            self.ax[3].draw_artist(self.p_res)
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def _decimate(*arrs, n=3000):
    step = max(1, len(arrs[0]) // n)
    return tuple(np.asarray(a)[::step] for a in arrs)


def reference_overlay(O, R):
    """Per frame of the OPT video: where the reference finger's holes would be at the
    same indentation (on its loading / unloading branch), in OPT image pixels."""
    common = [l for l in O["labels"] if l in R["labels"]]
    iO = [O["labels"].index(l) for l in common]
    iR = [R["labels"].index(l) for l in common]
    T = len(O["t_video"])
    u = np.full((T, len(common), 2), np.nan)
    load = O["loading"] | O["hold"]
    for mask, branch in ((load, "loading"), (O["unloading"], "unloading")):
        idx = np.nonzero(mask)[0]
        if len(idx) and R[branch].sum() >= 2:
            u[idx] = disp_curve(R, O["delta"][idx], branch)[:, iR]
    mappers = unpack_mappers(O)
    px = np.full_like(u, np.nan)
    gap = float(O["gap"])
    ref = O["ref_mm"][iO]
    for f in range(T):
        if not np.isnan(u[f]).all():
            px[f] = mm_to_px(ref + u[f], mappers[f], gap)
    return px, np.array(assign_poly(common))


def render_video(video, r, info, out_path, resid=None, ref_px=None):
    W, H = VIDEO_SIZE
    cw = H                                         # camera area: H x H square
    pw = W - cw
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    fps = float(r["fps"])
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    x, y, w, h = _crop_box(r, tuple(int(v) for v in r["size"]))
    sc = cw / w
    if abs(h * sc - H) > 1:                        # non-square manual crop: letterbox
        sc = min(cw / w, H / h)
    dash = Dashboard(pw, H, info, r, resid, ref_px is not None)
    tmp = out_path + ".tmp.mp4"
    out_fps = fps / FRAME_STEP * VIDEO_SPEED
    wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (W, H))
    poly = np.asarray(r["poly"])
    ref_img = (r["ref_px"] - [x, y]) * sc
    th = max(2, int(round(H / 360)))
    i, k, t0 = 0, 0, time.time()
    T = len(r["t_video"])
    while k < T:
        ok, frame = cap.read()
        if not ok:
            break
        if i % FRAME_STEP:
            i += 1
            continue
        frame = fit_frame(frame)
        crop = frame[y:y + h, x:x + w]
        cam = np.full((H, cw, 3), 20, np.uint8)
        im = cv2.resize(crop, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
        oy, ox = (H - im.shape[0]) // 2, (cw - im.shape[1]) // 2
        cam[oy:oy + im.shape[0], ox:ox + im.shape[1]] = im
        shift = np.array([ox, oy])
        p = (r["pos_px"][k] - [x, y]) * sc + shift
        if SHOW_UNDEFORMED:
            _poly(cam, (ref_img + shift)[poly], GHOST_BGR, th)
        if ref_px is not None and SHOW_REFERENCE:
            rp, rpoly = ref_px
            q = (rp[k] - [x, y]) * sc + shift
            _dashed(cam, q[rpoly], REF_BGR, th)
        _poly(cam, p[poly], ORANGE_BGR, th + 1)
        for q in p:
            if np.isnan(q).any():
                continue
            c = tuple(np.round(q).astype(int))
            cv2.circle(cam, c, 2 * th + 2, (255, 255, 255), max(1, th - 1), cv2.LINE_AA)
            cv2.circle(cam, c, th, ORANGE_BGR, -1, cv2.LINE_AA)
        wr.write(np.hstack([cam, dash.render(k)]))
        if k % 25 == 0:
            progress(i, n_total, t0)
        i += 1
        k += 1
    cap.release()
    wr.release()
    plt.close(dash.fig)
    print()
    ff = shutil.which("ffmpeg")
    if ff:
        res = subprocess.run([ff, "-y", "-loglevel", "error", "-i", tmp, "-an", "-c:v", "libx264",
                              "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                              out_path], capture_output=True, text=True)
        if res.returncode == 0:
            os.remove(tmp)
            return out_path
        print(f"        ffmpeg failed ({res.stderr.strip()[:200]}); keeping the mp4v file")
    os.replace(tmp, out_path)
    return out_path


# =============================================================================
# Section 10 - batch run, commands
# =============================================================================

def resolve(path):
    return path if os.path.isabs(path) else os.path.join(HERE, path)


def find_tests(data_dir, daq_dir=None):
    """Videos in data_dir, DAQ files with the same name in daq_dir (default: data_dir)."""
    vids, daqs = {}, {}
    for f in sorted(os.listdir(data_dir)):
        stem, ext = os.path.splitext(f)
        if ext.lower() in VIDEO_EXT and not stem.endswith(("_dashboard", ".tmp")):
            vids[stem.upper()] = (stem, os.path.join(data_dir, f))
    daq_dir = daq_dir or data_dir
    for f in sorted(os.listdir(daq_dir)):
        stem, ext = os.path.splitext(f)
        if ext.lower() in DAQ_EXT:
            daqs[stem.upper()] = os.path.join(daq_dir, f)
    tests, problems = [], []
    for key, (stem, vpath) in sorted(vids.items()):
        if key not in daqs:
            problems.append(f"{stem}: video without DAQ file")
            continue
        info = parse_name(stem)
        if info is None:
            problems.append(f"{stem}: name is not FINGER_GEOMETRY_SIZE_OFFSET (e.g. OPT_CYL_25_-10)")
            continue
        info.update(video=vpath, daq=daqs[key])
        tests.append(info)
    for key, path in daqs.items():
        if key not in vids:
            problems.append(f"{os.path.basename(path)}: DAQ file without video")
    return tests, problems


def is_fresh(outdir, test):
    f = os.path.join(outdir, "results.npz")
    return (os.path.exists(f) and os.path.getmtime(f) > max(os.path.getmtime(test["video"]),
                                                            os.path.getmtime(test["daq"])))


def cmd_run(data_dir, out_dir=None, calib_path=CALIB_FILE, redo=False, videos=MAKE_VIDEOS,
            only=None, daq_dir=None):
    data_dir = resolve(data_dir)
    if not os.path.isdir(data_dir):
        raise RuntimeError(f"data folder not found: {data_dir}")
    daq_dir = resolve(daq_dir) if daq_dir else None
    if daq_dir and not os.path.isdir(daq_dir):
        print(f"note: DAQ folder {daq_dir} not found - looking for the DAQ files next to the videos")
        daq_dir = None
    out_dir = out_dir or (resolve(OUTPUT_DIR) if OUTPUT_DIR else
                          os.path.normpath(data_dir.rstrip("\\/")) + "_results")
    if not os.path.isabs(calib_path) and not os.path.exists(calib_path):
        for c in (os.path.join(data_dir, calib_path), resolve(calib_path)):
            if os.path.exists(c):
                calib_path = c
                break
    tests, problems = find_tests(data_dir, daq_dir)
    if only:                                           # several texts: separate with commas
        want = [o.strip().upper() for o in only.split(",") if o.strip()]
        tests = [t for t in tests if any(o in t["name"].upper() for o in want)]
    print(f"videos: {data_dir}\nDAQ:    {daq_dir or data_dir}\noutput: {out_dir}\ncalib:  {calib_path}")
    print(f"found {len(tests)} test(s)")
    for p in problems:
        print(f"  skipped - {p}")
    if not tests:
        return
    ref_pre = REFERENCE_FINGER.upper()
    opt_pre = OPTIMIZED_FINGER.upper()
    print(f"optimized finger = '{opt_pre}', reference finger = '{ref_pre}'")

    results, failed = {}, []
    for n, t in enumerate(tests, 1):
        od = os.path.join(out_dir, "tests", t["name"])
        print(f"\n[{n}/{len(tests)}] {t['name']}: {t['finger_label']}, {t['scenario']}")
        try:
            if redo or not is_fresh(od, t):
                analyze_test(t, od, calib_path)
            else:
                print("  already analysed - reusing (use --redo to analyse again)")
            results[t["name"]] = (t, load_result(od))
        except Exception as e:                       # keep going with the other tests
            failed.append((t["name"], str(e)))
            print(f"  FAILED: {e}")

    print("\ncomparing optimized vs reference")
    by_key = {(info["finger"], info["key"]): name for name, (info, _) in results.items()}
    pairs, rows_p = [], []
    for name, (info, O) in sorted(results.items()):
        if info["finger"] != opt_pre:
            continue
        rname = by_key.get((ref_pre, info["key"]))
        if rname is None:
            print(f"  {name}: no reference test {ref_pre}_{info['key']} - skipped")
            continue
        out, df = compare_pair(results[rname][1], O, os.path.join(out_dir, "pairs", info["key"]))
        pairs.append((info["key"], info, out, df))
        cr, ad = out["combined_residual"], out["residual_at_design_stroke"] or {}
        main = RESIDUAL_SLOPE
        print(f"  {info['scenario']:45s} residual ({main} slope) {cr[main] * 100:6.2f} %  "
              f"(k_opt/k_ref {out['k_ratio_opt_over_ref']:.3f})")
        row = {"key": info["key"], "scenario": info["scenario"], "design_case": info["is_design"],
               "optimized": name, "reference": rname,
               "common_max_indentation_mm": out["common_max_indentation_mm"],
               "residual": cr[main], "residual_slope": main,
               "residual_stroke_mm": out["combined_stroke_mm"],
               f"residual_at_{DESIGN_STROKE_MM:g}mm": ad.get(main),
               "k_ref_N_per_mm": out["k_reference_N_per_mm"],
               "k_opt_N_per_mm": out["k_optimized_N_per_mm"],
               "k_ratio_opt_over_ref": out["k_ratio_opt_over_ref"]}
        for g in cr:                                   # the other slopes: logged, not reported
            if g != main:
                row[f"inspection_residual_{g}"] = cr[g]
                row[f"inspection_residual_{g}_at_{DESIGN_STROKE_MM:g}mm"] = ad.get(g)
        rows_p.append(row)
    if rows_p:
        pd.DataFrame(rows_p).to_csv(os.path.join(out_dir, "summary_pairs.csv"), index=False, encoding="utf-8-sig")
        design = [p for p in rows_p if p["design_case"]]
        best = min(rows_p, key=lambda p: p["residual"])
        print(f"  lowest residual: {best['scenario']}"
              + ("  (the design case, as expected)" if best["design_case"] else
                 f"  - design case: {design[0]['residual'] * 100:.2f} %" if design else ""))
    rows_t = []
    for name, (info, r) in sorted(results.items()):
        s = r["summary"]
        rows_t.append({"name": name, "finger": info["finger"], "scenario": info["scenario"],
                       "k_fit_N_per_mm": s["k_fit_N_per_mm"], "fit_r2": s["fit_r2"],
                       "max_indentation_mm": s["delta_max_mm"], "max_force_N": s["force_max_N"],
                       **{kk: v for kk, v in s.items() if kk.startswith(("F_at_", "k_secant_"))},
                       "sync_offset_s": s["sync"]["offset_s"],
                       "sync_check_frames": s["sync"]["unload_check_frames"],
                       "hidden_fraction": s["holes"]["hidden_fraction"],
                       "camera_motion_px": s["board"]["camera_motion_px"],
                       "gap_mm": s["gap_mm"],
                       "implied_gap_mm": (s["pitch_check"] or {}).get("implied_gap_mm")})
    if rows_t:
        pd.DataFrame(rows_t).to_csv(os.path.join(out_dir, "summary_tests.csv"), index=False, encoding="utf-8-sig")
    print("\nfigures")
    make_figures(results, pairs, os.path.join(out_dir, "figures"))
    make_test_figures(results, os.path.join(out_dir, "figures"))
    make_study_figures(results, pairs, os.path.join(out_dir, "figures"))
    print(f"  -> {os.path.join(out_dir, 'figures')}")

    if videos:
        print("\ndashboard videos")
        vdir = os.path.join(out_dir, "videos")
        os.makedirs(vdir, exist_ok=True)
        pair_of = {p[1]["name"]: p for p in pairs}
        for n, (name, (info, r)) in enumerate(sorted(results.items()), 1):
            path = os.path.join(vdir, f"{name}_dashboard.mp4")
            if not redo and os.path.exists(path) and \
                    os.path.getmtime(path) > os.path.getmtime(os.path.join(out_dir, "tests", name, "results.npz")):
                print(f"  [{n}/{len(results)}] {name}: exists - reusing")
                continue
            print(f"  [{n}/{len(results)}] {name}")
            resid = ref = None
            if name in pair_of:
                _, _, out, df = pair_of[name]
                col = f"{RESIDUAL_SLOPE}_residual"
                ok = df[col].notna()
                resid = (df["indentation_mm"][ok].to_numpy(float), df[col][ok].to_numpy(float))
                if SHOW_REFERENCE:
                    ref = reference_overlay(r, results[out["reference"]][1])
            try:
                render_video(info["video"], r, info, path, resid, ref)
            except Exception as e:
                failed.append((name + " (video)", str(e)))
                print(f"  FAILED: {e}")
        if not shutil.which("ffmpeg"):
            print("  note: ffmpeg not found - videos are MPEG-4 Part 2 (play in VLC / Windows). "
                  "For PowerPoint: install ffmpeg (winget install ffmpeg), delete the videos folder, run again.")
    print("\n" + "=" * 70)
    print(f"done: {len(results)} test(s) analysed, {len(pairs)} comparison(s) -> {out_dir}")
    for name, e in failed:
        print(f"  FAILED {name}: {e}")


def cmd_check(video, calib_path=CALIB_FILE):
    roi_dots = load_rois(video, "dots")
    cap = cv2.VideoCapture(video)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read {video}")
    frame = fit_frame(frame)
    sbox = load_rois(video, "stage")
    if sbox:
        print(f"stage box from the roi file: {sbox}")
    else:
        sbox, sc = find_stage_box(frame)
        print(f"stage part ({STAGE_TEMPLATE}): " + (f"found at {sbox}, match {sc:.2f}" if sbox
                                                    else f"NOT found (match {sc:.2f})"))
    info = parse_name(os.path.splitext(os.path.basename(video))[0])
    print(f"name: {info['finger_label'] + ', ' + info['scenario'] if info else 'NOT in the FINGER_GEOMETRY_SIZE_OFFSET form'}")
    calib = load_calib(calib_path, (frame.shape[1], frame.shape[0]))
    init = find_initial_holes(frame, roi_dots, load_rois(video, "holes"))
    ids, px = init["board"]
    mask = init["mask"]
    pts = init["p0"] if init["p0"] is not None else np.zeros((0, 2))
    print(f"board: {len(ids)} corners; lens calibration: {calib['file']}")
    print(f"hole candidates: {len(init['cand'])}; holes in two evenly spaced rows: {len(pts)} "
          f"(N_DOTS = {N_DOTS}), rows {init['info'].get('rows')}"
          + (f"  -> {init['info']['error']}" if init["info"].get("error") else ""))
    if init["dark0"] is not None:
        print(f"  hole darkness (black-hat sum) min {init['dark0'].min():.0f}, median "
              f"{np.median(init['dark0']):.0f}")
    labels, boxes, poly = None, [], None
    if len(ids) >= MIN_CORNERS:
        boxes = dot_boxes(pts, BOARD_EXCLUDE_MARGIN_MM * px_per_mm(ids, px))
        keep = outside(px, boxes)
        m = fit_mapper(ids[keep], px[keep], calib)
        if m is None:
            print(f"  only {keep.sum()} corners outside the finger region: lower "
                  f"BOARD_EXCLUDE_MARGIN_MM")
        if m is not None:
            print(f"  {m['n']} corners outside the finger region, fit rms {m['fit_rms']:.3f} "
                  f"{m['fit_unit']}, camera -> board D = {m['D']:.1f} mm")
            if len(pts) == N_DOTS:
                p_mm = px_to_mm(pts, m, GRID_TO_DOTS_MM)
                sl = assign_slopes(p_mm)
                labels, poly = sl["labels"], sl["poly"]
                pts, p_mm = pts[sl["order"]], p_mm[sl["order"]]
                print(f"  contact slope ({CONTACT_SIDE}): {sl['n_contact']} holes, rear slope: "
                      f"{sl['n_rear']}, shared apex hole: {'yes' if sl['apex_shared'] else 'no'}")
                spc = spacing_check(p_mm, labels, m["D"], GRID_TO_DOTS_MM)
                if spc:
                    print(f"  hole pitch {spc['pitch_median_mm']:.3f} mm (nominal {DOT_SPACING_MM:g}, "
                          f"range {spc['pitch_min_mm']:.2f}-{spc['pitch_max_mm']:.2f}) -> implied g "
                          f"{spc['implied_gap_mm']:.2f} mm (set {GRID_TO_DOTS_MM:g})")
            else:
                print("  -> fix the hole count first (DOT_DETECT threshold, LINE_TOL_MM, `pick`)")
    base = os.path.splitext(video)[0]
    save_check_image(frame, pts, labels, (ids, px), set(), boxes, poly, base + "_check.png",
                     cand=init["cand"])
    cv2.imwrite(base + "_mask.png", mask)
    print(f"wrote {base}_check.png (holes, labels, shape, corners, excluded boxes) and {base}_mask.png")


def cmd_pick(video, default=False):
    """Draw the hole search box and the stage box on a blend of the first, middle and
    last frames, so the box covers the full motion."""
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in (0, n // 2, max(n - 2, 0)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if ok:
            frames.append(fit_frame(fr).astype(float))
    cap.release()
    img = (sum(frames) / len(frames)).astype(np.uint8)
    scale = min(1.0, 1600 / img.shape[1])            # 4K does not fit on the screen
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    out = {}
    boxes = [("dots", "box around ALL finger holes for the whole test (Enter = ok, c = skip)"),
             ("stage", "box on a textured part that moves WITH THE STAGE, not touching the "
                       "finger, e.g. the threaded rod at the load cell (Enter = ok, c = skip)")]
    for key, msg in boxes:
        print(msg)
        r = cv2.selectROI(msg, small, showCrosshair=False)
        cv2.destroyAllWindows()
        if r[2] > 0 and r[3] > 0:
            out[key] = [int(round(v / scale)) for v in r]
    path = default_roi_file(video) if default else roi_file(video)
    if os.path.exists(path):                          # keep boxes that were skipped now
        with open(path) as fh:
            out = {**json.load(fh), **out}
    with open(path, "w") as fh:
        json.dump(out, fh)
    print(f"saved {path}: {out}")


def cmd_board(path=None, sheet_mm=None, ppm=20):
    """Vector PDF on BOARD_SHEET_MM paper, dark cells in BOARD_PRINT_RGB.
    Print at 100 % / 'actual size' on matte paper, then measure the pattern."""
    sheet_mm = sheet_mm or BOARD_SHEET_MM
    path = path or f"charuco_board_{BOARD_SQUARES[0]}x{BOARD_SQUARES[1]}_{BOARD_SQUARE_MM:g}mm.pdf"
    from matplotlib.patches import Rectangle
    from matplotlib.collections import PatchCollection
    bw, bh = BOARD_SQUARES[0] * BOARD_SQUARE_MM, BOARD_SQUARES[1] * BOARD_SQUARE_MM
    img = make_board().generateImage((int(round(bw * ppm)), int(round(bh * ppm))),
                                     marginSize=0, borderBits=1) < 128
    x0, y0 = (sheet_mm[0] - bw) / 2, (sheet_mm[1] - bh) / 2
    rects, active = [], {}
    for r in range(img.shape[0] + 1):
        runs = set()
        if r < img.shape[0]:
            row = np.r_[0, img[r].astype(int), 0]
            e = np.flatnonzero(np.diff(row))
            runs = set(zip(e[::2].tolist(), e[1::2].tolist()))
        for run in [q for q in active if q not in runs]:
            start = active.pop(run)
            rects.append(Rectangle((x0 + run[0] / ppm, y0 + start / ppm),
                                   (run[1] - run[0]) / ppm, (r - start) / ppm))
        for run in runs:
            active.setdefault(run, r)
    fig = plt.figure(figsize=(sheet_mm[0] / 25.4, sheet_mm[1] / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, sheet_mm[0])
    ax.set_ylim(sheet_mm[1], 0)
    ax.axis("off")
    ax.add_collection(PatchCollection(rects, facecolor=np.array(BOARD_PRINT_RGB) / 255,
                                      edgecolor="none", linewidth=0))
    ax.text(x0, y0 - 1.5, f"TOP - ChArUco {BOARD_SQUARES[0]}x{BOARD_SQUARES[1]}, {BOARD_SQUARE_MM:g} mm "
            f"squares, DICT_5X5_100. Print at 100 % (actual size).\nMeasure full width "
            f"({bw:g} mm nominal) and height ({bh:g} mm nominal) -> BOARD_MEASURED_MM",
            fontsize=4.2, va="bottom", linespacing=1.3)
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def cmd_calibrate(video, out_path, max_views=40):
    """Lens calibration from a video of the board moved around by hand (same phone
    settings as the tests). No known poses needed: the board geometry is enough."""
    board, _, _ = _detector()
    n_all = len(board.getChessboardCorners())
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, n // 300)
    views, size, i = [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            size = (frame.shape[1], frame.shape[0])
            ids, px = find_board(frame)
            if len(ids) >= max(12, 0.25 * n_all):
                g = channel(frame, BOARD_CHANNEL)
                (x0, y0), (x1, y1) = px.min(0).astype(int), px.max(0).astype(int)
                sharp = cv2.Laplacian(g[y0:y1 + 1, x0:x1 + 1], cv2.CV_64F).var()
                views.append((ids, px, sharp))
        i += 1
    cap.release()
    print(f"{len(views)} usable frames (board found with >= 25 % of its corners)")
    if len(views) < 8:
        raise RuntimeError("fewer than 8 usable frames: show the whole board more often")
    thr = np.percentile([v[2] for v in views], 33)                 # drop the blurriest third
    views = [v for v in views if v[2] >= thr]
    sel = np.unique(np.linspace(0, len(views) - 1, min(max_views, len(views))).round().astype(int))
    views = [views[j] for j in sel]

    def run(vs):
        objs = [board_points(v[0]).astype(np.float32).reshape(-1, 1, 3) for v in vs]
        imgs = [v[1].astype(np.float32).reshape(-1, 1, 2) for v in vs]
        rms, K, dist, rvs, tvs = cv2.calibrateCamera(objs, imgs, size, None, None)
        errs = [float(np.sqrt(np.mean(np.sum((cv2.projectPoints(o, r, t, K, dist)[0] - im) ** 2, 2))))
                for o, im, r, t in zip(objs, imgs, rvs, tvs)]
        return rms, K, dist, rvs, tvs, np.array(errs)

    rms, K, dist, rvs, tvs, errs = run(views)
    bad = errs > max(1.0, 3 * np.median(errs))
    if bad.any() and (~bad).sum() >= 8:
        views = [v for v, b in zip(views, bad) if not b]
        rms, K, dist, rvs, tvs, errs = run(views)
    cells = set()
    for v in views:
        for x, y in v[1]:
            cells.add((int(8 * x / size[0]), int(6 * y / size[1])))
    tilt = [float(np.degrees(np.arccos(abs(cv2.Rodrigues(r)[0][2, 2])))) for r in rvs]
    dists = [float(np.linalg.norm(t)) for t in tvs]
    res = {"camera_matrix": K.tolist(), "dist_coeffs": dist.ravel().tolist(),
           "image_size": list(size), "rms_px": float(rms), "n_views": len(views),
           "coverage": len(cells) / 48.0, "tilt_deg_max": max(tilt),
           "distance_mm": [min(dists), max(dists)], "source": video}
    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"rms reprojection error {rms:.3f} px from {len(views)} views; focal length "
          f"{K[0, 0]:.1f} / {K[1, 1]:.1f} px; principal point {K[0, 2]:.1f}, {K[1, 2]:.1f}")
    print(f"distortion {np.round(dist.ravel(), 4).tolist()}; image coverage "
          f"{res['coverage'] * 100:.0f} %; tilt up to {max(tilt):.0f} deg; "
          f"distance {min(dists):.0f}-{max(dists):.0f} mm")
    if rms > 0.8:
        print("WARNING: rms > 0.8 px - board not flat, motion blur, or focus changed")
    if res["coverage"] < 0.6:
        print("WARNING: corners cover < 60 % of the image - move the board into the corners too")
    if max(tilt) < 20:
        print("WARNING: tilt < 20 deg - tilt the board more, or the focal length is poorly defined")
    print(f"wrote {out_path}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    pause = not argv and sys.stdin is not None and sys.stdin.isatty()
    if not argv:                                      # double-click / no arguments
        argv = ["run"]
    try:
        _main(argv)
    finally:
        if pause:                                     # keep a double-clicked window open
            input("\npress Enter to close")


def _main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="analyse a folder of tests")
    p.add_argument("data_dir", nargs="?", default=None, help="folder with the videos")
    p.add_argument("--csv", default=None, help="folder with the DAQ files (default: DAQ_DIR, "
                                               "or the video folder when one is given)")
    p.add_argument("--out", default=None)
    p.add_argument("--calib", default=CALIB_FILE)
    p.add_argument("--redo", action="store_true", help="analyse again even if results exist")
    p.add_argument("--no-video", action="store_true", help="skip the dashboard videos")
    p.add_argument("--only", default=None, help="only tests whose name contains this text")
    p = sub.add_parser("check", help="test detection on the first frame")
    p.add_argument("video")
    p.add_argument("--calib", default=CALIB_FILE)
    p = sub.add_parser("pick", help="draw the search box(es)")
    p.add_argument("video")
    p.add_argument("--default", action="store_true", help="use this box for the whole folder")
    sub.add_parser("board", help="write the ChArUco board PDF")
    p = sub.add_parser("calibrate", help="lens calibration")
    p.add_argument("video")
    p.add_argument("--calib", default=CALIB_FILE)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "run":
            # no folder given: DATA_DIR + DAQ_DIR + OUTPUT_DIR from Section 1
            daq_dir = a.csv or (DAQ_DIR if a.data_dir is None else None)
            out = a.out or (None if a.data_dir is None else
                            os.path.normpath(resolve(a.data_dir).rstrip("\\/")) + "_results")
            cmd_run(a.data_dir or DATA_DIR, out, a.calib, a.redo,
                    MAKE_VIDEOS and not a.no_video, a.only, daq_dir)
        elif a.cmd == "check":
            cmd_check(a.video, a.calib)
        elif a.cmd == "pick":
            cmd_pick(a.video, a.default)
        elif a.cmd == "board":
            cmd_board()
        elif a.cmd == "calibrate":
            cmd_calibrate(a.video, a.calib)
    except RuntimeError as e:
        print(f"\nERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
