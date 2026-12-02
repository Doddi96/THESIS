r"""
Compare the FEA shell model with the physical finger tests.

The FEA geometry is the shell's surface (the STL); the printed solid body is extruded
OUTWARD from it, and the tracked holes sit HOLE_OFFSET_MM (2.5 mm) outside that surface.
So the FEA prediction of the hole positions is the FEA contact line and rear line, each
offset 2.5 mm outward, joined at the apex where the two offset lines meet (mitre).
A hole lying exactly on that outline = perfect match between the FEA and the test.

What it does, per finger (OPEN_CYL_30_0 and ENCLOSED_CYL_30_0, the design case):
  1. FEA: the printed design (FEA_CHECKPOINT, the base-capped optimized design) and the
     open finger are solved under the optimizer's own loading (rigid 30 mm rod, no-slip
     contact) from 0 to FEA_MAX_MM in FEA_STEP_MM steps.  Uses the FEA modules
     (fre_optimize_nonlinear, fre_solver, fre_mesh) of the parent folder, which also
     unpickle the checkpoint; runs as a subprocess under FEA_PYTHON.  The result is
     cached in results/fea_overlay/fea_<finger>.npz.
  2. Registration: one rigid transform (rotation + shift, no scaling - both are in mm)
     puts the undeformed FEA outline onto the undeformed holes (frames before the stage
     moves).  The transform stays fixed for the whole test; the holes are already in the
     board's frame, so camera motion is removed.
  3. Every frame: the FEA state at the test's indentation (interpolated between the FEA
     steps), the signed distance of each hole to the offset outline
         deviation e = hole-to-FEA-surface distance - 2.5 mm   (+ = hole outside the FEA)
     and the residual of the contact slope + apex (the holes the optimizer matched):
         mean |e|  [mm]
         relative residual = sqrt(sum e^2) / sqrt(sum |u|^2)  [%]   (u = hole displacement
         from rest; the same normalisation as the enclosed-vs-open residual)
     Only the loading branch (holds included) is used for the residual; the FEA is
     elastic, so on the return stroke the overlay shows the hysteresis as a mismatch.
  4. Figures + CSV, preview stills, and (with --video) the overlay videos.

Run (next to THESIS_fre_test_analysis.py and its results folder):
    python THESIS_fre_fea_overlay.py            FEA (if not cached), residuals, figures, stills
    python THESIS_fre_fea_overlay.py --video    ... and the two overlay videos
    python THESIS_fre_fea_overlay.py --redo-fea re-solve the FEA
    python THESIS_fre_fea_overlay.py --only OPEN   one finger only (OPEN or ENCLOSED)
    python THESIS_fre_fea_overlay.py --checkpoint "<study folder>/checkpoint.pkl" --subdir NAME
                                         another FEA study (e.g. a material) of the same
                                         design -> results/fea_overlay/NAME/

Output: results/fea_overlay/
    fea_vs_test_residual.png      residual against indentation, both fingers
    fea_vs_test_distance.png      mean hole-to-FEA distance against indentation (2.5 = match)
    fea_vs_test_per_hole.png      deviation of every hole at 4.5 / 10.5 / 15 / 21 mm
    fea_vs_test_<NAME>.csv        per mm of indentation: residuals, mean distance, per hole
    registration_<NAME>.png       frame 0 with the FEA outline (check the fit)
    preview_<NAME>_<mm>.png       stills of the overlay at the study levels
    <NAME>_fea_overlay.mp4        the videos (--video)
"""
import os, sys, json, pickle, time, shutil, subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)

# =============================================================================
# Settings
# =============================================================================
FEA_CHECKPOINT = os.path.join(CODE, "fre_nl_output_Fine-Mesh-CMA_t0.8mm_2026-10-20_111306",
                              "base_cap_-4mm", "checkpoint.pkl")   # the printed design
FEA_PYTHON = "python"            # python with the FEA modules' packages (numpy-stl, scipy)
TESTS = {"OPEN": "OPEN_CYL_30_0", "ENCLOSED": "ENCLOSED_CYL_30_0"}
HOLE_OFFSET_MM = 2.5             # holes sit this far outside the FEA surface
FEA_STEP_MM = 0.5                # FEA solved every ... mm of rod advance
FEA_MAX_MM = 22.0                # ... up to (the tests go to 21.5 mm)
FEA_MAX_CUTBACKS = 24            # automatic step halvings allowed (solver default 12)
FEA_MAX_OUTER = 15               # contact active-set passes per step (solver default 15)
FEA_MAX_WALL_S = 600             # give up on a stroke after ... s and try a shorter one
FEA_FALLBACK_MM = (20.0, 19.0, 18.0, 17.5, 17.0, 16.0, 15.0)
STUDY_LEVELS = (4.5, 10.5, 15.0, 21.0)
OUT_SUB = "fea_overlay"          # inside the results folder of THESIS_fre_test_analysis
MATERIAL_NAME = ""               # from the checkpoint's MATERIAL entry (material studies)
MIN_DELTA_FOR_RESID = 0.5        # the relative residual needs some displacement

FEA_BGR = (255, 214, 0)          # #00d6ff cyan: FEA, offset 2.5 mm (where the holes should be)
MID_BGR = (215, 215, 215)        # light grey dotted: FEA shell surface itself
C_FEA = "#00d6ff"


# =============================================================================
# 1. FEA (runs under FEA_PYTHON)
# =============================================================================

def _line_ids(m, nodes, depth):
    """Contact line (optimizer's mid-depth contact_reduced) and the rear line (spine,
    mid-depth), both base -> tip."""
    cr = list(m.node_tags["contact_reduced"])
    idx = np.nonzero(np.isclose(nodes[:, 2], depth / 2))[0]
    ys = np.round(nodes[idx, 1], 6)
    rear = [idx[ys == y][np.argmin(nodes[idx[ys == y], 0])] for y in np.unique(ys)]
    rear = sorted(rear, key=lambda i: nodes[i, 1])
    return cr, rear


def fea_solve(kind, out_path):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, CODE)
    os.chdir(CODE)
    import fre_optimize_nonlinear as onl
    import fre_solver as fs
    from fre_mesh import build_finger, build_wall_thickness, wall_eccentricity
    d = pickle.load(open(FEA_CHECKPOINT, "rb"))
    onl.use_checkpoint_walls(d)
    P = d["P"]
    onl.P = P
    if kind == "OPEN":
        m = build_finger(P, enclosed=False)
        onl._clamp_full_base(m)
        th, _ = build_wall_thickness(m, P, onl.T_CONTACT_THICK, onl.T_BOTTOM_THICK, onl.T_RIB_THICK)
        base, kw = m.nodes.copy(), {}
    else:
        m = build_finger(P, enclosed=True)
        onl._clamp_full_base(m)
        des = onl.design_from_checkpoint(m, P, d)
        base, th = des.apply(d["x_opt"])
        kw = dict(node_override=base)
    # beyond the optimizer's 15 mm the contact iteration needs more room: more automatic
    # step halvings and active-set passes (this process only; fre_solver.py unchanged)
    fs._RS_MAX_CUTBACKS = max(fs._RS_MAX_CUTBACKS, FEA_MAX_CUTBACKS)
    fs._RS_MAX_OUTER = max(fs._RS_MAX_OUTER, FEA_MAX_OUTER)
    t0 = time.time()
    # the solver keeps nothing when it fails, so: try the full stroke, then shorter ones
    tries = [FEA_MAX_MM] + [s for s in FEA_FALLBACK_MM if s < FEA_MAX_MM]
    r = None
    for stroke in tries:
        n = int(round(stroke / FEA_STEP_MM))
        fr = tuple(round(i / n, 6) for i in range(1, n + 1))
        print(f"FEA {kind}: solving 0 -> {stroke:g} mm in {n} steps ({m.n_nodes} nodes) ...", flush=True)
        t1 = time.time()
        try:
            r = fs.solve_nonlinear(m, P, th, stroke_mm=stroke, driven_y_frac=onl.DRIVEN_Y_FRAC,
                                   load_fracs=fr, n_sub=onl.N_SUB, max_newton=onl.MAX_NEWTON,
                                   tol=onl.NEWTON_TOL, verbose=False, k_drive=1e4,
                                   eccentricity=wall_eccentricity(m, th), max_wall_s=FEA_MAX_WALL_S,
                                   **kw, **d["BC"])
            break
        except (fs.SolverDivergence, getattr(fs, "SolverTimeout", fs.SolverDivergence)) as e:
            print(f"FEA {kind}: {stroke:g} mm failed after {time.time() - t1:.0f} s ({e})", flush=True)
    if r is None:
        raise RuntimeError(f"FEA {kind}: no stroke in {tries} converged")
    print(f"FEA {kind}: {r['_meta'].get('n_cutback', 0)} step halvings used", flush=True)
    ok = [f for f in fr if f in r]
    fr_mm = stroke
    levels = np.r_[0.0, np.array(ok) * fr_mm]
    cr, rear = _line_ids(m, base, P.depth)
    pos = [base] + [base + r[f].reshape(m.n_nodes, 6)[:, :3] for f in ok]
    xy_c = np.array([p[cr, :2] for p in pos])
    xy_r = np.array([p[rear, :2] for p in pos])
    mt = r["_meta"]
    np.savez(out_path, levels=levels, xy_c=xy_c, xy_r=xy_r, checkpoint=FEA_CHECKPOINT,
             contact_P0=np.asarray(mt.get("contact_P0", np.nan)), n_in=np.asarray(mt.get("n_in", np.nan)),
             rod_radius=float(mt.get("surface_radius", np.nan)), bc=json.dumps(d["BC"]))
    print(f"FEA {kind}: {len(ok)}/{n} steps converged, max {levels[-1]:.1f} mm, "
          f"{time.time() - t0:.0f} s -> {out_path}", flush=True)


def load_fea(kind, out_dir, redo=False):
    path = os.path.join(out_dir, f"fea_{kind.lower()}.npz")
    fresh = os.path.exists(path) and os.path.getmtime(path) > os.path.getmtime(FEA_CHECKPOINT)
    if redo or not fresh:
        res = subprocess.run([FEA_PYTHON, "-u", os.path.abspath(__file__), "--fea-only", kind, path,
                              FEA_CHECKPOINT])
        if res.returncode != 0 or not os.path.exists(path):
            raise RuntimeError(f"FEA solve for {kind} failed (FEA_PYTHON = {FEA_PYTHON!r})")
    z = np.load(path)
    return {k: z[k] for k in z.files}


# =============================================================================
# 2. geometry: offset outline, distances, registration
# =============================================================================

def _offset(p, off, sign):
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    return p + off * sign * np.c_[t[:, 1], -t[:, 0]]


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def outline(xy_c, xy_r, off=HOLE_OFFSET_MM, search=60):
    """Offset outline contact base -> apex corner -> rear base, and the corner's index.
    Contact line offset to the right of base->tip (outward, the rod side), rear line to
    the left; joined where they cross near the tip, else at the mitre of the end segments."""
    oc, orr = _offset(xy_c, off, +1), _offset(xy_r, off, -1)
    K = min(search, len(oc) - 1, len(orr) - 1)
    a, b = oc[-K - 1:-1], oc[-K:]
    c, d = orr[-K - 1:-1], orr[-K:]
    r, s = b - a, d - c
    den = _cross(r[:, None], s[None])
    q = c[None] - a[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = _cross(q, s[None]) / den
        u = _cross(q, r[:, None]) / den
    ok = (np.abs(den) > 1e-12) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    if ok.any():
        i, j = max(zip(*np.nonzero(ok)), key=lambda ij: ij[0] + ij[1])
        corner = a[i] + t[i, j] * r[i]
        ic, jr = len(oc) - K - 1 + i, len(orr) - K - 1 + j
        pts = np.r_[oc[:ic + 1], [corner], orr[:jr + 1][::-1]]
        return pts, ic + 1
    r1, s1 = oc[-1] - oc[-2], orr[-1] - orr[-2]
    den1 = _cross(r1, s1)
    tt = _cross(orr[-1] - oc[-1], s1) / den1 if abs(den1) > 1e-12 else np.nan
    corner = oc[-1] + tt * r1
    if not np.isfinite(tt) or np.linalg.norm(corner - oc[-1]) > 40:
        corner = 0.5 * (oc[-1] + orr[-1])
    return np.r_[oc, [corner], orr[::-1]], len(oc)


def signed_dist(p, poly):
    """Signed distance of points p (n, 2) to the polyline; + = right of the traversal
    (outside the finger for the outline contact base -> corner -> rear base)."""
    a, b = poly[:-1], poly[1:]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-12)
    nrm = np.c_[ab[:, 1], -ab[:, 0]] / np.sqrt(L2)[:, None]
    vn = np.r_[nrm[:1], nrm[:-1] + nrm[1:], nrm[-1:]]          # vertex normals
    t = np.clip(((p[:, None, :] - a[None]) * ab[None]).sum(-1) / L2, 0, 1)
    cp = a[None] + t[..., None] * ab[None]
    dd = np.linalg.norm(p[:, None] - cp, axis=-1)
    j = np.argmin(dd, 1)
    k = np.arange(len(p))
    tj = t[k, j]
    n = np.where((tj <= 0)[:, None], vn[j], np.where((tj >= 1)[:, None], vn[j + 1], nrm[j]))
    sgn = np.sign(((p - cp[k, j]) * n).sum(1))
    sgn[sgn == 0] = 1
    return dd[k, j] * sgn


def hole_groups(labels):
    c = [i for i, l in enumerate(labels) if l.startswith("C")]
    r = [i for i, l in enumerate(labels) if l.startswith("R")]
    a = [i for i, l in enumerate(labels) if l == "A"]
    return c, a, r


def deviations(holes, labels, ol, ic):
    """Signed deviation of every hole: C holes to the contact part, R to the rear part,
    the apex to the whole outline."""
    c, a, r = hole_groups(labels)
    e = np.full(len(labels), np.nan)
    ok = ~np.isnan(holes).any(1)
    for g, part in ((c, ol[:ic + 1]), (r, ol[ic:]), (a, ol)):
        g = [i for i in g if ok[i]]
        if g:
            e[g] = signed_dist(holes[g], part)
    return e


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def register(holes, labels, xy_c0, xy_r0):
    """Rigid transform FEA (mm) -> board mm putting the undeformed offset outline on the
    undeformed holes.  Returns (A, t, deviation per hole)."""
    from scipy.optimize import least_squares
    ol, ic = outline(xy_c0, xy_r0)
    c, a, r = hole_groups(labels)
    dir_h = holes[a[0]] - holes[c[0]] if a else holes[c[-1]] - holes[c[0]]
    dir_f = ol[ic] - ol[0]
    th0 = np.arctan2(dir_h[1], dir_h[0]) - np.arctan2(dir_f[1], dir_f[0])
    apex = holes[a[0]] if a else holes[c[-1]]
    t0 = apex - rot(th0) @ ol[ic]

    def res(x):
        e = deviations(holes, labels, ol @ rot(x[0]).T + x[1:], ic)
        return e[~np.isnan(e)]
    sol = least_squares(res, np.r_[th0, t0])
    A, t = rot(sol.x[0]), sol.x[1:]
    return A, t, deviations(holes, labels, ol @ A.T + t, ic)


def fea_at(fea, delta):
    """FEA contact and rear line (FEA mm) at rod advance delta (linear between steps)."""
    lv = fea["levels"]
    d = float(np.clip(delta, 0.0, lv[-1]))
    i = int(np.clip(np.searchsorted(lv, d), 1, len(lv) - 1))
    w = (d - lv[i - 1]) / (lv[i] - lv[i - 1])
    return ((1 - w) * fea["xy_c"][i - 1] + w * fea["xy_c"][i],
            (1 - w) * fea["xy_r"][i - 1] + w * fea["xy_r"][i])


# =============================================================================
# 3. per-frame comparison
# =============================================================================

def compare(r, fea, A, t):
    """Per frame: signed deviation of every hole (T, n) and the FEA outline/mid lines in
    board mm (lists, for drawing)."""
    T = len(r["t_video"])
    labels = r["labels"]
    dev = np.full((T, len(labels)), np.nan)
    d_max = float(fea["levels"][-1]) + 0.05
    for k in range(T):
        if r["delta"][k] > d_max:                 # deeper than the FEA converged: no comparison
            continue
        xc, xr = fea_at(fea, r["delta"][k])
        ol, ic = outline(xc, xr)
        dev[k] = deviations(r["pos_mm"][k], labels, ol @ A.T + t, ic)
    return dev


def residuals(dev, u, idx):
    """mean |e| [mm], rms e [mm], relative residual, mean distance to the FEA surface [mm]."""
    e = dev[idx]
    v = ~np.isnan(e)
    if not v.any():
        return np.nan, np.nan, np.nan, np.nan
    e = e[v]
    uu = u[idx][v]
    den = float(np.sum(uu ** 2))
    rel = np.sqrt(np.sum(e ** 2) / den) if den > 0 else np.nan
    return (float(np.mean(np.abs(e))), float(np.sqrt(np.mean(e ** 2))), rel,
            float(np.mean(e) + HOLE_OFFSET_MM))


def per_frame_metrics(r, dev):
    c, a, rr = hole_groups(r["labels"])
    groups = {"contact": c + a, "rear": rr + a, "all": list(range(len(r["labels"])))}
    u = np.linalg.norm(r["pos_mm"] - r["ref_mm"][None], axis=2)
    out = {g: np.full((len(dev), 4), np.nan) for g in groups}
    for k in range(len(dev)):
        for g, idx in groups.items():
            out[g][k] = residuals(dev[k], u[k], idx)
    return out, groups


def level_table(r, dev, met, levels, tol=0.05):
    """Values at given indentations on the loading branch: median over the frames within
    tol (a hold), else interpolated between the nearest loading frames."""
    load = (r["loading"] | r["hold"])
    d = r["delta"]
    rows = []
    for x in levels:
        m = load & (np.abs(d - x) <= tol)
        if m.sum() == 0:
            idx = np.nonzero(load)[0]
            if not len(idx) or x > d[idx].max() + tol:
                continue
            j = idx[np.argsort(np.abs(d[idx] - x))[:6]]
            m = np.zeros(len(d), bool)
            m[j] = True
        row = {"indentation_mm": float(x), "n_frames": int(m.sum()),
               "force_N": float(np.nanmedian(r["force"][m]))}
        for g, M in met.items():
            vals = np.nanmedian(M[m], axis=0)
            row[f"{g}_mean_abs_dev_mm"], row[f"{g}_rms_dev_mm"] = vals[0], vals[1]
            row[f"{g}_residual"] = vals[2] if x >= MIN_DELTA_FOR_RESID else np.nan
            row[f"{g}_mean_dist_to_fea_mm"] = vals[3]
        for j, l in enumerate(r["labels"]):
            row[f"dev_{l}_mm"] = float(np.nanmedian(dev[m, j]))
        rows.append(row)
    return rows


def binned_curve(r, y, step=0.25):
    """Loading-branch curve of a per-frame quantity against indentation (median per bin)."""
    load = (r["loading"] | r["hold"]) & ~np.isnan(y)
    d, v = r["delta"][load], y[load]
    if not len(d):
        return np.array([]), np.array([])
    edges = np.arange(0, d.max() + step, step)
    x, out = [], []
    for lo in edges:
        m = (d >= lo) & (d < lo + step)
        if m.sum():
            x.append(float(np.median(d[m])))
            out.append(float(np.median(v[m])))
    return np.array(x), np.array(out)


# =============================================================================
# 4. drawing
# =============================================================================

def lines_px(F, fea, A, t, delta, mapper, gap):
    xc, xr = fea_at(fea, delta)
    ol, _ = outline(xc, xr)
    mid = np.r_[xc, xr[::-1]]
    return (F.mm_to_px(ol @ A.T + t, mapper, gap), F.mm_to_px(mid @ A.T + t, mapper, gap))


class Panel:
    """Right-hand panel (matplotlib, blitted)."""

    def __init__(self, F, w, h, info, r, curves, met_contact, labels, fea_max=np.inf):
        import matplotlib.pyplot as plt
        self.F, self.r, self.labels, self.fea_max = F, r, labels, float(fea_max)
        plt.rcParams.update({"font.size": 11})
        self.fig = fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=F.BG)
        ink, ink2, grid, bg = F.PANEL_INK, F.PANEL_INK2, F.PANEL_GRID, F.BG
        self.col = F.C_OPT if info["finger"] == F.OPTIMIZED_FINGER else F.C_REF
        title = "FEA vs physical test" + (f"  ({MATERIAL_NAME})" if MATERIAL_NAME else "")
        fig.text(0.06, 0.968, title, color=ink, fontsize=19, weight="bold", va="top")
        fig.text(0.06, 0.930, f"{info['finger_label']} - {info['scenario']}", color=ink2, fontsize=12, va="top")
        fig.text(0.06, 0.903, info["name"], color=ink2, fontsize=10, va="top", family="monospace")
        heads = [("indentation", 0.06), ("force ΔF", 0.33), ("hole-to-FEA", 0.58)]
        for txt, x in heads:
            fig.text(x, 0.868, txt, color=ink2, fontsize=11, va="top")
        self.vals = [fig.text(x, 0.845, "", color=ink, fontsize=20, weight="bold", va="top",
                              family="monospace", animated=True) for _, x in heads]
        fig.text(0.06, 0.792, "orange: holes   |   cyan: FEA offset 2.5 mm (where the holes should be)"
                 "   |   grey dotted: FEA shell surface", color=ink2, fontsize=8.5, va="top")
        self.status = fig.text(0.06, 0.770, "", color=ink, fontsize=11, va="top", animated=True)
        rects = [(0.12, 0.555, 0.83, 0.17), (0.12, 0.345, 0.83, 0.15), (0.12, 0.165, 0.83, 0.13),
                 (0.12, 0.035, 0.83, 0.085)]
        ax = self.ax = [fig.add_axes(rc, facecolor=bg) for rc in rects]
        x_d, y_d = curves["dist"]
        x_r, y_r = curves["resid"]
        ax[0].axhline(HOLE_OFFSET_MM, color=C_FEA, lw=1.2, ls="--")
        ax[0].plot(x_d, y_d, color=ink2, lw=1.2, alpha=0.6)
        ax[0].set(ylabel="distance [mm]", xlabel="indentation [mm]")
        ax[0].set_title("mean hole-to-FEA-surface distance, contact slope + apex (2.5 = match)",
                        color=ink2, fontsize=9.5, loc="left")
        ax[1].plot(x_r, y_r * 100, color=ink2, lw=1.2, alpha=0.6)
        ax[1].set(ylabel="residual [%]", xlabel="indentation [mm]")
        ax[1].set_ylim(0, max(5.0, float(np.nanpercentile(y_r * 100, 98)) * 1.15) if len(y_r) else 20)
        ax[1].set_title("residual FEA vs test, contact slope + apex", color=ink2, fontsize=9.5, loc="left")
        for a in ax[:2]:
            a.set_xlim(0, max(22.0, float(np.nanmax(r["delta"])) + 0.5))
        n = len(labels)
        self.order = F.assign_poly(labels)
        xs = np.arange(n)
        self.bars = ax[2].bar(xs, np.zeros(n), color=self.col, width=0.7, animated=True)
        ax[2].axhline(0, color=ink2, lw=0.8)
        ax[2].set_xticks(xs)
        ax[2].set_xticklabels([labels[i] for i in self.order], fontsize=7, rotation=90)
        ax[2].set_ylim(-3, 3)
        ax[2].set_ylabel("dev. [mm]")
        ax[2].set_title("deviation of each hole from the FEA (+ = outside), contact base -> apex -> rear base",
                        color=ink2, fontsize=9.5, loc="left")
        ic = int(r["i_contact"])
        td, dd, ff = F._decimate(r["daq_t"][ic:], r["daq_delta"][ic:], r["daq_force"][ic:])
        pos = dd >= -0.2
        self.fd = (td[pos], dd[pos], ff[pos])
        ax[3].plot(dd[pos], ff[pos], color=ink2, lw=1, alpha=0.35)
        ax[3].set(xlabel="indentation [mm]", ylabel="ΔF [N]")
        self.l_fd, = ax[3].plot([], [], color=self.col, lw=2, animated=True)
        self.p_d, = ax[0].plot([], [], "o", color=ink, ms=7, animated=True)
        self.p_r, = ax[1].plot([], [], "o", color=ink, ms=7, animated=True)
        for a in ax:
            a.grid(True, color=grid, lw=0.6)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                a.spines[sp].set_color(ink2)
            a.tick_params(colors=ink2, labelsize=8.5)
            a.xaxis.label.set_color(ink2)
            a.yaxis.label.set_color(ink2)
        fig.canvas.draw()
        self.bg = fig.canvas.copy_from_bbox(fig.bbox)
        self.met = met_contact

    def render(self, k, dev_k):
        import cv2
        r, fig = self.r, self.fig
        delta, force = float(r["delta"][k]), float(r["force"][k])
        mean_abs, _, rel, dist = self.met[k]
        on_load = bool(r["loading"][k] or r["hold"][k])
        fig.canvas.restore_region(self.bg)
        for txt, v in zip(self.vals, (f"{max(delta, 0):5.2f} mm", f"{force:5.2f} N",
                                       f"{dist:4.2f} mm" if np.isfinite(dist) else "  -")):
            txt.set_text(v)
            fig.draw_artist(txt)
        if delta > self.fea_max + 0.05:
            s = f"deeper than the FEA converged ({self.fea_max:g} mm) - not compared"
        elif on_load and delta >= MIN_DELTA_FOR_RESID and np.isfinite(rel):
            s = f"loading:  residual {rel * 100:4.1f} %   mean |deviation| {mean_abs:.2f} mm"
        elif r["unloading"][k] or (not on_load and delta > 0):
            s = f"return stroke (FEA is elastic - not used for the residual)   mean |dev.| {mean_abs:.2f} mm"
        else:
            s = f"at rest   mean |deviation| {mean_abs:.2f} mm (registration)"
        self.status.set_text(s)
        fig.draw_artist(self.status)
        if on_load:
            self.p_d.set_data([max(delta, 0)], [dist])
            ok = delta >= MIN_DELTA_FOR_RESID and np.isfinite(rel)
            self.p_r.set_data([delta] if ok else [], [rel * 100] if ok else [])
        else:
            self.p_d.set_data([], [])
            self.p_r.set_data([], [])
        self.ax[0].draw_artist(self.p_d)
        self.ax[1].draw_artist(self.p_r)
        for b, i in zip(self.bars, self.order):
            v = dev_k[i]
            b.set_height(0.0 if np.isnan(v) else float(np.clip(v, -3, 3)))
            self.ax[2].draw_artist(b)
        td, dd, ff = self.fd
        n_fd = int(np.searchsorted(td, float(r["t_daq"][k])))
        self.l_fd.set_data(dd[:n_fd], ff[:n_fd])
        self.ax[3].draw_artist(self.l_fd)
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def draw_camera(F, frame, r, k, crop, H, fea, A, t, mappers, gap):
    import cv2
    x, y, w, h = crop
    cw = H
    sc = cw / w
    if abs(h * sc - H) > 1:
        sc = min(cw / w, H / h)
    frame = F.fit_frame(frame)
    cam = np.full((H, cw, 3), 20, np.uint8)
    im = cv2.resize(frame[y:y + h, x:x + w], (int(round(w * sc)), int(round(h * sc))),
                    interpolation=cv2.INTER_AREA)
    oy, ox = (H - im.shape[0]) // 2, (cw - im.shape[1]) // 2
    cam[oy:oy + im.shape[0], ox:ox + im.shape[1]] = im
    shift = np.array([ox, oy])
    th = max(2, int(round(H / 360)))
    to_cam = lambda p: (p - [x, y]) * sc + shift
    if r["delta"][k] <= float(fea["levels"][-1]) + 0.05:      # no FEA beyond its last state
        ol_px, mid_px = lines_px(F, fea, A, t, r["delta"][k], mappers[k], gap)
        F._dashed(cam, to_cam(mid_px), MID_BGR, max(1, th - 1), dash=4, gap=6)
        F._poly(cam, to_cam(ol_px), FEA_BGR, th)
    p = to_cam(r["pos_px"][k])
    F._poly(cam, p[np.asarray(r["poly"])], F.ORANGE_BGR, max(1, th - 1))
    for q in p:
        if np.isnan(q).any():
            continue
        c = tuple(np.round(q).astype(int))
        cv2.circle(cam, c, 2 * th + 2, (255, 255, 255), max(1, th - 1), cv2.LINE_AA)
        cv2.circle(cam, c, th, F.ORANGE_BGR, -1, cv2.LINE_AA)
    return cam


def frame_image(F, cap, r, k, crop, panel, fea, A, t, mappers, gap, dev, seek=False):
    if seek:
        cap.set(1, k)                       # CAP_PROP_POS_FRAMES
    ok, frame = cap.read()
    if not ok:
        return None
    W, H = F.VIDEO_SIZE
    cam = draw_camera(F, frame, r, k, crop, H, fea, A, t, mappers, gap)
    return np.hstack([cam, panel.render(k, dev[k])])


def render(F, info, r, fea, A, t, dev, panel, out_path):
    import cv2
    W, H = F.VIDEO_SIZE
    cap = cv2.VideoCapture(info["video"])
    crop = F._crop_box(r, tuple(int(v) for v in r["size"]))
    mappers = F.unpack_mappers(r)
    gap = float(r["gap"])
    tmp = out_path + ".tmp.mp4"
    wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), float(r["fps"]), (W, H))
    T = len(r["t_video"])
    t0 = time.time()
    for k in range(T):
        img = frame_image(F, cap, r, k, crop, panel, fea, A, t, mappers, gap, dev)
        if img is None:
            break
        wr.write(img)
        if k % 50 == 0:
            F.progress(k, T, t0)
    cap.release()
    wr.release()
    print()
    ff = shutil.which("ffmpeg")
    if ff:
        res = subprocess.run([ff, "-y", "-loglevel", "error", "-i", tmp, "-an", "-c:v", "libx264",
                              "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", out_path],
                             capture_output=True, text=True)
        if res.returncode == 0:
            os.remove(tmp)
            return
    os.replace(tmp, out_path)


# =============================================================================
# 5. figures
# =============================================================================

def make_figures(F, data, out_dir):
    import matplotlib.pyplot as plt
    cols = {"OPEN": F.C_REF, "ENCLOSED": F.C_OPT}
    names = {"OPEN": "standard finger (open)", "ENCLOSED": "optimized finger (enclosed)"}
    # residual against indentation
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    for kind, D in data.items():
        x, y = D["curves"]["resid"]
        axs[0].plot(x, y * 100, color=cols[kind], lw=1.8, label=names[kind])
        rows = [rw for rw in D["table"] if rw["indentation_mm"] in STUDY_LEVELS]
        axs[0].plot([rw["indentation_mm"] for rw in rows], [rw["contact_residual"] * 100 for rw in rows],
                    "o", color=cols[kind], ms=6)
        x, y = D["curves"]["mean_abs"]
        axs[1].plot(x, y, color=cols[kind], lw=1.8, label=names[kind])
    axs[0].set(xlabel="indentation [mm]", ylabel="residual FEA vs test [%]",
               title="relative residual, contact slope + apex\nsqrt(Σe²) / sqrt(Σ|u|²)")
    axs[1].set(xlabel="indentation [mm]", ylabel="mean |deviation| [mm]",
               title="mean deviation of the holes from the FEA (offset 2.5 mm)\ncontact slope + apex")
    for a in axs:
        F._style(a)
        F._mark_levels(a, (4.5, 10.5, 15.0))
        a.set_ylim(bottom=0)
        a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fea_vs_test_residual.png"), dpi=160)
    plt.close(fig)
    # mean distance
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.axhline(HOLE_OFFSET_MM, color="k", lw=1, ls="--", label="2.5 mm = FEA and test match")
    for kind, D in data.items():
        x, y = D["curves"]["dist"]
        ax.plot(x, y, color=cols[kind], lw=1.8, label=names[kind])
    ax.set(xlabel="indentation [mm]", ylabel="mean hole-to-FEA-surface distance [mm]",
           title="contact slope + apex (signed: below 2.5 = holes inside the FEA shape)")
    F._style(ax)
    F._mark_levels(ax, (4.5, 10.5, 15.0))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fea_vs_test_distance.png"), dpi=160)
    plt.close(fig)
    # per hole at the study levels
    fig, axs = plt.subplots(1, len(STUDY_LEVELS), figsize=(4.2 * len(STUDY_LEVELS), 4.6), sharey=True)
    for a, lv in zip(axs, STUDY_LEVELS):
        for kind, D in data.items():
            row = next((rw for rw in D["table"] if abs(rw["indentation_mm"] - lv) < 1e-6), None)
            if row is None:
                continue
            labs = [D["labels"][i] for i in F.assign_poly(D["labels"])]
            a.plot(range(len(labs)), [row[f"dev_{l}_mm"] for l in labs], "o-", color=cols[kind],
                   ms=4, lw=1.4, label=names[kind])
        a.axhline(0, color="k", lw=0.8)
        a.set_xticks(range(len(labs)))
        a.set_xticklabels(labs, rotation=90, fontsize=7)
        a.set_title(f"at {lv:g} mm")
        F._style(a)
    axs[0].set_ylabel("deviation from the FEA [mm]  (+ = hole outside)")
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("deviation of every hole from the FEA prediction, contact base -> apex -> rear base")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fea_vs_test_per_hole.png"), dpi=160)
    plt.close(fig)


# =============================================================================
# main
# =============================================================================

def main(argv):
    global FEA_CHECKPOINT, OUT_SUB, MATERIAL_NAME
    if argv[:1] == ["--fea-only"]:
        if len(argv) > 3:
            FEA_CHECKPOINT = argv[3]
        fea_solve(argv[1], argv[2])
        return
    if "--checkpoint" in argv:                       # another FEA study of the same design
        FEA_CHECKPOINT = os.path.abspath(argv[argv.index("--checkpoint") + 1])
    if "--subdir" in argv:                           # results/fea_overlay/<subdir>
        OUT_SUB = os.path.join(OUT_SUB, argv[argv.index("--subdir") + 1])
    class _Loose(pickle.Unpickler):                  # the FEA classes are not needed here
        def find_class(self, module, name):
            try:
                return super().find_class(module, name)
            except (ImportError, AttributeError):
                return type(name, (), {"__setstate__": lambda self, s: None})
    with open(FEA_CHECKPOINT, "rb") as fh:
        mat = _Loose(fh).load().get("MATERIAL")
    MATERIAL_NAME = (mat or {}).get("name", "").replace(" study", "")
    import cv2
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, HERE)
    import THESIS_fre_test_analysis as F
    video = "--video" in argv
    redo_fea = "--redo-fea" in argv
    res_dir = os.path.join(HERE, F.OUTPUT_DIR)
    out_dir = os.path.join(res_dir, OUT_SUB)
    os.makedirs(out_dir, exist_ok=True)
    tests, _ = F.find_tests(os.path.join(HERE, F.DATA_DIR), os.path.join(HERE, F.DAQ_DIR))
    tests = {t["name"]: t for t in tests}
    data, summary = {}, {}
    print(f"FEA design: {os.path.relpath(FEA_CHECKPOINT, CODE)}")
    only = argv[argv.index("--only") + 1].upper() if "--only" in argv else None
    for kind, name in TESTS.items():
        if only and kind != only:
            continue
        print(f"\n{name}")
        info = tests[name]
        r = F.load_result(os.path.join(res_dir, "tests", name))
        fea = load_fea(kind, out_dir, redo_fea)
        if fea["levels"][-1] < float(np.nanmax(r["delta"])) - 0.05:
            print(f"  NOTE: the FEA converged to {fea['levels'][-1]:.1f} mm, the test went to "
                  f"{np.nanmax(r['delta']):.2f} mm - deeper frames are not compared")
        A, t, e0 = register(r["ref_mm"], r["labels"], fea["xy_c"][0], fea["xy_r"][0])
        rot_deg = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
        print(f"  registration: rotation {rot_deg:.2f} deg; undeformed holes vs FEA outline: "
              f"rms {np.sqrt(np.nanmean(e0 ** 2)):.3f} mm, max {np.nanmax(np.abs(e0)):.3f} mm")
        t1 = time.time()
        dev = compare(r, fea, A, t)
        met, groups = per_frame_metrics(r, dev)
        print(f"  {len(dev)} frames compared in {time.time() - t1:.0f} s")
        lv = sorted(set(np.r_[np.arange(1, 22), STUDY_LEVELS]))
        table = level_table(r, dev, met, lv)
        curves = {"dist": binned_curve(r, met["contact"][:, 3]),
                  "mean_abs": binned_curve(r, met["contact"][:, 0]),
                  "resid": binned_curve(r, np.where(r["delta"] >= MIN_DELTA_FOR_RESID,
                                                    met["contact"][:, 2], np.nan))}
        pd.DataFrame(table).to_csv(os.path.join(out_dir, f"fea_vs_test_{name}.csv"), index=False,
                                   encoding="utf-8-sig")
        for row in table:
            if row["indentation_mm"] in STUDY_LEVELS:
                print(f"    {row['indentation_mm']:5.1f} mm: residual {row['contact_residual'] * 100:5.1f} %, "
                      f"mean |dev| {row['contact_mean_abs_dev_mm']:.2f} mm, mean distance "
                      f"{row['contact_mean_dist_to_fea_mm']:.2f} mm  (rear: residual "
                      f"{row['rear_residual'] * 100:.1f} %, mean |dev| {row['rear_mean_abs_dev_mm']:.2f} mm)")
        data[kind] = {"info": info, "r": r, "fea": fea, "A": A, "t": t, "dev": dev, "met": met,
                      "table": table, "curves": curves, "labels": r["labels"]}
        summary[name] = {"rotation_deg": rot_deg, "registration_rms_mm": float(np.sqrt(np.nanmean(e0 ** 2))),
                         "registration_max_mm": float(np.nanmax(np.abs(e0))),
                         "fea_max_mm": float(fea["levels"][-1]),
                         "levels": [{k: v for k, v in row.items() if not k.startswith("dev_")}
                                    for row in table if row["indentation_mm"] in STUDY_LEVELS]}
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump({"fea_checkpoint": FEA_CHECKPOINT, "hole_offset_mm": HOLE_OFFSET_MM, "tests": summary},
                  fh, indent=2, default=float)
    make_figures(F, data, out_dir)
    W, H = F.VIDEO_SIZE
    for kind, D in data.items():
        r, info = D["r"], D["info"]
        cap = cv2.VideoCapture(info["video"])
        crop = F._crop_box(r, tuple(int(v) for v in r["size"]))
        mappers = F.unpack_mappers(r)
        gap = float(r["gap"])
        panel = Panel(F, W - H, H, info, r, D["curves"], D["met"]["contact"], r["labels"], D["fea"]["levels"][-1])
        stills = {"registration": 0}
        load = np.nonzero(r["loading"] | r["hold"])[0]
        for lvl in (4.5, 10.5, 15.0, 21.5):
            j = load[np.argmin(np.abs(r["delta"][load] - lvl))]
            stills[f"{lvl:g}mm"] = int(j)
        for tag, k in stills.items():
            img = frame_image(F, cap, r, k, crop, panel, D["fea"], D["A"], D["t"], mappers, gap, D["dev"],
                              seek=True)
            fn = f"registration_{info['name']}.png" if tag == "registration" else f"preview_{info['name']}_{tag}.png"
            cv2.imwrite(os.path.join(out_dir, fn), img)
        cap.release()
        if video:
            path = os.path.join(out_dir, f"{info['name']}_fea_overlay.mp4")
            print(f"\nrendering {path}")
            panel = Panel(F, W - H, H, info, r, D["curves"], D["met"]["contact"], r["labels"], D["fea"]["levels"][-1])
            render(F, info, r, D["fea"], D["A"], D["t"], D["dev"], panel, path)
        plt.close(panel.fig)
    print(f"\ndone -> {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1:])

