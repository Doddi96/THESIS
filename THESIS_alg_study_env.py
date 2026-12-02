r"""
Preliminary Algorithm Study (CMA-ES vs BOBYQA vs MADS) -- the study's settings,
applied in-process on top of the unchanged production code.

fre_optimize_nonlinear (onl), fre_solver and fre_fea (in the parent folder) are
imported unchanged; only their module attributes are set in the study's own
processes (each study process / worker calls apply() first).

Study model:
  - coarse mesh from fre_mesh_coarse.FingerParams (~3mm elements, 6 ribs at
    9mm -> bulkhead 63mm, base plate 30mm, side sheet 0.8mm)
  - 25mm-diameter rod (radius 12.5mm), 12mm stroke; everything else of the
    loading as production (no-slip rigid cylinder, rod at 0.65 x length)
  - production objective: full-line curl match, weights 0.5/1/4/8 (stride 1
    on the 3mm rows = the production 3mm point spacing), load levels
    30/70/100% weighted 1/1/1.5, limits -7/+10mm, base cap >= -4mm for y<=3
  - control layout 'node_rows' as production: rows on each rib line and one
    element (3mm) either side, plus one row above the base and one below the
    bulkhead (20 rows), 5 mirrored points per row on lattice columns 1..5 of
    0..6 -> 60 variables (production: 60)

The production node_rows layout looks a control row up as lattice row
j = y (it assumes the 1mm production rows); NODE_ROWS_PATCH replaces that one
lookup with "the lattice row at height y" -- identical on the 1mm mesh, and
the only change needed for 3mm rows. It is patched on the class in the study
processes only.
"""
import os
import sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import copy
import numpy as np

# production modules (fre_optimize_nonlinear, fre_solver, fre_fea, fre_mesh_coarse,
# shear_lag_study, post_run_report, ...) live in the parent folder
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

STUDY_DIR = os.path.abspath("Preliminary Algorithm Study")

STROKE_MM = 12.0
ROD_RADIUS = 12.5               # 25mm diameter
MATCH_STRIDE = 1                # 3mm rows -> 3mm point spacing, as production
CTRL = dict(rib_offset=3.0, n_pts=5, edge_skip=1)
SOLVE_MAX_WALL_S = 60.0         # coarse solves take 2-5s alone (~2x under full load); production
                                # 600s vs 40-120s -> the same ~10x margin
SHEAR_WIN_HALF = 4.5            # shear_lag_study windows = half the 9mm rib pitch

_applied = [False]


def coarse_params():
    from fre_mesh_coarse import FingerParams
    return FingerParams()


def _node_rows_layout_any_pitch(self, mesh, params, c):
    """onl.SideDesign._node_rows_layout with the row lookup generalised from
    j = round(y) (1mm rows) to the lattice row whose height is y."""
    lat = mesh.lattice; nx = lat['nx']; n = c['n_pts']; s = c['edge_skip']
    assert n % 2 == 1, "node_rows needs an odd number of points per row"
    cols = np.linspace(s, nx - 1 - s, n)
    assert np.allclose(cols, np.round(cols)), \
        f"{n} points do not fall on lattice columns {s}..{nx-1-s}"
    cols = np.round(cols).astype(int)
    L = params.length; off = c['rib_offset']
    ribs = [L * k / (params.n_ribs + 1) for k in range(1, params.n_ribs + 1)]
    rows = [off] + [r + o for r in ribs for o in (-off, 0.0, off)] + [L - off]
    y_rows = np.array([lat['y_of_row'](j) for j in range(lat['ny_body'])])
    xy = []; f2i = []; hump = []; nind = 0; n_row_ind = (n + 1) // 2
    for y in rows:
        j = int(np.argmin(np.abs(y_rows - y)))
        assert abs(y_rows[j] - y) < 1e-9 and 0 < j < lat['ny_body'] - 1, y
        for k, i in enumerate(cols):
            p = mesh.nodes[lat['node_id'][(j, i, 0)]]
            xy.append((p[0], p[1])); f2i.append(nind + min(k, n - 1 - k))
        hump += [np.sin(np.pi * y / L)] * n_row_ind
        nind += n_row_ind
    self.ctrl_xy = np.array(xy); self.full_to_indep = np.array(f2i)
    self.n_indep = nind; self.seed_hump = np.array(hump)
    self.ctrl_rows = rows


def apply():
    """Set the study configuration on the imported production modules."""
    import fre_optimize_nonlinear as onl
    if _applied[0]:
        return onl
    onl.SideDesign._node_rows_layout = _node_rows_layout_any_pitch
    onl.P = coarse_params()
    onl.STROKE_MM = STROKE_MM
    onl.SURFACE_RADIUS = ROD_RADIUS
    onl.MATCH_STRIDE = MATCH_STRIDE
    onl.CTRL_LAYOUT = 'node_rows'
    onl.CTRL_RIB_OFFSET_MM = CTRL['rib_offset']
    onl.CTRL_NODE_PTS = CTRL['n_pts']
    onl.CTRL_NODE_EDGE_SKIP = CTRL['edge_skip']
    onl.SOLVE_MAX_WALL_S = SOLVE_MAX_WALL_S
    onl.CMA_START = 'flat'
    # shear_lag_study (used by post_run_report.py) reads onl.P at import and
    # sets its t_shell to 1.5 -> give it a throwaway copy of the coarse P
    P_keep = onl.P
    onl.P = copy.deepcopy(P_keep)
    import shear_lag_study as sls
    sls.WIN_HALF = SHEAR_WIN_HALF
    sls.WIN_LEN = 2 * SHEAR_WIN_HALF
    onl.P = P_keep
    _applied[0] = True
    return onl
