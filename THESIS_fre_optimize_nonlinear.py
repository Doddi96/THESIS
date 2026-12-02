r"""
================================================================================
 FRE FINGER — NONLINEAR DEFORMED-SHAPE-MATCHING OPTIMISATION
================================================================================
 The main script. Run:  python fre_optimize_nonlinear.py

 WHAT IT DOES
   1. Build + inspect the OPEN FRE finger.
   2. Deform it (corotational nonlinear solve, a rigid contact surface
      advancing against the contact face) and FREEZE the deformed
      contact-face profile at each load fraction as the MATCH TARGET.
   3. Build the ENCLOSED finger (ribs removed, two editable side sheets).
      Optimise side-sheet out-of-plane offset so that, deformed the SAME
      way, its contact-face profile reproduces the open finger's.
   4. Report deformed-shape overlays (money figures), convergence, reduced
      compliance (documentation only), STL, CSVs.

 OBJECTIVE = deformed contact-line shape match, NOT the zero-load compliance
 matrix (which is mode-blind). E cancels (displacement-driven contact,
 shared E), so this matches geometry-induced compliance distribution.

 PERFORMANCE: the search loop carries only solve + shape residual. C_reduced,
 STL, CSV, figures are produced ONCE after the optimiser finishes.

 FILES (4): fre_mesh.py, fre_fea.py, fre_solver.py, this file.
 DEPS: numpy scipy matplotlib numpy-stl cma
================================================================================
"""
import os, time, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")                       # comment out for interactive windows
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.interpolate import RBFInterpolator
from stl import mesh as stlmesh
import cma

from THESIS_fre_mesh import (FingerParams, build_finger, build_wall_thickness,
                      wall_eccentricity,
                      WALL_SIDE_A, WALL_SIDE_B, WALL_SPINE, WALL_FRONT,
                      WALL_BASE, WALL_TIP, WALL_RIB)
from THESIS_fre_solver import (solve_nonlinear, matched_set_nodes, matched_set_rows,
                        deformed_positions, SolverDivergence)


# ==============================================================================
# SECTION 1 — PARAMETERS
# ==============================================================================
SAVE_DIR = os.path.abspath("./fre_nl_output")
os.makedirs(SAVE_DIR, exist_ok=True)
CHECKPOINT_PATH = os.path.join(SAVE_DIR, "checkpoint.pkl")

P = FingerParams()
P.base_width      = 40.0
P.tip_width       = 8.0
P.length          = 91.0    # base-plate-to-bulkhead CENTER-TO-CENTER span --
                            # see FingerParams.n_elem_per_rib_gap
P.depth           = 20.0
P.t_shell         = 0.8    # enclosed side-sheet thickness -- frozen design
                           # default (see T_MIN below); the only remaining
                           # role of P.t_shell itself
P.n_ribs          = 6
P.rib_gap_frac    = 0.35
P.base_window_w   = 15.0
P.base_window_h   = 10.0
P.n_elem_per_rib_gap = 13    # EXACT elements per each of the 7 (n_ribs+1)
                             # evenly-spaced 13mm gaps (base->rib1, rib->rib,
                             # ..., rib6->bulkhead) -- divides the real 13mm
                             # center-to-center rib spacing perfectly
                             # (1mm/element). Body row count = 7*13+1 = 92.
P.n_width_div     = 12
P.n_depth_div     = 8
P.E               = 3.0      # Sylgard 184, E=3 MPa (datasheet, 200C cure)
P.nu              = 0.47

# Sylgard 184 tensile strength (MPa, datasheet). Used only by the post-run
# warn-only peak-membrane-stress check in run(); not a constraint.
SYLGARD184_TENSILE_MPA = 6.7
STRESS_WARN_FRAC       = 0.5   # warn above this fraction of the strength

# loading (drives the curl we match)
STROKE_MM     = 15.0
DRIVEN_Y_FRAC = 0.65

# Loading boundary condition: a rigid 30mm-diameter cylindrical presser
# advancing along the contact-face normal in UNILATERAL, frictionless-gap/
# sticking-contact penalty contact with a band of contact-face nodes (see
# fre_solver, load_mode='rigid_surface'/contact_force_mode='no_slip') -- the
# contact patch is whatever the geometry gives, not assumed. The open-finger
# target and every candidate solve always use the SAME BC (see _bc_kwargs)
# -- mixing them makes the residual meaningless.
SURFACE_RADIUS   = 15.0          # mm
DRIVEN_BAND_FRAC = 0.25          # band half-width, fraction of P.length


def _bc_kwargs():
    """solve_nonlinear kwargs for the current loading BC (module constants).
    Stored verbatim in checkpoints as 'BC'."""
    return dict(surface_radius=SURFACE_RADIUS, driven_band_frac=DRIVEN_BAND_FRAC)


LOAD_FRACS    = (0.3, 0.7, 1.0)
FRAC_WEIGHTS  = {0.3: 1.0, 0.7: 1.0, 1.0: 1.5}

# Curl-match point set + weighting (see build_match): every MATCH_STRIDE-th
# row of the mid-depth contact line from base to apex (apex always
# included), MINUS the rows that touched the rod in the OPEN solve (bonded
# to the rod under no-slip -> their position is set by the rod, not the
# design). Per-point weights by region:
#   bottom : base -> rod patch       MATCH_W_BOTTOM (pinned between the clamp
#            and the rod, barely design-driven)
#   mid    : rod patch -> top of the middle-third band (MATCH_BAND)   1.0
#   upper  : above that -> last rib  MATCH_W_UPPER
#   tip    : beyond the last rib     MATCH_W_TIP (the curl-back IS the Fin Ray
#            Effect)
# Residual normalised by the open finger's weighted DISPLACEMENT of those
# points, so % = error / curl.
MATCH_BAND     = 1.0 / 3.0
MATCH_STRIDE   = 3
MATCH_W_BOTTOM = 0.5
MATCH_W_UPPER  = 4.0
MATCH_W_TIP    = 8.0


def _match_config():
    """Current match settings; stored in checkpoints as 'MATCH'."""
    return dict(mode='full_line', stride=MATCH_STRIDE, band=MATCH_BAND,
                w_bottom=MATCH_W_BOTTOM, w_upper=MATCH_W_UPPER, w_tip=MATCH_W_TIP)


# nonlinear solve controls
N_SUB      = 1
MAX_NEWTON = 25
NEWTON_TOL = 1e-6           # tighter than 1e-4: the shape residual's sensitivity
                           # to out-of-plane offset is small, so a loose Newton
                           # tolerance was burying the z-gradient in solver
                           # noise and stalling the optimiser after one iteration.

# side-sheet design bounds
Z_OFFSET_MAX = 10.0  # OUTWARD limit (mm)
Z_OFFSET_MIN = -7.0  # INWARD limit (mm). Sign: + = away from the finger
                     # mid-plane on BOTH sheets, see SideDesign.apply's signB
Z_NORM_MM    = 7.0   # design-vector scale: z = x * Z_NORM_MM, so x0 and the
                     # CMA-ES sigma0 mean the same physical mm regardless of
                     # Z_OFFSET_MIN/MAX; bounds become [MIN, MAX]/Z_NORM_MM


def _z_limits():
    """(z_min, z_max, z_norm), stored in checkpoints as 'Z_LIMITS'."""
    return (Z_OFFSET_MIN, Z_OFFSET_MAX, Z_NORM_MM)


# Local INWARD floor near the base plate (the bolting bracket needs room and
# a deep sink at the first rows is hard to mould). (y_max_mm, z_floor_mm):
# side nodes with y <= y_max get offset >= z_floor. Applied after the
# Z_OFFSET_MIN/MAX clip. Stored in checkpoints as 'BASE_CAP'.
BASE_CAP = (3.0, -4.0)
T_MIN        = 0.6
T_MAX        = 3.0
T_STEP       = 0.05          # out-of-plane manufacturable step (mm)

# per-wall shell thickness. Every triangle gets one of three constant
# thicknesses -- plain UNIFORM-per-wall-group thickness, applied to BOTH the
# open and enclosed meshes' shared walls -- spine/contact-face ("slope"),
# base, ribs+bulkhead -- so the two fingers stay physically comparable; see
# build_wall_thickness in fre_mesh.py. The enclosed side sheet's own default
# (T_MIN/P.t_shell above) is UNCHANGED by this -- it stays a separate,
# softer design surface, deliberately not bumped to T_CONTACT_THICK.
T_CONTACT_THICK = 5.0        # spine + front flank/contact face ("slope") (mm)
T_BOTTOM_THICK  = 5.0        # base-plate thickness (mm)
T_RIB_THICK     = 2.0        # ribs + sealing bulkhead thickness (mm)


def _walls():
    """(T_CONTACT_THICK, T_BOTTOM_THICK, T_RIB_THICK); stored in checkpoints
    as 'WALLS'."""
    return (T_CONTACT_THICK, T_BOTTOM_THICK, T_RIB_THICK)


def use_checkpoint_walls(d):
    """Set the module wall thicknesses to those checkpoint `d` was optimised
    with. Replay scripts call this right after loading a checkpoint, BEFORE
    building any wall thickness (open finger or SideDesign)."""
    global T_CONTACT_THICK, T_BOTTOM_THICK, T_RIB_THICK
    T_CONTACT_THICK, T_BOTTOM_THICK, T_RIB_THICK = d['WALLS']
    return _walls()


def design_from_checkpoint(mesh, params, d):
    """SideDesign exactly as checkpoint `d` was optimised with."""
    return SideDesign(mesh, params, d['Z_LIMITS'], d['CTRL'], base_cap=d['BASE_CAP'])


# Control-point LAYOUT: rows on each of the 6 inner rib lines and
# +/-CTRL_RIB_OFFSET_MM from them (4-5-4mm vertical spacing on the 13mm rib
# pitch), plus one row CTRL_RIB_OFFSET_MM above the base plate and one below
# the bulkhead (20 rows); every row has exactly CTRL_NODE_PTS (odd) points
# placed ON mesh nodes: lattice columns i = CTRL_NODE_EDGE_SKIP ..
# nx-1-CTRL_NODE_EDGE_SKIP (i=0/nx-1 are the spine/front welds, i=1/nx-2 the
# nodes next to them -- skipped), evenly in lattice index -> the spacing
# scales with the row width (wider near the base, narrower at the top row).
# Mirror symmetry kept (the FRE works the same both ways). No edge anchors:
# edge points have the full bounds, same as every other point -- a steep
# slope right at the edge made the optimised surface hard to turn into a
# clean manufacturable solid. With nx=13: i = 2,4,6,8,10 -> 100 points,
# 60 variables.
CTRL_RIB_OFFSET_MM = 4.0
CTRL_NODE_PTS      = 5         # points per row (odd)
CTRL_NODE_EDGE_SKIP = 2        # first/last lattice column used


def _ctrl_config():
    """Current control-point layout; stored in checkpoints as 'CTRL'."""
    return dict(layout='node_rows', rib_offset=CTRL_RIB_OFFSET_MM,
                n_pts=CTRL_NODE_PTS, edge_skip=CTRL_NODE_EDGE_SKIP)


# sigma0 (initial step size): Hansen's own CMA-ES tutorial guideline is that
# 3*sigma0 should span roughly half the search-domain width, i.e. the optimum
# is expected within about x0 +/- 3*sigma0. Every design variable here is
# normalised to [-1,1] (domain width 2.0, half-width 1.0), so
# sigma0 = 1.0/3 =~ 0.333.
CMA_SIGMA0 = 1.0 / 3.0

# Hard evaluation-budget cap, enforced natively by CMA-ES's own 'maxfevals'
# stopping option (candidate generations simply stop being drawn once hit --
# NOT a mid-generation abort); the normal stop is CMA_STALL_GENS below.
CMA_MAXFEVALS = 3200   # 200 generations at popsize 16

# Fixed seed, for reproducibility of an otherwise-stochastic search.
CMA_SEED = 42

# Worker processes evaluating each CMA-ES generation in parallel. 0 = serial.
# Results are identical to serial.
CMA_N_WORKERS = 16

# Convergence stop: CMA-ES stops when the best residual improved by less
# than CMA_STALL_TOL (relative) over the last CMA_STALL_GENS generations;
# CMA_MAXFEVALS above stays as a hard cap. None = off (fixed budget only).
CMA_STALL_GENS = 20            # = 320 evals at popsize 16
CMA_STALL_TOL  = 0.005

# CMA-ES starting point (still a COLD start): 'flat' = zero offset
# everywhere. The reported baseline r0 is the start design's.
CMA_START = 'flat'

# Fail fast under the rigid-surface contact BC (see _solve_design): one solve
# attempt, capped at SOLVE_MAX_WALL_S seconds. A design that hits the cap
# scores like a failed one (the standard penalty). A wall-time cap makes
# rejection of a borderline-slow design depend on machine load -- keep the
# cap well above normal solve times.
SOLVE_FAIL_FAST  = True
SOLVE_MAX_WALL_S = 600.0

# Crash-safe CMA-ES. After EVERY generation _drive_cma writes
# SAVE_DIR/CMA_STATE_FILE (atomically): the pickled CMAEvolutionStrategy, the
# generation count, history (incl. per-generation designs), best-so-far, the
# eval counter, numpy's global RNG state and a config fingerprint -- so an
# interrupted run can be resumed from exactly where it stopped. Writing the
# state costs ~ms.
CMA_STATE_FILE = 'cma_state.pkl'


def _run_fingerprint(design):
    """Settings that must be identical for a resume to be valid."""
    return dict(t_shell=float(P.t_shell), E=float(P.E), base_width=float(P.base_width), walls=_walls(),
                base_cap=BASE_CAP,
                match=_match_config(), ctrl=_ctrl_config(),
                z_limits=_z_limits(), bc=_bc_kwargs(), seed=CMA_SEED, sigma0=CMA_SIGMA0,
                maxfevals=CMA_MAXFEVALS, start=CMA_START, nz=design.nz, nt=design.nt,
                fail_fast=(SOLVE_FAIL_FAST, SOLVE_MAX_WALL_S))


def _save_cma_state(state):
    path = os.path.join(SAVE_DIR, CMA_STATE_FILE)
    tmp = path + '.tmp'
    try:
        with open(tmp, 'wb') as fh:
            pickle.dump(state, fh)
        os.replace(tmp, path)
    except Exception as e:                      # never kill the run over this
        print(f"      WARNING: could not save {CMA_STATE_FILE}: {e}")


# ==============================================================================
# SECTION 2 — VISUAL HELPERS
# ==============================================================================
def wall_colors(tri_wall):
    cmap = {WALL_SIDE_A:'#bcd8f7', WALL_SIDE_B:'#bcd8f7', WALL_SPINE:'#ffd9a6',
            WALL_FRONT:'#ff9e9e', WALL_BASE:'#d0d0d0', WALL_TIP:'#d0d0d0',
            WALL_RIB:'#a9e6a9'}
    return [cmap[w] for w in tri_wall]

def _extent(m, pad=0.0):
    xr=(m.nodes[:,0].min()-pad, m.nodes[:,0].max()+pad)
    yr=(m.nodes[:,1].min(),     m.nodes[:,1].max())
    zr=(m.nodes[:,2].min()-pad, m.nodes[:,2].max()+pad)
    return xr,yr,zr

def show_mesh(m, title, save):
    fig=plt.figure(figsize=(8,7)); ax=fig.add_subplot(111,projection='3d')
    ax.add_collection3d(Poly3DCollection(m.nodes[m.tris],
        facecolors=wall_colors(m.tri_wall), edgecolors='k',
        linewidths=0.2, alpha=0.9))
    cn=m.nodes[m.node_tags['contact_reduced']]
    ax.scatter(cn[:,0],cn[:,1],cn[:,2],c='red',s=30,depthshade=False,label='contact line')
    for tag,mk,lbl in (('fixed_full','^','fixed 6-DOF'),('fixed_trans','s','fixed transl')):
        if tag in m.node_tags and m.node_tags[tag]:
            fn=m.nodes[m.node_tags[tag]]
            ax.scatter(fn[:,0],fn[:,1],fn[:,2],c='black',marker=mk,s=60,depthshade=False,label=lbl)
    xr,yr,zr=_extent(m)
    ax.set_xlim(*xr);ax.set_ylim(*yr);ax.set_zlim(*zr)
    ax.set_box_aspect((xr[1]-xr[0],yr[1]-yr[0],zr[1]-zr[0]))
    ax.set_xlabel('x (mm)');ax.set_ylabel('y (mm)');ax.set_zlabel('z (mm)')
    ax.set_title(title);ax.legend(loc='upper left',fontsize=8)
    plt.tight_layout();fig.savefig(save,dpi=130,bbox_inches='tight');plt.close(fig)


def _clamp_full_base(m):
    """
    Expands the base-plate clamp from the default 8 corner nodes to EVERY
    base-plate node, translation-only (u,v,w fixed, rotations free) --
    modeling the plate resting/bolted flat against a rigid mount over its
    whole footprint, not just at 8 points.

    The 4 camera-cutout corners stay in node_tags['fixed_full'] UNCHANGED
    (still the actual bolt holes, still full 6-DOF); every OTHER node
    referenced by a WALL_BASE triangle -- which already includes the
    original 4 footprint corners, so nothing is lost -- replaces
    node_tags['fixed_trans']. Mutates `m` in place.
    """
    base_nodes = set(np.unique(m.tris[m.tri_wall == WALL_BASE]).tolist())
    already_full = set(m.node_tags['fixed_full'])
    m.node_tags['fixed_trans'] = sorted(base_nodes - already_full)


# ==============================================================================
# SECTION 3 — SIDE-SHEET DESIGN PARAMETERISATION
# ==============================================================================
class SideDesign:
    def __init__(self, mesh, params, z_limits=None, ctrl=None, base_cap='default'):
        # z_limits=(z_min, z_max, z_norm); None = current module settings.
        # ctrl = control-point layout dict (_ctrl_config()); None = current.
        # base_cap = (y_max, z_floor) or None (no cap); 'default' = BASE_CAP.
        # To replay a checkpoint use design_from_checkpoint(mesh, P, d).
        self.m=mesh; self.p=params
        self.z_min, self.z_max, self.z_norm = z_limits or _z_limits()
        self.ctrl = ctrl or _ctrl_config()
        self.base_cap = BASE_CAP if base_cap == 'default' else base_cap
        self.side_nodes=np.array(mesh.node_tags['side'])
        self.side_tris=np.array(mesh.tri_tags['side'])
        self.base_z=mesh.nodes[:,2].copy()
        self.is_sideB=mesh.nodes[self.side_nodes,2]>params.depth/2
        if self.ctrl['layout'] == 'node_rows':
            self._node_rows_layout(mesh, params, self.ctrl)
        else:
            raise ValueError(f"unknown control layout {self.ctrl['layout']!r}")
        self.node_xy=mesh.nodes[self.side_nodes,:2]
        cents=mesh.nodes[mesh.tris[self.side_tris]].mean(axis=1)
        self.tri_xy=cents[:,:2]
        self.nz=self.n_indep
        self.nt=0     # thickness is not a design variable -- apply() just
                      # uses the nominal p.t_shell everywhere (see below)
        # shared-wall thickness (spine/face/base/ribs+bulkhead) for THIS
        # (enclosed) mesh -- same uniform-per-wall-group profile as the open
        # finger, so the two stay comparable. side_tris get overwritten in
        # apply() below with p.t_shell -- this is only the non-design-
        # surface base.
        self.base_thickness=build_wall_thickness(
            mesh,params,T_CONTACT_THICK,T_BOTTOM_THICK,T_RIB_THICK)[0]

    def _node_rows_layout(self, mesh, params, c):
        """Rows on each inner rib line and +/-c['rib_offset'] from it, plus
        one row c['rib_offset'] above the base plate and one below the
        bulkhead (7th rib); c['n_pts'] (odd) points per row ON the mesh nodes
        of lattice columns c['edge_skip'] .. nx-1-c['edge_skip'], evenly
        spaced in lattice index; mirror i <-> nx-1-i."""
        lat=mesh.lattice; nx=lat['nx']; n=c['n_pts']; s=c['edge_skip']
        assert n % 2 == 1, "node_rows needs an odd number of points per row"
        cols=np.linspace(s, nx-1-s, n)
        assert np.allclose(cols, np.round(cols)), \
            f"{n} points do not fall on lattice columns {s}..{nx-1-s}"
        cols=np.round(cols).astype(int)
        L=params.length; off=c['rib_offset']
        ribs=[L*k/(params.n_ribs+1) for k in range(1,params.n_ribs+1)]
        rows=[off]+[r+o for r in ribs for o in (-off,0.0,off)]+[L-off]
        xy=[]; f2i=[]; hump=[]; nind=0; n_row_ind=(n+1)//2
        for y in rows:
            j=int(round(y)); assert abs(j-y)<1e-9 and 0<j<lat['ny_body']-1, y
            for k,i in enumerate(cols):
                p=mesh.nodes[lat['node_id'][(j,i,0)]]
                xy.append((p[0],p[1])); f2i.append(nind+min(k,n-1-k))
            hump+=[np.sin(np.pi*y/L)]*n_row_ind
            nind+=n_row_ind
        self.ctrl_xy=np.array(xy); self.full_to_indep=np.array(f2i)
        self.n_indep=nind; self.seed_hump=np.array(hump)
        self.ctrl_rows=rows

    def x0(self):
        # NORMALISED design vector: all entries O(1). z is scaled by
        # z_norm; un-normalised inside apply().
        #
        # z is SEEDED with a small corrugation (not flat) so the out-of-plane
        # gradient is non-degenerate from the start. The seed is a single
        # gentle hump along the length (y), symmetric in x (which the mirror
        # parameterisation preserves), decaying to 0 at the base and 7th-rib
        # ends where the sheet is clamped to frozen geometry.
        z_seed = np.zeros(self.nz)
        if Z_SEED_AMP > 0.0:
            # one hump value per independent variable (built by the layout)
            z_seed = (Z_SEED_AMP / self.z_norm) * self.seed_hump
        return z_seed

    def bounds(self):
        # normalised bounds
        return [(self.z_min / self.z_norm, self.z_max / self.z_norm)] * self.nz

    def _denorm(self, x):
        return x[:self.nz] * self.z_norm

    def _rbf(self, ctrl_vals, target_xy):
        return RBFInterpolator(self.ctrl_xy, ctrl_vals,
                               kernel='thin_plate_spline', smoothing=0.0)(target_xy)

    def apply(self, x):
        z_indep = self._denorm(x)
        z_ctrl=z_indep[self.full_to_indep]
        z_node=np.clip(self._rbf(z_ctrl,self.node_xy),self.z_min,self.z_max)
        if self.base_cap is not None:       # inward floor near the base
            y_cap, z_floor = self.base_cap
            z_node=np.where(self.node_xy[:,1] <= y_cap + 1e-9, np.maximum(z_node, z_floor), z_node)
        nodes=self.m.nodes.copy()
        signB=np.where(self.is_sideB,1.0,-1.0)
        nodes[self.side_nodes,2]=self.base_z[self.side_nodes]+signB*z_node

        thickness=self.base_thickness.copy()
        # side sheet frozen at its own default (NOT T_CONTACT_THICK -- the
        # side sheet is a continuous shell standing in for a discrete rib
        # linkage; it needs to stay softer to retain match-shape freedom)
        thickness[self.side_tris]=self.p.t_shell
        return nodes, thickness


# initial corrugation seed: a flat wall is first-order DEAD to out-of-plane
# offset (a flat plate's bending resistance barely changes under an
# infinitesimal normal bump), so starting flat leaves the optimiser with a
# near-zero z-gradient and it only ever thins the wall. Seeding a small
# non-flat corrugation makes the z-offset gradient non-degenerate from the
# start, so the shape freedom is actually exercised. Amplitude in mm; the
# pattern is a gentle single hump along the length, decaying to the clamped
# edges. Set to 0.0 to recover a flat start.
Z_SEED_AMP   = 1.5


# ==============================================================================
# SECTION 4 — REDUCED COMPLIANCE (DOCUMENTATION ONLY, computed once)
# ==============================================================================
def reduced_compliance(nodes, mesh, thickness):
    from THESIS_fre_fea import assemble_K, guyan_reduce, DOF_PER_NODE
    K=assemble_K(nodes, mesh.tris, P.E, P.nu, thickness,
                 eccentricity=wall_eccentricity(mesh, thickness))
    cr=mesh.node_tags['contact_reduced']
    master=np.array([DOF_PER_NODE*n+2 for n in cr])
    fixed=[]
    for tag,nd in (('fixed_full',6),('fixed_trans',3)):
        for n in mesh.node_tags[tag]:
            fixed+=list(range(DOF_PER_NODE*n,DOF_PER_NODE*n+nd))
    fixed=np.array(sorted(set(fixed)))
    K_red,_=guyan_reduce(K,master,fixed)
    return np.linalg.inv(K_red)


def deformed_positions_override(mesh, nodes, U, node_ids):
    Un=U.reshape(mesh.n_nodes,6)
    return nodes[node_ids]+Un[node_ids,:3]


# ==============================================================================
# CHECKPOINT — separates the EXPENSIVE optimisation from reporting/export, so
# a plotting bug, a locked CSV, or wanting one more figure never requires
# re-running the (potentially hours-long) nonlinear optimisation. Only the
# raw, cheap-to-persist results are saved (design vector + the two solves);
# meshes/targets/match-sets are all cheaply rebuilt from these on reload.
# ==============================================================================
def _save_checkpoint(x_opt, res_open, res_opt, history, r0, r_opt):
    data = dict(P=P,
               x_opt=x_opt, res_open=res_open, res_opt=res_opt,
               history=history, r0=r0, r_opt=r_opt,
               BC=_bc_kwargs(),
               MATCH=_match_config(),
               Z_LIMITS=_z_limits(),
               CTRL=_ctrl_config(),
               CMA_START=CMA_START,
               FAIL_FAST=(SOLVE_FAIL_FAST, SOLVE_MAX_WALL_S),
               WALLS=_walls(),
               BASE_CAP=BASE_CAP)
    try:
        with open(CHECKPOINT_PATH, 'wb') as fh:
            pickle.dump(data, fh)
        print(f"      saved checkpoint.pkl -- re-run report_from_checkpoint() any time "
              f"to redo figures/exports without re-optimising")
    except OSError as e:
        print(f"      WARNING: could not save checkpoint.pkl: {e}")


def report_from_checkpoint(path=None):
    """
    Redo ONLY reporting + export from a saved checkpoint (no re-optimisation).
    Use this to fix/regenerate figures or CSVs -- e.g. after an export crash
    from a locked file, or after adding a new figure -- without waiting
    through the nonlinear solves again.
    """
    global P
    path = path or CHECKPOINT_PATH
    with open(path, 'rb') as fh:
        d = pickle.load(fh)
    P = d['P']
    use_checkpoint_walls(d)

    m_open = build_finger(P, enclosed=False)
    m_enc  = build_finger(P, enclosed=True)
    _clamp_full_base(m_open)
    _clamp_full_base(m_enc)
    design = design_from_checkpoint(m_enc, P, d)
    nodes_opt, thick_opt = design.apply(d['x_opt'])
    m_opt = build_finger(P, enclosed=True); m_opt.nodes = nodes_opt

    res_open, res_opt = d['res_open'], d['res_opt']
    mt = build_match(m_open, m_enc, res_open, cfg=d['MATCH'])
    match_open, match_enc, targets = mt['match_open'], mt['match_enc'], mt['targets']

    print("[5/6] Rendering results (from checkpoint, no re-optimisation)...")
    try:
        _report(m_open,m_opt,design,thick_opt,res_open,res_opt,targets,
                match_open,match_enc,d['history'],d['r0'],d['r_opt'])
    except Exception as e:
        print(f"      WARNING: reporting failed: {e}")

    print("[6/6] Exporting STL + CSV (from checkpoint)...")
    _export(m_opt,design,thick_opt,d['x_opt'],nodes_opt)
    print("done.")


# ==============================================================================
# SECTION 5 — MAIN
# ==============================================================================
def peak_membrane_stress_check(mesh, nodes, thickness, res, verbose=True):
    """
    Warn-only material sanity check: peak von Mises MEMBRANE stress (MPa)
    over all elements and LOAD_FRACS, vs STRESS_WARN_FRAC *
    SYLGARD184_TENSILE_MPA. Membrane only (the CST in-plane strain at the
    node/reference surface) -- the bending (through-thickness) stress is NOT
    included, so this is a lower bound on the true peak surface stress.
    Returns (peak_MPa, frac).
    """
    from THESIS_fre_solver import build_cr_elements, build_element_batch, _batched_membrane_stress
    ecc = wall_eccentricity(mesh, thickness)
    batch = build_element_batch(build_cr_elements(nodes, mesh.tris, P.E, P.nu,
                                                  thickness, ecc))
    peak, peak_f = 0.0, None
    for f in LOAD_FRACS:
        U = res[f].reshape(-1, 6)
        N = _batched_membrane_stress(batch, nodes + U[:, :3], U[:, 3:])
        s = N / thickness[:, None]
        vm = np.sqrt(s[:, 0]**2 - s[:, 0]*s[:, 1] + s[:, 1]**2 + 3.0*s[:, 2]**2)
        vm[batch['degenerate']] = 0.0
        if vm.max() > peak:
            peak, peak_f = float(vm.max()), f
    lim = STRESS_WARN_FRAC * SYLGARD184_TENSILE_MPA
    if verbose:
        print(f"      peak von Mises membrane stress: {peak:.3f} MPa at "
              f"{peak_f*100:.0f}% stroke (Sylgard 184 tensile "
              f"{SYLGARD184_TENSILE_MPA} MPa; warn above {lim:.2f} MPa)")
        if peak > lim:
            print(f"      WARNING: peak membrane stress exceeds "
                  f"{STRESS_WARN_FRAC*100:.0f}% of Sylgard 184 tensile strength "
                  f"(membrane only -- bending stress would add to this)")
    return peak, peak_f


def build_match(m_open, m_enc, res_open, cfg=None):
    """
    The curl-match point set, per-point weights, frozen targets and
    normalisation, for cfg (default: current module settings, see
    _match_config). Rows index the contact_reduced list (mid-depth front-
    face line, base->apex), which corresponds one-to-one between the open
    and enclosed meshes.

    Returns dict(rows, w, region, match_open, match_enc, targets, scale):
    the residual is sqrt(sum_f FRAC_WEIGHTS[f] sum_i w_i |x_i - target_i|^2)
    / scale.
    """
    cfg = cfg or _match_config()
    meta = res_open['_meta']; j_driven = meta['j_driven']
    cr_o = m_open.node_tags['contact_reduced']
    cr_e = m_enc.node_tags['contact_reduced']
    assert len(cr_o) == len(cr_e)
    n = len(cr_o)
    # rod patch = mid-line rows that touched the rod at any level of the
    # open solve (line BC: the driven row)
    touched = set(meta.get('ever_engaged') or [])
    rod_rows = [r for r in range(n) if cr_o[r] in touched] or [j_driven]
    lo, hi = min(rod_rows), max(rod_rows)
    rows = list(range(0, n, cfg['stride']))
    if n - 1 not in rows:
        rows.append(n - 1)
    rows = [r for r in rows if not lo <= r <= hi]
    j_last_rib = m_open.lattice['j_last_rib']
    j_upper = int(round((0.5 + cfg['band'] / 2) * (n - 1))) + 1  # above mid band
    region = ['bottom' if r < lo else 'tip' if r > j_last_rib
              else 'upper' if r >= j_upper else 'mid' for r in rows]
    wmap = dict(bottom=cfg['w_bottom'], mid=1.0,
                upper=cfg.get('w_upper', 1.0), tip=cfg['w_tip'])
    w = np.array([wmap[g] for g in region])
    match_open = [cr_o[r] for r in rows]
    match_enc = [cr_e[r] for r in rows]
    targets = {f: deformed_positions(m_open, res_open[f], match_open) for f in LOAD_FRACS}
    ref = m_open.nodes[match_open]                   # displacement-normalised
    scale = np.sqrt(sum(FRAC_WEIGHTS[f] * np.sum(w[:, None] * (targets[f] - ref)**2)
                        for f in LOAD_FRACS)) + 1e-12
    return dict(rows=rows, w=w, region=region, match_open=match_open,
                match_enc=match_enc, targets=targets, scale=scale)


def match_residual(mt, m_enc, nodes, res):
    """Residual of an enclosed solve `res` against build_match output `mt`."""
    sq = 0.0
    for f in LOAD_FRACS:
        pos = deformed_positions_override(m_enc, nodes, res[f], mt['match_enc'])
        sq += FRAC_WEIGHTS[f] * np.sum(mt['w'][:, None] * (pos - mt['targets'][f])**2)
    return float(np.sqrt(sq) / mt['scale'])


def _build_objective(m_enc, design, match_enc, targets, fro_scale, w=None):
    """
    Builds the shape-match objective(x) and its supporting state.
    Returns (objective, history, best, warm, ncall).

    w = per-matched-point weights (build_match); None = all 1.
    """
    w = np.ones(len(match_enc)) if w is None else np.asarray(w, dtype=float)
    history={'it':[],'res':[]}; best={'res':np.inf,'x':None}; last={'r':None}

    warm = {'U': None}          # kept for API symmetry with _solve_design's
                                # seed argument; the rigid-surface contact BC
                                # never warm-starts (see _solve below)
    def _solve(nodes, thick, U0=None):
        bc = _bc_kwargs()
        # no warm start under contact -- the solve is incremental from the
        # undeformed state (the presser advances from 0); starting from a
        # neighbour's FULL-stroke field would put the finger 15mm past a
        # presser sitting at ~1mm.
        seed = None
        res = _solve_design(m_enc, nodes, thick, bc, seed)
        if res is not None and res.get('_Ufull') is not None:
            warm['U'] = res['_Ufull']
        return res

    ncall=[0]
    def objective(x):
        nodes,thick=design.apply(x)
        res=_solve(nodes,thick)
        r = None if res is None else _weighted_residual(
            m_enc, nodes, res, match_enc, w, targets, fro_scale)
        return record(x, r)

    def record(x, r):
        """Bookkeeping for one evaluated design (r=None: solve failed ->
        penalty). Split out of objective() so the parallel CMA-ES path
        (_eval_worker) can record its results here in candidate order --
        identical to what the serial path would have logged."""
        ncall[0]+=1
        if r is None:
            return 10.0
        last['r']=r
        if r<best['res']:
            best['res']=r; best['x']=x.copy()
            # print only when we find a NEW best, so progress is visible even
            # inside a long search
            print(f"      eval {ncall[0]:4d}: new best residual = {r*100:.3f}%")
            # incremental checkpoint on every improvement, so a crash mid-run
            # still leaves a recoverable best design + the log's context for
            # how far the run got.
            try:
                with open(os.path.join(SAVE_DIR, 'best_so_far.pkl'), 'wb') as fh:
                    pickle.dump(dict(x=best['x'], r=best['res'], ncall=ncall[0]), fh)
            except OSError as e:
                print(f"      WARNING: could not save best_so_far.pkl: {e}")
        return r

    objective.record = record
    objective.ncall = ncall          # for the resume state
    return objective, history, best, warm, ncall


def _solve_design(m_enc, nodes, thick, bc, seed=None):
    """One enclosed-design solve. SOLVE_FAIL_FAST: ONE attempt only (the
    contact solve already sub-steps and cuts back internally) with a
    SOLVE_MAX_WALL_S cap; None if it fails."""
    ecc = wall_eccentricity(m_enc, thick)
    attempts = ((N_SUB, seed), (4, None))
    extra = {}
    if SOLVE_FAIL_FAST:
        attempts = attempts[:1]
        extra = dict(max_wall_s=SOLVE_MAX_WALL_S)
    for ns, s in attempts:
        try:
            return solve_nonlinear(m_enc,P,thick,stroke_mm=STROKE_MM,
                driven_y_frac=DRIVEN_Y_FRAC,load_fracs=LOAD_FRACS,n_sub=ns,
                max_newton=MAX_NEWTON,tol=NEWTON_TOL,verbose=False,
                node_override=nodes,U0=s,return_full=True,k_drive=1e4,
                eccentricity=ecc, **bc, **extra)
        except Exception:
            continue
    return None


def _weighted_residual(m_enc, nodes, res, match_enc, w, targets, scale):
    sq=0.0
    for f in LOAD_FRACS:
        pos=deformed_positions_override(m_enc,nodes,res[f],match_enc)
        sq+=FRAC_WEIGHTS[f]*np.sum(w[:,None]*(pos-targets[f])**2)
    return np.sqrt(sq)/scale


# --- parallel CMA-ES generation evaluation ---------------------------------
# Under the rigid-surface contact BC every evaluation is a PURE function of x
# (no warm start, see _build_objective._solve), so evaluating a generation's
# candidates in worker processes gives exactly the serial result -- only
# faster (no-slip solves are ~2min each). Workers rebuild the enclosed mesh
# from the pickled P (the lattice holds closures, so meshes don't pickle).
_WK = {}


def _eval_worker_init(P_, bc, match_enc, w, targets, scale, z_limits, ctrl, base_cap, walls):
    global P, T_CONTACT_THICK, T_BOTTOM_THICK, T_RIB_THICK
    P = P_
    T_CONTACT_THICK, T_BOTTOM_THICK, T_RIB_THICK = walls   # match the parent process
    m_enc = build_finger(P, enclosed=True)
    _clamp_full_base(m_enc)
    _WK.update(m_enc=m_enc, design=SideDesign(m_enc, P, z_limits, ctrl, base_cap), bc=bc,
               match_enc=match_enc, w=np.asarray(w, float), targets=targets,
               scale=scale)


def _eval_worker(x):
    """Residual of design x, or None if the solve failed."""
    k = _WK
    nodes, thick = k['design'].apply(np.asarray(x, dtype=float))
    res = _solve_design(k['m_enc'], nodes, thick, k['bc'], None)
    if res is None:
        return None
    return float(_weighted_residual(k['m_enc'], nodes, res, k['match_enc'],
                                    k['w'], k['targets'], k['scale']))


def _make_eval_pool(n_workers, mt):
    import multiprocessing as mp
    return mp.get_context('spawn').Pool(
        n_workers, initializer=_eval_worker_init,
        initargs=(P, _bc_kwargs(), mt['match_enc'],
                  mt['w'], mt['targets'], mt['scale'], _z_limits(), _ctrl_config(),
                  BASE_CAP, _walls()))


def _drive_cma(objective, best, x0, r0, bounds, history, maxfevals,
               max_generations=None, verbose=True, pool=None, sigma0=None,
               state_extra=None):
    """
    CMA-ES driver (Hansen's CMA-ES via the `cma` PyPI package). Calls
    objective(x) over the normalised [-1,1] design-vector space; CMA-ES's
    own 'bounds' option enforces the box constraint natively (candidate
    solutions are resampled/reflected inside the library).

    maxfevals: hard cap on total objective() calls.
    max_generations: optional ADDITIONAL cap on generation count.

    A failed solve's objective() penalty is a plain finite float, handled
    exactly like any other candidate -- CMA-ES only ever uses the RANKS of
    the fitness values it's given (not their magnitudes) for its covariance
    update, so a penalty outlier alongside normal O(0.01) residuals is
    treated like any other "worst candidate in this generation".

    Per-generation entries are appended to history['it']/['res'] -- one per
    CMA-ES generation, logging best['res'] (the global-best-so-far the
    objective() closure already tracks internally).

    Returns (x_best, f_best, es).
    """
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    opts = {'bounds': [lo.tolist(), hi.tolist()],
            'maxfevals': maxfevals,
            'seed': CMA_SEED,
            'verbose': 3 if verbose else -3}
    sigma0 = CMA_SIGMA0 if sigma0 is None else sigma0
    es = cma.CMAEvolutionStrategy(np.asarray(x0, dtype=float).tolist(), sigma0, opts)
    gen = 0
    print(f"      CMA-ES: popsize(lambda)={es.popsize}, dim={len(x0)}, "
          f"sigma0={sigma0:.4f}, maxfevals={maxfevals}"
          + (f", max_generations={max_generations}" if max_generations else ""))
    while not es.stop():
        gen += 1
        gt0 = time.time()
        solutions = es.ask()
        if pool is None:
            fitnesses = [objective(np.asarray(s, dtype=float)) for s in solutions]
        else:
            # evaluate in parallel, record in candidate order
            rs = pool.map(_eval_worker, [np.asarray(s, dtype=float) for s in solutions])
            fitnesses = [objective.record(np.asarray(s, dtype=float), r)
                         for s, r in zip(solutions, rs)]
        es.tell(solutions, fitnesses)
        history['it'].append(gen); history['res'].append(best['res'])
        # best-so-far design + eval count per generation, for post-run
        # convergence plots of FRE / stiffness metrics
        history.setdefault('x', []).append(None if best['x'] is None else np.array(best['x']))
        history.setdefault('evals', []).append(int(es.result.evaluations))
        if verbose:
            print(f"      gen {gen:4d}: pop best={min(fitnesses)*100:.3f}%  "
                  f"overall best={best['res']*100:.3f}%  "
                  f"evals={es.result.evaluations}  gen_time={time.time()-gt0:.1f}s")
        if state_extra is not None:          # crash-safe state
            _save_cma_state(dict(es=es, gen=gen, history=history,
                                 best=dict(res=best['res'], x=best['x']),
                                 ncall=objective.ncall[0], np_rng=np.random.get_state(),
                                 **state_extra))
        if max_generations is not None and gen >= max_generations:
            break
        h = history['res']
        if (CMA_STALL_GENS is not None and len(h) > CMA_STALL_GENS
                and h[-1] > h[-1 - CMA_STALL_GENS] * (1.0 - CMA_STALL_TOL)):
            print(f"      CMA-ES converged: best improved < {CMA_STALL_TOL*100:.1f}% "
                  f"over the last {CMA_STALL_GENS} generations "
                  f"({h[-1 - CMA_STALL_GENS]*100:.3f}% -> {h[-1]*100:.3f}%) -- stopping")
            break
    stop_reason = es.stop()
    if stop_reason:
        print(f"      CMA-ES stopped: {stop_reason}")
    return np.asarray(es.result.xbest), es.result.fbest, es


def run():
    print("="*76)
    print(" FRE FINGER — NONLINEAR DEFORMED-SHAPE-MATCHING OPTIMISATION")
    print("="*76)

    print("\n[1/6] Building + inspecting OPEN finger...")
    m_open=build_finger(P,enclosed=False)
    _clamp_full_base(m_open)
    print(f"      {len(m_open.node_tags['fixed_trans'])} base nodes translation-fixed")
    print(f"      {m_open.n_nodes} nodes, {m_open.n_tris} tris")
    show_mesh(m_open,"OPEN FRE finger (reference)",
              os.path.join(SAVE_DIR,"fig1_open_mesh.png"))

    t_open,t_open_info=build_wall_thickness(
        m_open,P,T_CONTACT_THICK,T_BOTTOM_THICK,T_RIB_THICK,verbose=True)
    ecc_open=wall_eccentricity(m_open,t_open)

    print("\n[2/6] Deforming OPEN finger -> freezing match targets...")
    print(f"      loading BC: {_bc_kwargs()}")
    t0=time.time()
    res_open=solve_nonlinear(m_open,P,t_open,stroke_mm=STROKE_MM,
        driven_y_frac=DRIVEN_Y_FRAC,load_fracs=LOAD_FRACS,n_sub=N_SUB,
        max_newton=MAX_NEWTON,tol=NEWTON_TOL,verbose=True,k_drive=1e4,
        eccentricity=ecc_open, **_bc_kwargs())
    print(f"      open solve done ({time.time()-t0:.1f}s)")

    print("\n[3/6] Building ENCLOSED finger + design space...")
    m_enc=build_finger(P,enclosed=True)
    _clamp_full_base(m_enc)
    print(f"      {len(m_enc.node_tags['fixed_trans'])} base nodes translation-fixed")
    design=SideDesign(m_enc,P)
    mt=build_match(m_open,m_enc,res_open)
    match_open,match_enc,targets=mt['match_open'],mt['match_enc'],mt['targets']
    print(f"      match: {_match_config()}")
    print(f"      matched set: {len(match_open)} points "
          + ", ".join(f"{g}={mt['region'].count(g)}" for g in ('bottom','mid','upper','tip'))
          + f"; frozen at {LOAD_FRACS}")
    print(f"      {m_enc.n_nodes} nodes, {m_enc.n_tris} tris")
    print(f"      design variables: {design.nz} z + {design.nt} t = {design.nz+design.nt}")

    print("\n[4/6] Optimising side-sheet shape to match the curl...")
    objective, history, best, warm, ncall = _build_objective(
        m_enc, design, match_enc, targets, mt['scale'], w=mt['w'])

    # CMA_START 'flat' (zero offset) or 'seed' (the 1.5mm hump)
    x0=design.x0()
    if CMA_START == 'flat':
        x0=np.zeros(design.nz)
    r0=objective(x0)
    print(f"      baseline ({CMA_START} start) shape residual: {r0*100:.2f}%")

    t0=time.time()
    print(f"      driver: CMA-ES")
    pool = None
    if CMA_N_WORKERS > 0:
        pool = _make_eval_pool(CMA_N_WORKERS, mt)
        # the parallel path must reproduce the serial objective exactly
        r0_par = pool.apply(_eval_worker, (x0,))
        print(f"      parallel evaluation: {CMA_N_WORKERS} workers; x0 check "
              f"serial {r0*100:.6f}% vs worker {r0_par*100:.6f}%")
        if r0_par is None or abs(r0_par - r0) > 1e-9 * max(1.0, r0):
            pool.terminate()
            raise RuntimeError("parallel x0 residual differs from serial -- aborting")
    x_start, sigma0 = x0, CMA_SIGMA0
    fp = _run_fingerprint(design)
    try:
        _drive_cma(objective, best, x_start, r0, design.bounds(), history,
                  maxfevals=CMA_MAXFEVALS, pool=pool, sigma0=sigma0,
                  state_extra=dict(fingerprint=fp, x_start=np.asarray(x_start),
                                   sigma0=sigma0, r0=r0))
    finally:
        if pool is not None:
            pool.close(); pool.join()
    dt=time.time()-t0

    x_opt=best['x']; nodes_opt,thick_opt=design.apply(x_opt)
    res_opt=solve_nonlinear(m_enc,P,thick_opt,stroke_mm=STROKE_MM,
        driven_y_frac=DRIVEN_Y_FRAC,load_fracs=LOAD_FRACS,n_sub=N_SUB,
        max_newton=MAX_NEWTON,tol=NEWTON_TOL,verbose=False,node_override=nodes_opt,
        k_drive=1e4,eccentricity=wall_eccentricity(m_enc,thick_opt),
        **_bc_kwargs())
    r_opt=best['res']
    print(f"\n      DONE in {dt:.1f}s")
    print(f"      baseline residual : {r0*100:6.2f}%")
    print(f"      optimised residual: {r_opt*100:6.2f}%")
    if r0>0: print(f"      improvement       : {(r0-r_opt)/r0*100:6.1f}% relative")
    peak_membrane_stress_check(m_enc, nodes_opt, thick_opt, res_opt)

    m_opt=build_finger(P,enclosed=True); m_opt.nodes=nodes_opt

    # Save the raw (expensive) result BEFORE reporting/export, so a plotting
    # bug or a locked output file can never cost the optimisation itself --
    # see report_from_checkpoint() to redo [5/6]+[6/6] from this alone.
    _save_checkpoint(x_opt, res_open, res_opt, history, r0, r_opt)

    print("\n[5/6] Rendering results...")
    try:
        _report(m_open,m_opt,design,thick_opt,res_open,res_opt,targets,
                match_open,match_enc,history,r0,r_opt)
    except Exception as e:
        print(f"      WARNING: reporting failed ({e}); raw result is still safe "
              f"in checkpoint.pkl -- fix and call report_from_checkpoint()")

    print("\n[6/6] Exporting STL + CSV (+ C_reduced for documentation)...")
    _export(m_opt,design,thick_opt,x_opt,nodes_opt)

    print("\n"+"="*76); print(" SUMMARY"); print("="*76)
    print(f"   matched nodes         : {len(match_open)}")
    print(f"   baseline residual     : {r0*100:.2f}%")
    print(f"   optimised residual    : {r_opt*100:.2f}%")
    ts=thick_opt[design.side_tris]
    print(f"   thickness range (mm)  : {ts.min():.2f} .. {ts.max():.2f}")
    zoff=nodes_opt[design.side_nodes,2]-design.base_z[design.side_nodes]
    print(f"   z-offset range (mm)   : {zoff.min():.2f} .. {zoff.max():.2f}")
    print(f"   outputs in            : {SAVE_DIR}")
    print("="*76)


# ==============================================================================
# REPORTING
# ==============================================================================
def _report(m_open,m_opt,design,thick_opt,res_open,res_opt,targets,
            match_open,match_enc,history,r0,r_opt):
    cr_o=m_open.node_tags['contact_reduced']; cr_e=m_opt.node_tags['contact_reduced']

    # Fig 2: MONEY FIGURE — deformed contact-line overlays per fraction
    fig,axes=plt.subplots(1,len(LOAD_FRACS),figsize=(6*len(LOAD_FRACS),8),sharey=True)
    if len(LOAD_FRACS)==1: axes=[axes]
    for ax,f in zip(axes,LOAD_FRACS):
        Uo=res_open[f].reshape(m_open.n_nodes,6); do=m_open.nodes+Uo[:,:3]
        Ue=res_opt[f].reshape(m_opt.n_nodes,6); de=m_opt.nodes+Ue[:,:3]
        ax.plot(m_open.nodes[cr_o,0],m_open.nodes[cr_o,1],'k:',lw=1,label='neutral')
        ax.plot(do[cr_o,0],do[cr_o,1],'b-o',ms=3,lw=2,label='OPEN target')
        ax.plot(de[cr_e,0],de[cr_e,1],'r--s',ms=3,lw=1.6,label='ENCLOSED opt')
        ax.set_title(f'{int(f*100)}% stroke');ax.set_xlabel('x (mm)')
        ax.set_aspect('equal');ax.grid(alpha=0.3)
        if f==LOAD_FRACS[0]: ax.set_ylabel('y (mm)');ax.legend(fontsize=8)
    fig.suptitle(f'Contact-line curl match  (residual {r_opt*100:.2f}%)',fontsize=12)
    plt.tight_layout();fig.savefig(os.path.join(SAVE_DIR,"fig2_curl_match.png"),
        dpi=130,bbox_inches='tight');plt.close(fig)

    # Fig 3: optimised surface coloured by z-offset
    fig=plt.figure(figsize=(9,7));ax=fig.add_subplot(111,projection='3d')
    zoff=m_opt.nodes[:,2]-design.base_z; ze=zoff[m_opt.tris].mean(axis=1)
    norm=plt.Normalize(-Z_OFFSET_MAX,Z_OFFSET_MAX)
    ax.add_collection3d(Poly3DCollection(m_opt.nodes[m_opt.tris],
        facecolors=plt.cm.RdYlBu(norm(ze)),edgecolors='k',linewidths=0.15,alpha=0.9))
    xr,yr,zr=_extent(m_opt,pad=Z_OFFSET_MAX)
    ax.set_xlim(*xr);ax.set_ylim(*yr);ax.set_zlim(*zr)
    ax.set_box_aspect((xr[1]-xr[0],yr[1]-yr[0],zr[1]-zr[0]))
    ax.set_xlabel('x');ax.set_ylabel('y');ax.set_zlabel('z')
    ax.set_title(f'Optimised enclosed side sheets (residual {r_opt*100:.2f}%)')
    sm=plt.cm.ScalarMappable(cmap=plt.cm.RdYlBu,norm=norm);sm.set_array([])
    fig.colorbar(sm,ax=ax,label='z-offset (mm)',shrink=0.6)
    fig.savefig(os.path.join(SAVE_DIR,"fig3_optimised_surface.png"),
        dpi=130,bbox_inches='tight');plt.close(fig)

    # Fig 4: convergence + reduced compliance (documentation)
    t_open_doc,_=build_wall_thickness(m_open,P,T_CONTACT_THICK,T_BOTTOM_THICK,T_RIB_THICK)
    C_open=reduced_compliance(m_open.nodes,m_open,t_open_doc)
    C_opt=reduced_compliance(m_opt.nodes,m_opt,thick_opt)
    fig,axes=plt.subplots(1,3,figsize=(15,4.3))
    if history['it']:
        axes[0].plot(history['it'],np.array(history['res'])*100,'o-')
    axes[0].axhline(r0*100,ls='--',color='gray',label=f'baseline {r0*100:.1f}%')
    axes[0].set_xlabel('iteration');axes[0].set_ylabel('shape residual (%)')
    axes[0].set_title('Convergence');axes[0].legend();axes[0].grid(alpha=0.3)
    vmax=max(np.abs(C_open).max(),np.abs(C_opt).max())
    im1=axes[1].imshow(C_open,cmap='viridis',vmin=0,vmax=vmax)
    axes[1].set_title('C_open (neutral, doc only)');plt.colorbar(im1,ax=axes[1],shrink=0.8)
    im2=axes[2].imshow(C_opt,cmap='viridis',vmin=0,vmax=vmax)
    axes[2].set_title('C_enclosed (neutral, doc only)');plt.colorbar(im2,ax=axes[2],shrink=0.8)
    plt.tight_layout();fig.savefig(os.path.join(SAVE_DIR,"fig4_convergence_compliance.png"),
        dpi=130,bbox_inches='tight');plt.close(fig)

    # Fig 5: per-element side-wall thickness, GRADUAL colour (continuous
    # colormap), not discrete bins -- a small change in thickness should read
    # as a small shift in colour, unlike a categorical/discrete map.
    _thickness_map_figure(m_opt,design,thick_opt)
    print("      saved fig2 (curl match), fig3 (surface), fig4 (convergence+C), fig5 (thickness)")


THICKNESS_FROZEN_COLOR = '#d8d7d0'   # non-side elements (fixed t_shell)

def _thickness_map_figure(m_opt,design,thick_opt):
    vals=thick_opt[design.side_tris]
    lo,hi=float(vals.min()),float(vals.max())
    if hi-lo<1e-9: hi=lo+1e-6   # avoid a degenerate Normalize range
    norm=plt.Normalize(lo,hi)
    cmap=plt.cm.YlOrRd                      # pale yellow -> gold -> orange -> red

    fc=np.full(m_opt.n_tris,THICKNESS_FROZEN_COLOR,dtype=object)
    tri_colors=cmap(norm(vals))
    fc=fc.tolist()
    for idx,t in enumerate(design.side_tris):
        fc[t]=tri_colors[idx]

    fig=plt.figure(figsize=(10,7));ax=fig.add_subplot(111,projection='3d')
    ax.add_collection3d(Poly3DCollection(m_opt.nodes[m_opt.tris],facecolors=fc,
        edgecolors='k',linewidths=0.15,alpha=0.95))
    xr,yr,zr=_extent(m_opt,pad=Z_OFFSET_MAX)
    ax.set_xlim(*xr);ax.set_ylim(*yr);ax.set_zlim(*zr)
    ax.set_box_aspect((xr[1]-xr[0],yr[1]-yr[0],zr[1]-zr[0]))
    ax.set_xlabel('x (mm)');ax.set_ylabel('y (mm)');ax.set_zlabel('z (mm)')
    ax.set_title('Optimised side-wall element thickness (gradual colour)')
    sm=plt.cm.ScalarMappable(cmap=cmap,norm=norm);sm.set_array([])
    cb=fig.colorbar(sm,ax=ax,label='thickness (mm)',shrink=0.6)
    cb.ax.axhline(P.t_shell,color='k',lw=1)   # mark the nominal/frozen thickness
    fig.savefig(os.path.join(SAVE_DIR,"fig5_thickness_map.png"),
        dpi=130,bbox_inches='tight');plt.close(fig)


# ==============================================================================
# EXPORT
# ==============================================================================
def _write_step(label, fn):
    """Run one export step in isolation: a locked/permission-denied file (e.g.
    still open in Excel from a previous run) prints a warning and is skipped,
    instead of crashing the whole export and losing every file after it."""
    try:
        fn()
        print(f"      saved {label}")
    except OSError as e:
        print(f"      SKIPPED {label}: {e.__class__.__name__}: {e}")
        print(f"        (likely open in another program -- close it and re-run "
              f"report_from_checkpoint() to regenerate just this file)")


def _export(m_opt,design,thick_opt,x_opt,nodes_opt):
    def _stl():
        data=np.zeros(m_opt.n_tris,dtype=stlmesh.Mesh.dtype)
        for i,tri in enumerate(m_opt.tris):
            for j in range(3): data['vectors'][i][j]=m_opt.nodes[tri[j]]
        stlmesh.Mesh(data).save(os.path.join(SAVE_DIR,"optimised_finger.stl"))
    _write_step("optimised_finger.stl (INNER surface -- material extends "
                "OUTWARD by each wall's own thickness; see fre_mesh.py's "
                "WALL_OUTWARD_SIGN/wall_eccentricity for that convention)",
                _stl)

    def _nodes_csv():
        zoff=m_opt.nodes[:,2]-design.base_z
        on_side=np.zeros(m_opt.n_nodes,dtype=int); on_side[design.side_nodes]=1
        with open(os.path.join(SAVE_DIR,"optimised_nodes.csv"),'w') as fh:
            fh.write("node_id,x_mm,y_mm,z_mm,z_offset_mm,on_side_sheet\n")
            for n in range(m_opt.n_nodes):
                x,y,z=m_opt.nodes[n]
                fh.write(f"{n},{x:.6f},{y:.6f},{z:.6f},{zoff[n]:.6f},{on_side[n]}\n")
    _write_step("optimised_nodes.csv", _nodes_csv)

    def _thick_csv():
        with open(os.path.join(SAVE_DIR,"optimised_side_thickness.csv"),'w') as fh:
            fh.write("tri_id,n0,n1,n2,cx_mm,cy_mm,cz_mm,thickness_mm\n")
            for t in design.side_tris:
                tri=m_opt.tris[t]; c=m_opt.nodes[tri].mean(axis=0)
                fh.write(f"{t},{tri[0]},{tri[1]},{tri[2]},{c[0]:.4f},{c[1]:.4f},{c[2]:.4f},{thick_opt[t]:.6f}\n")
    _write_step("optimised_side_thickness.csv", _thick_csv)

    def _dv_csv():
        np.savetxt(os.path.join(SAVE_DIR,"design_vector.csv"),
                   x_opt.reshape(-1,1),delimiter=",",header="design_var",comments="")
    _write_step("design_vector.csv", _dv_csv)


if __name__=="__main__":
    run()
