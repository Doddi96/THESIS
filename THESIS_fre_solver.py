r"""
================================================================================
FRE FINGER — COROTATIONAL NONLINEAR SHELL SOLVER
================================================================================
Large-ROTATION, small-STRAIN forward solver for the finger under an
advancing rigid contact surface. This is the piece that lets us watch the
finger actually CURL, so we can match the deformed shape (not the zero-load
stiffness) in the optimisation later.

METHOD — element-independent corotational (CR) formulation:
  Each triangle keeps the SAME linear local shell stiffness Kl (membrane + DKT
  bending + drilling). What changes each iteration:
    1. From the element's CURRENT node positions, build a fresh local frame R
       (the element's rigid-body rotation).
    2. Deformational displacement = current local node coords - original local
       node coords, plus the rotational DOFs measured relative to R.
    3. Local internal force  f_local = Kl @ u_deform.
    4. Rotate f_local back to global and scatter -> global internal force g(u).
  Tangent stiffness: Kt_elem = Tref^T Kl Tref, with Tref built from the
  REFERENCE frame R0 and cached ONCE per element at construction
  (CRElement.Kt_const) -- i.e. the tangent used for the WHOLE solve is the
  fixed reference-configuration linear stiffness, not re-rotated with the
  current frame, and has no geometric-stiffness term. Only the internal force
  g(u) needs to be physically correct at each configuration for Newton to
  converge to the right equilibrium, not the tangent itself (a modified-
  Newton search direction).

  Global Newton-Raphson per load step:
       solve  Kt · du = -residual ,  update, repeat until force balance.

  Loading: a rigid contact surface (cylinder) advances along the contact
  face's inward normal, in unilateral penalty contact with a band of
  contact-face nodes (see solve_nonlinear's load description below).

Rotational DOFs are handled in the small-rotation-relative-to-frame sense,
which is standard and accurate for the small local strains here.

The rigid-body rotation Rr = R_cur^T @ R_ref is the physical rotation the
element underwent since the reference configuration; the deformational
displacement of each node, expressed in the REFERENCE local frame, is
    u_def_trans = R_ref @ (x_cur - x0_cur) - (X_ref - X0_ref)_local
i.e. bring the current position back through the rigid rotation, then
subtract the reference position, all in reference-local coords. Rotational
deformational DOFs are the nodal rotations minus the rigid rotation,
expressed in reference-local coords. Internal force is mapped back to global
via the FROZEN reference frame (consistent with the frozen tangent above).
================================================================================
"""

import time
import numpy as np
from scipy.sparse.linalg import splu

from THESIS_fre_fea import DOF_PER_NODE, local_frame, local_shell_K, cst_BDA


class SolverDivergence(RuntimeError):
    """Raised when Newton fails to converge (runaway/non-finite displacement).
    The optimiser catches this and penalises the offending design."""
    pass


class SolverTimeout(RuntimeError):
    """solve_nonlinear(max_wall_s=...) exceeded its wall-time cap.
    Deliberately NOT a SolverDivergence, so the rigid-surface cut-back loop
    does not catch and retry it -- the solve is abandoned."""
    pass


# ==============================================================================
# ELEMENT PRECOMPUTE  (reference geometry that never changes)
# ==============================================================================
class CRElement:
    """Per-element reference data + cached local stiffness and constant
    reference-frame transform / tangent (both invariant during the solve)."""
    __slots__ = ('n', 'R0', 'xy0', 'Kl', 't', 'Tref', 'Kt_const', '_Kt_zero',
                 '_Rc_buf', '_u_buf', '_f_zero', 'B_m', 'D_m')

    def __init__(self, ref_nodes, tri, E, nu, t, ecc=0.0):
        self.n = tri
        P = ref_nodes[tri]
        R0, xy0 = local_frame(P[0], P[1], P[2])
        self.R0 = R0
        self.xy0 = xy0                      # (3,2) reference local coords
        self.t = t
        self._Kt_zero = np.zeros((18, 18))
        # scratch buffers reused every force evaluation (avoid re-allocation in
        # the inner loop, which runs ~tens of thousands of times per solve)
        self._Rc_buf = np.zeros((3, 3))
        self._u_buf = np.zeros(18)
        self._f_zero = np.zeros(18)
        if R0 is None:
            self.Kl = None
            self.Tref = None
            self.Kt_const = self._Kt_zero
            self.B_m = None; self.D_m = None
            return
        # reference-configuration CST membrane B/D, cached for the membrane-
        # stress check (_batched_membrane_stress) without recomputing it.
        self.B_m, self.D_m, _, _, _ = cst_BDA(xy0, E, nu)
        self.Kl = local_shell_K(xy0, E, nu, t, ecc)
        # constant block-diagonal reference-frame transform (6 blocks of R0)
        Tref = np.zeros((18, 18))
        for blk in range(6):
            Tref[3*blk:3*blk+3, 3*blk:3*blk+3] = R0
        self.Tref = Tref
        # tangent is Tref^T Kl Tref, invariant during the solve -> cache once
        self.Kt_const = Tref.T @ self.Kl @ Tref


def build_cr_elements(ref_nodes, tris, E, nu, thickness, eccentricity=0.0):
    if np.isscalar(thickness):
        thickness = np.full(len(tris), float(thickness))
    if np.isscalar(eccentricity):
        eccentricity = np.full(len(tris), float(eccentricity))
    els = []
    for e, tri in enumerate(tris):
        els.append(CRElement(ref_nodes, tri, E, nu, thickness[e], eccentricity[e]))
    return els


# ==============================================================================
# VECTORIZED (BATCHED) ASSEMBLY
# ==============================================================================
# Computes internal force (and, once per solve, the frozen tangent) for ALL
# elements at once via batched numpy ops (einsum/matmul) instead of a Python
# for-loop over individual elements.
def build_element_batch(els):
    """
    Stack per-element reference data (node triple, R0, xy0, Kl, the
    already-cached-per-element Kt_const, and the CST membrane B/D needed by
    the membrane-stress check) into batched numpy arrays, once per solve
    (elements/geometry are invariant during a solve). Pass the result back in
    via assemble_force/assemble_internal's `batch` kwarg to reuse it across
    every Newton iteration instead of re-stacking on every call.
    """
    ne = len(els)
    tri = np.empty((ne, 3), dtype=np.int64)
    R0 = np.empty((ne, 3, 3))
    xy0 = np.empty((ne, 3, 2))
    Kl = np.zeros((ne, 18, 18))
    Kt_const = np.zeros((ne, 18, 18))
    B_m = np.zeros((ne, 3, 6))
    D_m = np.zeros((ne, 3, 3))
    t_arr = np.zeros(ne)
    degenerate = np.zeros(ne, dtype=bool)
    for e, el in enumerate(els):
        tri[e] = el.n
        t_arr[e] = el.t
        if el.Kl is None:
            degenerate[e] = True
            R0[e] = np.eye(3)
            xy0[e] = 0.0
        else:
            R0[e] = el.R0
            xy0[e] = el.xy0
            Kl[e] = el.Kl
            Kt_const[e] = el.Kt_const
            B_m[e] = el.B_m
            D_m[e] = el.D_m
    return dict(tri=tri, R0=R0, xy0=xy0, Kl=Kl, Kt_const=Kt_const,
                B_m=B_m, D_m=D_m, t=t_arr, degenerate=degenerate)


def _batched_element_force(batch, cur_all, rot_all):
    """
    Vectorized internal force for every element in `batch` at once. Returns
    (g, Rc):
      g  : (ne, 18) GLOBAL force vector per element, not yet scattered into
           the global assembly (see assemble_force/assemble_internal).
      Rc : (ne, 3, 3) each element's CURRENT local frame (rows e1,e2,e3).
    """
    tri = batch['tri']
    R0 = batch['R0']
    xy0 = batch['xy0']
    ne = tri.shape[0]

    cur_pos = cur_all[tri]                        # (ne,3,3) node axis=1
    rot_pos = rot_all[tri]                         # (ne,3,3)

    p0 = cur_pos[:, 0, :]
    a = cur_pos[:, 1, :] - p0
    b = cur_pos[:, 2, :] - p0
    nvec = np.cross(a, b)
    Ln = np.linalg.norm(nvec, axis=1)
    cur_degenerate = Ln < 1e-14
    safe_Ln = np.where(cur_degenerate, 1.0, Ln)
    e3 = nvec / safe_Ln[:, None]
    La = np.linalg.norm(a, axis=1) + 1e-30
    e1 = a / La[:, None]
    e2 = np.cross(e3, e1)
    Rc = np.stack([e1, e2, e3], axis=1)            # (ne,3,3), rows e1,e2,e3
    RcT = np.transpose(Rc, (0, 2, 1))

    Rr = RcT @ R0                                  # batched (ne,3,3) matmul
    tr = Rr[:, 0, 0] + Rr[:, 1, 1] + Rr[:, 2, 2]
    cos_th = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(cos_th)
    small = th < 1e-12
    sin_safe = np.where(small, 1.0, np.sin(np.where(small, 1.0, th)))
    s = np.where(small, 0.0, th / (2.0 * sin_safe))
    th_rigid = np.stack([(Rr[:, 2, 1] - Rr[:, 1, 2]) * s,
                          (Rr[:, 0, 2] - Rr[:, 2, 0]) * s,
                          (Rr[:, 1, 0] - Rr[:, 0, 1]) * s], axis=1)   # (ne,3)

    RrT = np.transpose(Rr, (0, 2, 1))
    d_all = cur_pos - p0[:, None, :]
    q_all = np.einsum('eij,enj->eni', RrT, d_all)
    dl_all = np.einsum('eij,enj->eni', R0, q_all)

    trans_all = np.empty_like(dl_all)
    trans_all[..., 0] = dl_all[..., 0] - xy0[..., 0]
    trans_all[..., 1] = dl_all[..., 1] - xy0[..., 1]
    trans_all[..., 2] = dl_all[..., 2]

    cr_all = rot_pos - th_rigid[:, None, :]
    thl_all = np.einsum('eij,enj->eni', R0, cr_all)

    u_def = np.concatenate([trans_all, thl_all], axis=-1).reshape(ne, 18)
    f_local = np.einsum('eij,ej->ei', batch['Kl'], u_def)

    f_blocks = f_local.reshape(ne, 6, 3)
    map_T = np.transpose(R0, (0, 2, 1))
    g_blocks = np.einsum('eij,enj->eni', map_T, f_blocks)
    g = g_blocks.reshape(ne, 18)

    zero_mask = batch['degenerate'] | cur_degenerate
    if np.any(zero_mask):
        g[zero_mask] = 0.0
    return g, Rc


def _batched_membrane_stress(batch, cur_all, rot_all):
    """
    Reference-frame membrane stress resultants N=(Nx,Ny,Nxy) per element,
    from the CST membrane strain of the current deformational in-plane
    displacement (small-strain, consistent with the rest of this linear-
    elastic-material solver). Used by the post-run peak-stress check.

    Recomputes the current-frame/Rr/deformational-displacement machinery
    independently of _batched_element_force (some duplicated work) so this
    can be evaluated on its own after the solve.
    """
    tri = batch['tri']
    R0 = batch['R0']
    xy0 = batch['xy0']
    ne = tri.shape[0]

    cur_pos = cur_all[tri]
    p0 = cur_pos[:, 0, :]
    a = cur_pos[:, 1, :] - p0
    b = cur_pos[:, 2, :] - p0
    nvec = np.cross(a, b)
    Ln = np.linalg.norm(nvec, axis=1)
    safe_Ln = np.where(Ln < 1e-14, 1.0, Ln)
    e3 = nvec / safe_Ln[:, None]
    La = np.linalg.norm(a, axis=1) + 1e-30
    e1 = a / La[:, None]
    e2 = np.cross(e3, e1)
    Rc = np.stack([e1, e2, e3], axis=1)
    RcT = np.transpose(Rc, (0, 2, 1))

    Rr = RcT @ R0
    tr = Rr[:, 0, 0] + Rr[:, 1, 1] + Rr[:, 2, 2]
    cos_th = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(cos_th)
    small = th < 1e-12
    sin_safe = np.where(small, 1.0, np.sin(np.where(small, 1.0, th)))
    s = np.where(small, 0.0, th / (2.0 * sin_safe))
    # th_rigid not needed for membrane translational strain (only affects the
    # rotational DOFs, which the membrane B_m never reads)

    RrT = np.transpose(Rr, (0, 2, 1))
    d_all = cur_pos - p0[:, None, :]
    q_all = np.einsum('eij,enj->eni', RrT, d_all)
    dl_all = np.einsum('eij,enj->eni', R0, q_all)

    u_m = np.empty((ne, 3, 2))
    u_m[..., 0] = dl_all[..., 0] - xy0[..., 0]
    u_m[..., 1] = dl_all[..., 1] - xy0[..., 1]
    u_m_flat = u_m.reshape(ne, 6)

    eps = np.einsum('eij,ej->ei', batch['B_m'], u_m_flat)   # (ne,3): exx,eyy,gxy
    sigma = np.einsum('eij,ej->ei', batch['D_m'], eps)      # (ne,3): sxx,syy,txy
    N = sigma * batch['t'][:, None]                         # stress RESULTANTS
    return N


def assemble_force(els, ref_nodes, U, dof_map, batch=None):
    """Internal force vector ONLY (no tangent). Vectorized inner-loop assembly.
    `batch`: optional, from build_element_batch(els) -- pass it in (built
    ONCE per solve) to skip re-stacking element data on every call."""
    N = len(ref_nodes)
    ndof = DOF_PER_NODE * N
    Un = U.reshape(N, 6)
    cur_all = ref_nodes + Un[:, :3]
    rot_all = Un[:, 3:]
    if batch is None:
        batch = build_element_batch(els)
    ge_all, _Rc = _batched_element_force(batch, cur_all, rot_all)
    # bincount (not fancy-index +=) so DOFs shared by multiple elements (every
    # interior node) correctly accumulate every element's contribution.
    g = np.bincount(dof_map.ravel(), weights=ge_all.ravel(), minlength=ndof)
    return g


# ==============================================================================
# GLOBAL ASSEMBLY OF INTERNAL FORCE + TANGENT
# ==============================================================================
def assemble_internal(els, tris, ref_nodes, U, dof_map=None, batch=None):
    """
    U : (ndof,) current displacement vector (6 per node).
    batch : optional, from build_element_batch(els) -- see assemble_force.
    Returns g (ndof,) internal force, Kt (sparse CSR) tangent, dof_map.

    The tangent Kt is `batch['Kt_const']`, copied verbatim from el.Kt_const
    (computed once in CRElement.__init__) -- the FROZEN reference-
    configuration tangent used for the whole solve (modified Newton).
    """
    N = len(ref_nodes)
    ndof = DOF_PER_NODE * N

    Un = U.reshape(N, 6)
    cur_all = ref_nodes + Un[:, :3]
    rot_all = Un[:, 3:]

    ne = len(els)
    # precompute the 18 global dof indices per element once (cached on solver)
    if dof_map is None:
        dof_map = np.empty((ne, 18), dtype=np.int64)
        for e, el in enumerate(els):
            tri = el.n
            for a in range(3):
                dof_map[e, 6*a:6*a+6] = np.arange(DOF_PER_NODE*tri[a],
                                                  DOF_PER_NODE*tri[a]+6)

    if batch is None:
        batch = build_element_batch(els)

    ge_all, _Rc = _batched_element_force(batch, cur_all, rot_all)
    g = np.bincount(dof_map.ravel(), weights=ge_all.ravel(), minlength=ndof)

    # vectorized COO triplet construction: for element e with 18 global dofs
    # `d`, the per-element pattern is row=repeat(d,18), col=tile(d,18),
    # val=Kte.ravel() (row-major) -- batched across all elements at once.
    rows = np.repeat(dof_map, 18, axis=1).reshape(-1)
    cols = np.tile(dof_map, (1, 18)).reshape(-1)
    vals = batch['Kt_const'].reshape(-1)

    from scipy.sparse import csr_matrix
    Kt = csr_matrix((vals, (rows, cols)), shape=(ndof, ndof))
    return g, Kt, dof_map


# ==============================================================================
# DRIVEN LINE + BOUNDARY CONDITIONS
# ==============================================================================
def inward_normal_of_front(p):
    """
    2D inward normal (nx, ny, 0) of the front flank, from the taper geometry.
    Front flank (one side) runs from half-width base_width/2 at y=0 to
    tip_width/2 at y=length.  Its inward normal points toward the centerline
    (−x) and slightly toward the base (−y).
    """
    dhw = (p.base_width - p.tip_width) / 2.0   # inward x over the span (positive)
    dy = p.length
    # edge direction along the face ~ (−dhw, +dy); inward normal rotates it −90°
    tangent = np.array([-dhw, dy, 0.0])
    tangent /= np.linalg.norm(tangent)
    # inward normal: points toward centerline (−x). Rotate tangent by −90° in xy
    n = np.array([-tangent[1], tangent[0], 0.0])
    # ensure it points in −x (into the finger from the front face)
    if n[0] > 0:
        n = -n
    return n


def driven_line_nodes(mesh, p, y_frac):
    """
    Pick the front-face z-column nearest to y_frac of the base->7th-rib span.
    Returns list of node ids (one per depth station k).
    """
    lat = mesh.lattice
    ny_body = lat['ny_body']; nz = lat['nz']; nx = lat['nx']
    node_id = lat['node_id']
    j_target = int(round(y_frac * (ny_body - 1)))
    j_target = max(1, min(ny_body - 2, j_target))   # keep off base and bulkhead
    col = []
    for k in range(nz):
        col.append(node_id[(j_target, nx - 1, k)])
    return sorted(set(col)), j_target


def force_patch_nodes(mesh, p, y_center, y_span):
    """
    All contact-face (i=nx-1) node rows whose y falls within
    [y_center - y_span/2, y_center + y_span/2], across the full depth.
    Selects a Y-RANGE of existing rows rather than snapping to one lattice
    row via a fraction -- no rounding/clamping needed.

    Returns sorted list of node ids (may span multiple depth stations k per
    row, for every row whose y falls in range).
    """
    lat = mesh.lattice
    ny_body = lat['ny_body']; nz = lat['nz']; nx = lat['nx']
    node_id = lat['node_id']
    y_of_row = lat['y_of_row']
    y_lo, y_hi = y_center - y_span / 2.0, y_center + y_span / 2.0
    nodes = set()
    for j in range(ny_body):
        if y_lo <= y_of_row(j) <= y_hi:
            for k in range(nz):
                nodes.add(node_id[(j, nx - 1, k)])
    return sorted(nodes)


# load_mode='rigid_surface' active-set strategy: max number of engaged-set
# updates per load step. Each update re-runs Newton (up to max_newton its)
# with the engaged set FROZEN, which makes the inner problem as smooth as a
# fixed-target spring; letting the set change every Newton iteration instead
# chatters and diverges on the first try.
_RS_MAX_OUTER = 15
# ...and max presser advance (mm) per load increment in that mode. Increments
# are subdivided automatically so no single one advances the presser more
# than this (cut-back halves a failing step).
_RS_MAX_STEP_MM = 3.0
# ...and the restoring-direction change (unit-vector components) below which
# a cylinder's frozen tangent planes count as converged.
_RS_DIR_TOL = 1e-4
# ...and how many times per solve a failed increment may be halved and
# retried from the last converged state before the SolverDivergence is
# allowed to propagate (-> objective() returns its penalty).
_RS_MAX_CUTBACKS = 12


class _LowRankContactSolve:
    """Solves (K + E_S M E_S^T) x = r with K's sparse LU factorised once.

    S = free-DOF indices carrying the contact block M (small, dense, may be
    singular). With y = K^-1 r, Z = K^-1 E_S, Zs = E_S^T Z:
        x_S = (I + Zs M)^-1 y_S,    x = y - Z M x_S
    K^-1 e_i columns are cached for the whole solve (one back-solve per
    newly glued DOF). Avoids re-factorising Kff+block every time the engaged
    contact set changes (an exact low-rank correction instead)."""

    def __init__(self, lu):
        self.lu = lu
        self._col = {}
        self.S = None

    def set_block(self, S, M):
        if S is None or len(S) == 0:
            self.S = None
            return self
        S = np.asarray(S, dtype=int)
        new = [i for i in S if i not in self._col]
        if new:
            E = np.zeros((self.lu.shape[0], len(new)))
            E[new, np.arange(len(new))] = 1.0
            Zn = self.lu.solve(E)
            for k, i in enumerate(new):
                self._col[i] = Zn[:, k]
        self.S = S
        self.Z = np.column_stack([self._col[i] for i in S])
        self.M = M
        self.A = np.eye(len(S)) + self.Z[S, :] @ M
        return self

    def solve(self, r):
        y = self.lu.solve(r)
        if self.S is None:
            return y
        xs = np.linalg.solve(self.A, y[self.S])
        return y - self.Z @ (self.M @ xs)


def driven_band_nodes(mesh, j_center, half_width_mm):
    """
    All contact-face nodes (full depth) in rows within +/-half_width_mm of
    row j_center -- the candidate contact band for the advancing rigid
    surface. Centred on the driven row's own y so half_width_mm=0 collapses
    exactly to driven_line_nodes' single row.
    """
    y_c = mesh.lattice['y_of_row'](j_center)
    return force_patch_nodes(mesh, None, y_c, 2.0 * half_width_mm)


# ==============================================================================
# NONLINEAR SOLVE (rigid cylindrical contact surface, Newton-Raphson per load step)
# ==============================================================================
def solve_nonlinear(mesh, p, thickness, stroke_mm, driven_y_frac=0.65,
                    load_fracs=(0.3, 0.7, 1.0), n_sub=4, max_newton=40,
                    tol=1e-6, verbose=True, node_override=None, U0=None,
                    return_full=False, k_drive=1e4, du_max=1e4,
                    eccentricity=0.0, surface_radius=15.0,
                    driven_band_frac=0.25, max_wall_s=None):
    """
    Deform the finger by advancing a rigid cylindrical presser (axis || global
    z, uniform over depth, radius `surface_radius`) along the contact face's
    inward normal by `stroke_mm` (total), captured at each fraction in
    `load_fracs`.

    The presser is in UNILATERAL (one-sided) penalty contact with a BAND of
    contact-face nodes (rows within +/-driven_band_frac*p.length of the
    driven row, full depth -- see driven_band_nodes). A band node feels NO
    force until the surface reaches it (gap>=0 -> free); once penetrated
    (gap<0) it is BONDED (x and y DOFs) to the point where it touched, which
    then moves with the presser (sticking friction, no sliding), released
    only if the bond turns tensile. The contact patch therefore GROWS from
    the first touching point as the presser advances, instead of the whole
    band being glued to one target from the first instant.

    Because the ENGAGED set is configuration-dependent, Kff = P Kt P^T + the
    engaged nodes' penalty block is solved via an exact low-rank correction
    on top of ONE fixed factorisation of the (contact-free) material tangent
    (_LowRankContactSolve) rather than refactorising on every active-set
    change. The engaged-node count per step is recorded in
    results['_meta']['engaged'] for diagnostics.

    max_wall_s : optional wall-time cap (s); exceeded -> raises
        SolverTimeout (not retried by the cut-back loop). None = no cap.

    eccentricity : scalar or (n_tris,), passed through to
        build_cr_elements/local_shell_K (see fre_mesh.wall_eccentricity).

    k_drive : penalty-spring/contact stiffness. Swept 1e2-1e5 against
        checkpointed baseline/optimised designs -- converges cleanly
        everywhere in that range with a comfortable Newton iteration budget.

    du_max : divergence guard threshold on ||du||.

    node_override : (N,3) or None. If given, use THESE node positions as the
        undeformed reference geometry instead of mesh.nodes — this is how the
        optimiser deforms an enclosed finger whose side-sheet z-coordinates
        have been changed by the design (the mesh topology/tags are
        unchanged; only the reference coordinates differ).

    Returns dict: frac -> U (ndof,) displacement vector, plus '_meta' and
    (if return_full) '_Ufull' for warm-starting a neighbouring solve.

    Uses n_sub incremental sub-steps up to each requested fraction for
    Newton robustness (more are added automatically under contact, see
    _RS_MAX_STEP_MM).

    The driven band's x,y DOFs stay in the FREE system (a soft penalty
    contact, not a hard Dirichlet condition) -- only the base clamp is
    hard-eliminated; this avoids concentrating large rotation into a hard-
    prescribed line's very short adjacent edges.
    """
    ref = (mesh.nodes if node_override is None else node_override).copy()
    N = len(ref)
    ndof = DOF_PER_NODE * N
    els = build_cr_elements(ref, mesh.tris, p.E, p.nu, thickness, eccentricity)
    # built ONCE per solve (element geometry/material is invariant across the
    # whole solve) and reused by every assemble_force/assemble_internal call
    # below -- see build_element_batch's docstring.
    batch = build_element_batch(els)

    # --- fixed BCs (base clamp) ---
    fixed_dofs = set()
    for nname, ndofs in (('fixed_full', 6), ('fixed_trans', 3)):
        for nd in mesh.node_tags[nname]:
            for d in range(ndofs):
                fixed_dofs.add(DOF_PER_NODE*nd + d)

    n_in = inward_normal_of_front(p)
    _, j_driven = driven_line_nodes(mesh, p, driven_y_frac)
    driven = driven_band_nodes(mesh, j_driven, driven_band_frac * p.length)
    lat = mesh.lattice
    kmid = (lat['nz'] - 1) // 2
    contact_P0 = ref[lat['node_id'][(j_driven, lat['nx'] - 1, kmid)], :2].copy()

    # driven x,y DOFs stay in the FREE system (soft penalty contact BC, see
    # docstring above) -- only the base clamp is hard-eliminated.
    constrained = set(fixed_dofs)
    free = np.array([d for d in range(ndof) if d not in constrained], dtype=int)

    # selection matrix for fast, repeated Kff = P Kt P^T on the free DOFs
    # (much cheaper than Kt[np.ix_(free,free)] inside every Newton iteration)
    from scipy.sparse import csr_matrix as _csr
    Psel = _csr((np.ones(len(free)), (np.arange(len(free)), free)),
                shape=(len(free), ndof))

    U = np.zeros(ndof) if U0 is None else U0.copy()
    results = {}

    # The tangent is CONSTANT over the whole solve (modified Newton), so
    # assemble + factorise it ONCE, then every Newton iteration reuses the
    # factorisation with a cheap force-only assembly.
    _, Kt_const, dof_map = assemble_internal(els, mesh.tris, ref, U, batch=batch)

    cn = np.array(driven, dtype=int)
    cx_dofs = DOF_PER_NODE * cn
    cy_dofs = DOF_PER_NODE * cn + 1
    cx_idx = np.searchsorted(free, cx_dofs)
    cy_idx = np.searchsorted(free, cy_dofs)
    c_ref_xy = ref[cn, :2]
    n_xy = n_in[:2]

    def _contact_state(Uvec, level):
        """(gap, restoring dir d (n,2), engaged mask) for the band nodes."""
        x = c_ref_xy + np.column_stack([Uvec[cx_dofs], Uvec[cy_dofs]])
        shift = level * stroke_mm * n_xy
        c = contact_P0 - surface_radius * n_xy + shift
        v = x - c
        dist = np.linalg.norm(v, axis=1)
        gap = dist - surface_radius
        d = v / np.maximum(dist, 1e-12)[:, None]
        return gap, d, gap < 0.0

    # --- no_slip contact: a node that touches the presser is BONDED to the
    # point where it touched (projected onto the presser surface), which
    # then moves with the presser; bonded in x AND y (sticking friction, no
    # sliding) and released only if the presser would have to PULL it.
    # ns_stick/ns_arel persist across load steps (anchors stored relative to
    # the presser's moving reference point) and are snapshotted for cut-back.
    ns_stick = np.zeros(len(cn), dtype=bool)
    ns_arel = np.zeros((len(cn), 2))

    def _node_xy(Uvec):
        return c_ref_xy + np.column_stack([Uvec[cx_dofs], Uvec[cy_dofs]])

    def _ref_pt(level):
        """the cylinder centre at this level"""
        return contact_P0 - surface_radius * n_xy + level * stroke_mm * n_xy

    def _outward(x, level):
        """unit direction the presser pushes a node (away from the presser)"""
        v = x - _ref_pt(level)
        return v / np.maximum(np.linalg.norm(v, axis=1), 1e-12)[:, None]

    def _project(x, level):
        """closest point on the presser surface"""
        return _ref_pt(level) + surface_radius * _outward(x, level)

    def _rs_resid_add(r_vec, Uvec, level):
        """contact contribution for the CURRENT frozen engaged set"""
        f = k_drive * (_ref_pt(level) + ns_arel - _node_xy(Uvec))
        f[~act_fixed] = 0.0
        r_vec[cx_idx] += f[:, 0]
        r_vec[cy_idx] += f[:, 1]

    def _rs_block_dense():
        """engaged-set penalty block as (free-DOF indices S, dense M) for
        _LowRankContactSolve"""
        ia = np.nonzero(act_fixed)[0]
        if ia.size == 0:
            return None, None
        S = np.column_stack([cx_idx[ia], cy_idx[ia]]).ravel()   # x0,y0,x1,y1..
        return S, k_drive * np.eye(S.size)

    def _augment_Kff(Kt_full):
        return (Psel @ Kt_full @ Psel.T).tocsc()

    Kff = _augment_Kff(Kt_const)
    # factorised lazily inside the Newton loop, per engaged set
    rs_key = None
    lr_solver = None   # Kff's factorisation + glued-DOF cache
    engaged_log = []
    ever_engaged = set()   # node ids that touched the presser at any level

    # build the incremental target list (sorted fractions, with sub-stepping)
    targets = sorted(set(load_fracs))
    all_steps = []
    prev = 0.0
    for frac in targets:
        ns = max(n_sub, int(np.ceil((frac - prev) * stroke_mm / _RS_MAX_STEP_MM)))
        for s in range(1, ns + 1):
            all_steps.append((frac, prev + (frac - prev) * s / ns))
        prev = frac

    # A failed increment (divergence OR not converged) is retried from the
    # last converged state at half the step (automatic cut-back, up to
    # _RS_MAX_CUTBACKS per solve).
    step_queue = list(all_steps)
    U_prev, prev_level, n_cutback = U.copy(), 0.0, 0
    rs_prev = (ns_stick.copy(), ns_arel.copy())   # no_slip bond snapshot
    t_wall0 = time.time()                             # for max_wall_s
    while step_queue:
        frac_tag, level = step_queue.pop(0)
        converged = False
        try:
            for dof in fixed_dofs:
                U[dof] = 0.0

            # Newton iterations on the free DOFs (force-only, reuse factorisation)
            du_norm0 = None
            # ACTIVE-SET STRATEGY (see _RS_MAX_OUTER)
            _, d0, a0 = _contact_state(U, level)
            # start from the nodes still bonded from the last step (newly
            # penetrated ones are bonded by the first active-set update below)
            act_fixed = ns_stick.copy()
            d_fixed = np.array(d0, copy=True)
            rs_dirty = True
            n_outer = 0
            seen_sets = {act_fixed.tobytes()}
            it_cap = max_newton * (1 + _RS_MAX_OUTER)
            for it in range(it_cap):
                if max_wall_s is not None and time.time() - t_wall0 > max_wall_s:
                    raise SolverTimeout(f"wall-time cap {max_wall_s}s exceeded at level {level:.3f}")
                g = assemble_force(els, ref, U, dof_map, batch=batch)
                # refactorise only when the ENGAGED SET changes (the material
                # tangent stays frozen; the small per-iteration change of the
                # cylinder's radial direction is tolerated by modified Newton)
                if rs_dirty:
                    if lr_solver is None:      # once per solve
                        lr_solver = _LowRankContactSolve(splu(Kff))
                    lu = lr_solver.set_block(*_rs_block_dense())
                    rs_dirty = False
                lu_it = lu
                r = -g[free]
                _rs_resid_add(r, U, level)
                du = lu_it.solve(r)
                if not np.all(np.isfinite(du)) or np.linalg.norm(du) > du_max:
                    raise SolverDivergence(
                        f"Newton diverged at level {level:.2f} (‖du‖ too large)")

                U[free] += du
                if not np.all(np.isfinite(U)):
                    raise SolverDivergence("non-finite displacement")
                du_norm = np.linalg.norm(du)
                if du_norm0 is None:
                    du_norm0 = du_norm + 1e-30
                # converged when the correction is tiny relative to the first one
                # of this load step (or tiny in absolute mm terms)
                if du_norm / du_norm0 < tol or du_norm < 1e-8:
                    # inner Newton converged for the FROZEN engaged set -- now
                    # update it: bond every newly penetrated node, release
                    # every bonded node whose spring force would PULL it onto
                    # the presser. Repeat until the set is stable (or the
                    # outer cap is hit); a set already tried this step = the
                    # engaged nodes have settled, accept the current state.
                    gap_ex, new_d, pen_ex = _contact_state(U, level)
                    xn = _node_xy(U)
                    fpush = np.einsum('ij,ij->i',
                                      _ref_pt(level) + ns_arel - xn,
                                      _outward(xn, level))
                    new_act = np.where(act_fixed, fpush > 0.0, pen_ex)
                    newly = new_act & ~act_fixed
                    if newly.any():
                        ns_arel[newly] = (_project(xn[newly], level)
                                          - _ref_pt(level))
                    new_d = d_fixed      # direction not used in no_slip
                    nk = new_act.tobytes()
                    both = new_act | act_fixed
                    d_move = (float(np.abs(new_d[both] - d_fixed[both]).max())
                              if both.any() else 0.0)
                    set_changed = nk not in seen_sets
                    if (set_changed or d_move > _RS_DIR_TOL) and n_outer < _RS_MAX_OUTER:
                        seen_sets.add(nk)
                        if set_changed:
                            act_fixed = new_act.copy()
                        d_fixed = np.array(new_d, copy=True)
                        rs_dirty = True
                        n_outer += 1
                        # du_norm0 deliberately NOT reset: convergence stays
                        # relative to this load step's first correction, so a
                        # pass needing only a tiny re-alignment isn't forced
                        # down to round-off
                        continue
                    converged = True
                    break
            if not converged:
                raise SolverDivergence(f"contact increment not converged at level {level:.3f}")
            ns_stick = act_fixed.copy()     # bonds persist to next step
            eng_mask = act_fixed
            n_eng = int(eng_mask.sum())
            ever_engaged.update(cn[eng_mask].tolist())
            engaged_log.append((level, n_eng, n_outer))
            if verbose and abs(level - frac_tag) < 1e-9:
                print(f"    level {level:.2f}: newton {it+1} its, "
                      f"du_ratio={du_norm/du_norm0:.1e}, "
                      f"engaged={engaged_log[-1][1]}/{len(driven)}, "
                      f"active-set updates={engaged_log[-1][2]}")

        except SolverDivergence:
            if n_cutback >= _RS_MAX_CUTBACKS:
                raise
            n_cutback += 1
            U = U_prev.copy()
            ns_stick, ns_arel[:] = rs_prev[0].copy(), rs_prev[1]
            step_queue[0:0] = [(frac_tag, 0.5 * (prev_level + level)), (frac_tag, level)]
            continue
        U_prev, prev_level = U.copy(), level
        rs_prev = (ns_stick.copy(), ns_arel.copy())

        if abs(level - frac_tag) < 1e-9:
            results[frac_tag] = U.copy()

    results['_meta'] = dict(driven=driven, j_driven=j_driven,
                            n_in=n_in, free=free, fixed=fixed_dofs,
                            k_drive=k_drive, load_mode='rigid_surface',
                            surface_radius=surface_radius,
                            driven_band_frac=driven_band_frac,
                            contact_P0=contact_P0, stroke_mm=stroke_mm,
                            engaged=engaged_log, n_cutback=n_cutback,
                            ever_engaged=sorted(ever_engaged))
    if return_full:
        results['_Ufull'] = U.copy()            # for warm-starting a neighbour
    return results


# ==============================================================================
# MATCHED SET + DEFORMED-PROFILE EXTRACTION  (objective support)
# ==============================================================================
def matched_set_rows(mesh, j_driven, band_frac=1.0/3.0):
    """
    Indices INTO the contact_reduced list (identical ordering base->tip in both
    the open and enclosed meshes) selecting the matched set:
      - middle `band_frac` of the contact_reduced rows (the mid-depth front-
        face profile line), EXCLUDING the driven row (its motion is imposed,
        so matching it is circular), PLUS
      - the apex/tip row (pins the FRE 'tip trails mid' mode).
    Using rows (not raw node ids) makes the matched set mesh-independent: the
    two meshes have different node counts / ids after pruning, but their
    contact_reduced lists correspond one-to-one by position.
    """
    cr = mesh.node_tags['contact_reduced']
    n = len(cr)
    lo = int(round((0.5 - band_frac/2) * (n - 1)))
    hi = int(round((0.5 + band_frac/2) * (n - 1)))
    rows = list(range(lo, hi + 1))
    # exclude the driven row (nearest cr row to j_driven)
    if j_driven in rows:
        rows.remove(j_driven)
    tip_row = n - 1
    if tip_row not in rows:
        rows.append(tip_row)
    return rows


def matched_set_nodes(mesh, j_driven, band_frac=1.0/3.0):
    """Resolve matched_set_rows to THIS mesh's node ids (order preserved)."""
    cr = mesh.node_tags['contact_reduced']
    return [cr[r] for r in matched_set_rows(mesh, j_driven, band_frac)]


def deformed_positions(mesh, U, node_ids):
    """Current (deformed) xyz of the given nodes: ref + translational part."""
    Un = U.reshape(mesh.n_nodes, 6)
    return mesh.nodes[node_ids] + Un[node_ids, :3]
