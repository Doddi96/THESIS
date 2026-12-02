r"""
================================================================================
FRE FINGER — THIN-SHELL FEA + GUYAN REDUCTION
================================================================================
Flat triangular shell element = CST membrane + DKT bending plate.

Why a shell (not a CST-only membrane):
  The enclosed design deforms its side sheets OUT OF PLANE (that is the whole
  point of the z-coordinate design variable).  A membrane-only element has no
  out-of-plane stiffness, so moving a node in z would change nothing physical.
  A shell element carries bending, so an out-of-plane bump genuinely stiffens
  or softens the structure — which is what we optimise over.

Per node: 6 DOF  ->  (u, v, w, θx, θy, θz)
  u,v,w  : translations
  θx,θy,θz : rotations   (θz is the drilling DOF, given a small fictitious
             stiffness so the global matrix is non-singular)

Element construction (standard flat-shell approach):
  1. Build a local frame in the triangle's plane.
  2. Membrane stiffness (CST)      -> local DOFs (u,v) per node        (6x6)
  3. Bending stiffness (DKT)       -> local DOFs (w,θx,θy) per node    (9x9)
  4. Scatter both into an 18x18 local shell matrix, add drilling stiffness.
  5. Rotate local(18) -> global(18) with the nodal transformation.

ECCENTRIC-SHELL REFERENCE SURFACE: the mesh is treated as the finger's INNER
surface, with material extending OUTWARD by the wall thickness, rather than
the ordinary shell assumption of the mesh sitting at the material mid-surface
(see fre_mesh.wall_eccentricity). This is the classical single-layer
laminate-theory correction for an offset reference surface: bending
stiffness scales by (1 + 12*ecc**2/t**2) (a parallel-axis-theorem term), plus
a bending-membrane coupling block that vanishes when ecc=0 (an ordinary
mid-surface shell).

GUYAN (static) REDUCTION:
  Partition free DOFs into master (contact) m and slave s:
      [K_mm  K_ms][u_m]   [f_m]
      [K_sm  K_ss][u_s] = [ 0 ]
  Condense:  K_red = K_mm - K_ms  K_ss^{-1} K_sm
  Compliance of the contact face:  C = K_red^{-1}
================================================================================
"""

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import splu


DOF_PER_NODE = 6


# ------------------------------------------------------------------ membrane
def cst_BDA(xy, E, nu):
    """
    xy: (3,2) local coords. Returns (B, D, A, b, c):
      B : (3,6) strain-displacement matrix, in-plane (u,v) DOFs.
      D : (3,3) plane-stress constitutive matrix.
      A : signed area (0.0 for a degenerate/zero-area triangle).
      b, c : (3,) raw shape-function-gradient coefficients (the un-normalized
        y/x differences CST's B is built from).
    Degenerate triangle: B=zeros((3,6)), b=c=zeros(3), A=0.0 -- caller must
    check A before using B/b/c.
    """
    x1, y1 = xy[0]; x2, y2 = xy[1]; x3, y3 = xy[2]
    A2 = (x2 - x1)*(y3 - y1) - (x3 - x1)*(y2 - y1)
    A = 0.5 * A2
    D = E/(1 - nu**2) * np.array([[1,  nu, 0],
                                  [nu, 1,  0],
                                  [0,  0,  (1-nu)/2]])
    if abs(A) < 1e-14:
        return np.zeros((3, 6)), D, 0.0, np.zeros(3), np.zeros(3)
    b = np.array([y2 - y3, y3 - y1, y1 - y2])
    c = np.array([x3 - x2, x1 - x3, x2 - x1])
    B = np.zeros((3, 6))
    for k in range(3):
        B[0, 2*k]   = b[k]
        B[1, 2*k+1] = c[k]
        B[2, 2*k]   = c[k]
        B[2, 2*k+1] = b[k]
    B /= A2
    return B, D, A, b, c


def _cst_membrane(xy, E, nu, t):
    """CST plane-stress membrane. xy: (3,2) local coords. Returns 6x6."""
    B, D, A, b, c = cst_BDA(xy, E, nu)
    if A == 0.0:
        return np.zeros((6, 6)), 0.0
    Km = t * A * (B.T @ D @ B)
    return Km, A


# ------------------------------------------------------------------ bending (DKT)
def _dkt_bending(xy, E, nu, t):
    """
    Discrete Kirchhoff Triangle (DKT) plate-bending stiffness.
    xy: (3,2) local in-plane coords. DOF order per node: (w, thx, thy).
    Returns (Kb, Bb_int): Kb is the 9x9 stiffness. Bb_int is (3,9), the raw
    quadrature sum sum((A/3) * B(xi,eta)) over the 3 mid-edge points -- the
    same strain-displacement operator Kb is built from, BEFORE the material D
    matrix is applied, needed by local_shell_K's eccentric-shell bending-
    membrane coupling block. Canonical Batoz/Bathe/Ho (1980) formulation.
    """
    x1, y1 = xy[0]; x2, y2 = xy[1]; x3, y3 = xy[2]
    x23, y23 = x2 - x3, y2 - y3
    x31, y31 = x3 - x1, y3 - y1
    x12, y12 = x1 - x2, y1 - y2
    det = x31*(-y12) - (-x12)*y31           # = 2*Area
    A = 0.5 * abs(det)
    if A < 1e-14:
        return np.zeros((9, 9)), np.zeros((3, 9))

    l23 = x23*x23 + y23*y23
    l31 = x31*x31 + y31*y31
    l12 = x12*x12 + y12*y12

    # side-based constants (indices 4,5,6 correspond to edges 23,31,12)
    P4 = -6*x23/l23; P5 = -6*x31/l31; P6 = -6*x12/l12
    t4 = -6*y23/l23; t5 = -6*y31/l31; t6 = -6*y12/l12
    q4 = 3*x23*y23/l23; q5 = 3*x31*y31/l31; q6 = 3*x12*y12/l12
    r4 = 3*y23*y23/l23; r5 = 3*y31*y31/l31; r6 = 3*y12*y12/l12

    def dHx_dxi(xi, eta):
        return np.array([
            P6*(1-2*xi) + (P5-P6)*eta,
            q6*(1-2*xi) - (q5+q6)*eta,
            -4 + 6*(xi+eta) + r6*(1-2*xi) - eta*(r5+r6),
            -P6*(1-2*xi) + (P4+P6)*eta,
            q6*(1-2*xi) + (q4-q6)*eta,
            -2 + 6*xi + r6*(1-2*xi) + eta*(r4-r6),
            -(P5)*eta - P4*eta,
            (q4-q5)*eta,
            (r4-r5)*eta])
    def dHx_deta(xi, eta):
        return np.array([
            -P5*(1-2*eta) - (P6-P5)*xi,
            q5*(1-2*eta) - (q5+q6)*xi,
            -4 + 6*(xi+eta) + r5*(1-2*eta) - xi*(r5+r6),
            (P4+P6)*xi,
            (q4-q6)*xi,
            (r4-r6)*xi,
            P5*(1-2*eta) - (P4+P5)*xi,
            q5*(1-2*eta) + (q4-q5)*xi,
            -2 + 6*eta + r5*(1-2*eta) + xi*(r4-r5)])
    def dHy_dxi(xi, eta):
        return np.array([
            t6*(1-2*xi) + (t5-t6)*eta,
            1 + r6*(1-2*xi) - (r5+r6)*eta,
            -q6*(1-2*xi) + (q5+q6)*eta,
            -t6*(1-2*xi) + (t4+t6)*eta,
            -1 + r6*(1-2*xi) + (r4-r6)*eta,
            -q6*(1-2*xi) - (q4-q6)*eta,
            -(t4+t5)*eta,
            (r4-r5)*eta,
            -(q4-q5)*eta])
    def dHy_deta(xi, eta):
        return np.array([
            -t5*(1-2*eta) - (t6-t5)*xi,
            1 + r5*(1-2*eta) - (r5+r6)*xi,
            -q5*(1-2*eta) + (q5+q6)*xi,
            (t4+t6)*xi,
            (r4-r6)*xi,
            -(q4-q6)*xi,
            t5*(1-2*eta) - (t4+t5)*xi,
            -1 + r5*(1-2*eta) + (r4-r5)*xi,
            -q5*(1-2*eta) - (q4-q5)*xi])

    # Jacobian mapping (xi,eta)->(x,y):  d/dx, d/dy from d/dxi, d/deta
    #   [d/dx]   1  [ y31  y12 ] [d/dxi ]
    #   [d/dy] = -- [ x13  x21 ] [d/deta]
    #            det
    x13 = -x31; x21 = -x12
    D = E*t**3/(12*(1 - nu**2)) * np.array([[1,  nu, 0],
                                            [nu, 1,  0],
                                            [0,  0,  (1-nu)/2]])
    K = np.zeros((9, 9))
    Bb_int = np.zeros((3, 9))
    for (xi, eta) in [(0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]:
        hx_xi = dHx_dxi(xi, eta); hx_et = dHx_deta(xi, eta)
        hy_xi = dHy_dxi(xi, eta); hy_et = dHy_deta(xi, eta)
        Hx_x = (y31*hx_xi + y12*hx_et) / det
        Hx_y = (x13*hx_xi + x21*hx_et) / det
        Hy_x = (y31*hy_xi + y12*hy_et) / det
        Hy_y = (x13*hy_xi + x21*hy_et) / det
        B = np.vstack([Hx_x, Hy_y, Hx_y + Hy_x])       # (3,9)
        K += (A/3.0) * (B.T @ D @ B)
        Bb_int += (A/3.0) * B
    return K, Bb_int


# ------------------------------------------------------------------ shell elem
def local_frame(P1, P2, P3):
    """
    Return (R, xy): R is the world->local (3x3) rotation, xy the local 2D
    coords of the 3 nodes. (None, None) for a degenerate (zero-area) triangle.
    Factored out of shell_element so the corotational solver can rebuild the
    frame at each iteration's CURRENT (deformed) node positions.
    """
    P1 = np.asarray(P1, float); P2 = np.asarray(P2, float); P3 = np.asarray(P3, float)
    v12 = P2 - P1; v13 = P3 - P1
    nrm = np.cross(v12, v13)
    L = np.linalg.norm(nrm)
    if L < 1e-14:
        return None, None
    e3 = nrm / L
    e1 = v12 / (np.linalg.norm(v12) + 1e-30)
    e2 = np.cross(e3, e1)
    R = np.vstack([e1, e2, e3])              # world->local (3x3)

    xy = np.array([[0.0, 0.0],
                   [np.dot(v12, e1), np.dot(v12, e2)],
                   [np.dot(v13, e1), np.dot(v13, e2)]])
    return R, xy


def local_shell_K(xy, E, nu, t, ecc=0.0):
    """
    18x18 LOCAL shell stiffness (membrane + DKT bending + drilling).
    DOF order per node: (u,v,w,thx,thy,thz). Factored out of shell_element so
    the corotational solver can cache/reuse it at a fixed reference frame.

    ecc : signed eccentricity (mm) of the physical mid-surface from this
        element's node/reference surface, along its own local +z (see
        fre_mesh.wall_eccentricity). ecc=0.0 is an ordinary mid-surface
        shell. Nonzero ecc adds the eccentric-shell correction described in
        the module docstring.
    """
    Km, A = _cst_membrane(xy, E, nu, t)      # 6x6  (u,v)
    Kb, Bb_int = _dkt_bending(xy, E, nu, t)  # 9x9  (w,thx,thy); (3,9) raw op

    Kmb = None
    if ecc != 0.0 and A > 0.0:
        B_m, D0, _, _, _ = cst_BDA(xy, E, nu)    # raw plane-stress D0 (no t factor)
        Kb = Kb * (1.0 + 12.0 * ecc**2 / t**2)   # parallel-axis bending correction
        Kmb = ecc * t * (B_m.T @ D0 @ Bb_int)    # (6,9) bending-membrane coupling

    # local 18x18 in order (u,v,w,thx,thy,thz) per node
    Kl = np.zeros((18, 18))
    m_map = [0, 1, 6, 7, 12, 13]             # u,v of nodes 1..3
    b_map = [2, 3, 4, 8, 9, 10, 14, 15, 16]  # w,thx,thy of nodes 1..3
    for a in range(6):
        for b in range(6):
            Kl[m_map[a], m_map[b]] += Km[a, b]
    for a in range(9):
        for b in range(9):
            Kl[b_map[a], b_map[b]] += Kb[a, b]
    if Kmb is not None:
        for a in range(6):
            for b in range(9):
                Kl[m_map[a], b_map[b]] += Kmb[a, b]
                Kl[b_map[b], m_map[a]] += Kmb[a, b]

    # drilling (thz) fictitious stiffness ~ small fraction of bending diag
    kdr = 1e-4 * (abs(np.trace(Kb)) / 3.0 + 1e-12)
    for node in range(3):
        Kl[6*node + 5, 6*node + 5] += kdr
    return Kl


def shell_element(P1, P2, P3, E, nu, t, ecc=0.0):
    """
    Flat-shell 18x18 stiffness in GLOBAL coords for triangle (P1,P2,P3).
    DOF order per node: (u,v,w,thx,thy,thz). ecc: see local_shell_K.
    """
    R, xy = local_frame(P1, P2, P3)
    if R is None:
        return np.zeros((18, 18))
    Kl = local_shell_K(xy, E, nu, t, ecc)

    # nodal transformation T (18x18): block-diag of R for each 3-vector
    T = np.zeros((18, 18))
    for blk in range(6):                     # 6 3-vectors (2 per node)
        T[3*blk:3*blk+3, 3*blk:3*blk+3] = R
    Kg = T.T @ Kl @ T
    return Kg


# ------------------------------------------------------------------ assembly
def assemble_K(nodes, tris, E, nu, thickness, eccentricity=0.0):
    """
    Global stiffness (sparse). thickness, eccentricity: scalar or (n_tris,)
    per-element (see local_shell_K for eccentricity's meaning).
    """
    N = len(nodes)
    ndof = DOF_PER_NODE * N
    K = lil_matrix((ndof, ndof))
    if np.isscalar(thickness):
        thickness = np.full(len(tris), float(thickness))
    if np.isscalar(eccentricity):
        eccentricity = np.full(len(tris), float(eccentricity))
    for e, tri in enumerate(tris):
        Ke = shell_element(nodes[tri[0]], nodes[tri[1]], nodes[tri[2]],
                           E, nu, thickness[e], eccentricity[e])
        dofs = np.empty(18, dtype=int)
        for a in range(3):
            dofs[6*a:6*a+6] = np.arange(DOF_PER_NODE*tri[a],
                                        DOF_PER_NODE*tri[a] + 6)
        K[np.ix_(dofs, dofs)] += Ke
    return K.tocsr()


# ------------------------------------------------------------------ reduction
def guyan_reduce(K, master_dofs, fixed_dofs):
    """
    Guyan/static condensation onto master_dofs, with fixed_dofs removed.
    Returns K_red (dense, len(master) x len(master)).
    """
    ndof = K.shape[0]
    all_d = np.arange(ndof)
    free  = np.setdiff1d(all_d, fixed_dofs)

    Kff = K[np.ix_(free, free)].tocsc()

    # positions of masters within the free set
    m_in_free = np.searchsorted(free, master_dofs)
    # guard: only keep masters that are actually free
    keep = np.isin(master_dofs, free)
    m_in_free = m_in_free[keep]

    s_in_free = np.setdiff1d(np.arange(len(free)), m_in_free)

    Kmm = Kff[np.ix_(m_in_free, m_in_free)].toarray()
    Kms = Kff[np.ix_(m_in_free, s_in_free)].tocsc()
    Ksm = Kff[np.ix_(s_in_free, m_in_free)].tocsc()
    Kss = Kff[np.ix_(s_in_free, s_in_free)].tocsc()

    lu = splu(Kss)
    X  = lu.solve(Ksm.toarray())             # Kss^{-1} Ksm
    K_red = Kmm - Kms.toarray() @ X
    return K_red, keep
