r"""
================================================================================
FRE FINGER — GEOMETRY & MESH MODULE
================================================================================
Builds a 3D thin-shell triangular mesh of a Fin Ray Effect (FRE) finger.

TOPOLOGY (looking at the finger from the side, the XY plane):

                *  <- pointy apex: spine and front flank meet here
               / \    (a ridge line spanning the full depth, not a point)
              /   \   STATIC extension: no side wall, no ribs, either variant
             =======  <- 7th rib = SEALING BULKHEAD (solid, no depth gap),
            /       \    seals the hollow cavity off from the pointy tip so
           /         \   the finger stays watertight; same y-position as the
   rung   =====       \  old flat "tip" cap, and same in BOTH variants
   rung    =====       \    both flanks taper toward the SAME centerline,
   rung     =====       \   symmetrically -> isosceles triangle in side view
            /             \
           *-----------------*  <- base (wide)
                  base

  - The finger is SYMMETRIC about its central x = base_width/2 axis: the
    spine (back edge) and the front flank (CONTACT FACE) taper inward toward
    that centerline at equal and opposite angles, from base_width apart at
    the base, THROUGH tip_width apart at y=length (the old "tip", now the
    sealing bulkhead / 7th rib), CONTINUING at the same slope until they
    meet exactly (width -> 0) at a pointy apex beyond y=length.  There is no
    flat cap at the true tip -- the spine and front-flank sheets are welded
    into a single shared ridge line there.
  - Horizontal "rungs" (ribs)      : straight crossbars connecting spine to
    flank, parallel to the base (each is an x-z cross-section at a fixed y).
    There are n_ribs+1 of them, EQUALLY SPACED from each other (exact integer
    row spacing, so the gaps look even in the mesh).  The first n_ribs are
    OPEN-FINGER ONLY and each is cut in the middle depth-wise into two
    halves (one near the z=0 face, one near the z=depth face), leaving an
    open gap between them.  The LAST one (at y=length) is different: it is
    the sealing bulkhead -- solid, no depth gap, built in BOTH variants --
    so the operational hollow cavity (open ribs, or enclosed side sheets)
    never opens into the static pointy extension.
  - The finger is a THIN SLAB in Z (depth).  In the OPEN finger there is NO
    continuous side wall skinning the z=0 / z=depth faces over the base->
    7th-rib span — the only material between the flanks there is the ribs.

For the ENCLOSED variant, over that SAME base->7th-rib span, the ribs are
removed and instead the two side flanks (the z=0 and z=depth faces) become
continuous editable sheets whose thickness (per element) and out-of-plane
Z-coordinate (per node) are the design variables. Everything else (spine,
front face, base, and the pointy extension itself) stays node-for-node
identical to the open finger.

COORDINATE CONVENTION
    x : along finger width  (spine ↔ front face), symmetric about
        x = base_width/2
    y : along finger length (base → pointy apex, which is beyond p.length)
    z : finger depth (thickness direction of the slab); side walls
        (enclosed variant only) sit here
================================================================================
"""

import numpy as np


# ==============================================================================
# PARAMETER CONTAINER
# ==============================================================================
class FingerParams:
    """All editable geometry / discretisation parameters in one place."""

    def __init__(self):
        # ---- Overall finger dimensions (mm) ----
        self.base_width   = 30.0   # x-extent at the base (spine → front face)
        self.tip_width    = 8.0    # x-extent at y=length (now the 7th-rib mark,
                                   # NOT the true tip -- see below)
        self.length       = 91.0   # y-distance from base to the 7th-rib mark,
                                   # i.e. base-plate-to-bulkhead CENTER-TO-
                                   # CENTER spacing, evenly split into
                                   # n_ribs+1 gaps -- see n_elem_per_rib_gap.
                                   # (the finger's TRUE length is longer: the
                                   # spine/front flank keep tapering at the same
                                   # slope past this point until they meet at a
                                   # pointy apex -- that extra length is derived
                                   # automatically in build_finger, not a param)
        self.depth        = 20.0   # z-extent (slab depth between the two side walls)

        # ---- Wall thickness (mm) ----
        self.t_shell      = 1.5    # nominal thickness of every shell facet

        # ---- Ribs / rungs (open finger only) ----
        self.n_ribs       = 6      # number of horizontal crossbars (rungs)
        self.rib_gap_frac = 0.35   # each rib is cut in the middle depth-wise,
                                   # leaving an open gap of this fraction of the
                                   # depth between the two rib halves (z=0 side
                                   # and z=depth side)

        # ---- Base camera window + fixed supports ----
        self.base_window_w = 15.0  # width (x) of rectangular camera gap at base
        self.base_window_h = 10.0   # height (y) of that rectangular gap
        # Fixed supports (mimicking the physical clamp of the base plate):
        #   - the 4 corners of the camera-gap cutout are fully clamped (6 DOF)
        #   - the 4 outer corners of the base-plate footprint are clamped in
        #     translation only (3 DOF), rotations left free
        # Both are derived automatically from base_window_w/h and the base
        # footprint -- no separate fraction table needed.

        # ---- Mesh density ----
        # Row density along the base->bulkhead span is DERIVED from n_ribs+1
        # evenly-spaced gaps (base->rib1, rib1->rib2, ..., rib6->bulkhead),
        # each subdivided into exactly n_elem_per_rib_gap elements, so ribs
        # land at EXACT, evenly-spaced physical positions (see build_finger).
        # Body row count = (n_ribs+1)*n_elem_per_rib_gap + 1; with the
        # defaults below that's 7*13+1 = 92 rows, dy = length/91 = 1.0mm.
        self.n_elem_per_rib_gap = 13
        self.n_width_div      = 6    # subdivisions across the width (x)
        self.n_depth_div      = 4    # subdivisions across the depth (z), side-to-side

        # ---- Material (50A silicone) ----
        self.E   = 0.8     # Young's modulus (MPa)
        self.nu  = 0.47    # Poisson's ratio
        # (thickness supplied per element at assembly time)

    # width of the finger at a given y-fraction (linear taper)
    def width_at(self, yf):
        return self.base_width + yf * (self.tip_width - self.base_width)


# ==============================================================================
# NODE / ELEMENT CONTAINERS
# ==============================================================================
class Mesh:
    def __init__(self):
        self.nodes = None          # (N,3) float
        self.tris  = None          # (M,3) int   node indices
        self.tri_wall = None       # (M,)  int   which wall each tri belongs to
        self.node_tags = {}        # name -> list of node indices
        self.tri_tags  = {}        # name -> list of tri indices

    @property
    def n_nodes(self):
        return len(self.nodes)

    @property
    def n_tris(self):
        return len(self.tris)


# Wall/group identifiers
WALL_SIDE_A = 0    # z = 0 side wall
WALL_SIDE_B = 1    # z = depth side wall
WALL_SPINE  = 2    # back vertical wall (x=0 plane)
WALL_FRONT  = 3    # front flank = CONTACT FACE
WALL_BASE   = 4    # bottom
WALL_TIP    = 5    # tip cap
WALL_RIB    = 6    # internal rungs (open finger only)

# Which side of each wall's own triangle winding is "outward" (away from the
# finger's hollow interior). build_finger's raw triangle winding (via
# _grid_tris) is NOT globally consistent for an outward normal, but IS 100%
# consistent WITHIN each wall (never a mixed wall) -- so a fixed per-wall
# sign flips the raw cross(n1-n0, n2-n0) normal onto the true outward
# direction. +1 = raw winding already points outward, -1 = needs flipping.
# WALL_RIB is deliberately excluded (sign 0, i.e. no eccentricity): a rib is
# an internal strut with no single meaningful "outside" face, and ribs never
# appear in the enclosed/manufactured mesh anyway (open finger only).
WALL_OUTWARD_SIGN = {WALL_SIDE_A: -1, WALL_SIDE_B: 1, WALL_SPINE: 1,
                     WALL_FRONT: -1, WALL_BASE: 1, WALL_TIP: 1, WALL_RIB: 0}


# ==============================================================================
# HELPER : triangulate a quad grid (structured) into two triangles per cell
# ==============================================================================
def _grid_tris(id_grid):
    """id_grid : (ny, nx) array of node ids -> list of triangles."""
    tris = []
    ny, nx = id_grid.shape
    for j in range(ny - 1):
        for i in range(nx - 1):
            n00 = id_grid[j,   i]
            n10 = id_grid[j,   i+1]
            n01 = id_grid[j+1, i]
            n11 = id_grid[j+1, i+1]
            # Checkerboard the split diagonal so CST/DKT directional bias
            # cancels cell-to-cell instead of accumulating one way across the
            # whole sheet (fixes a z=0-vs-z=depth deformation skew seen under
            # the nonlinear solve).
            if (i + j) % 2 == 0:
                tris.append([n00, n10, n11])
                tris.append([n00, n11, n01])
            else:
                tris.append([n00, n10, n01])
                tris.append([n10, n11, n01])
    return tris


# ==============================================================================
# MAIN BUILDER
# ==============================================================================
def build_finger(p: FingerParams, enclosed: bool):
    """
    Build a watertight-ish thin-shell mesh of the finger.

    enclosed=False -> open FRE finger: no side walls, only ribs (each rib cut
                      in two along depth, one half near each z face) over the
                      base->7th-rib span.
    enclosed=True  -> no ribs; side walls are the editable design sheets,
                      over that SAME base->7th-rib span.

    Both variants share an identical, STATIC pointy tip extension beyond the
    7th rib (no side wall, no ribs there in either case) and an identical
    SOLID sealing bulkhead exactly at the 7th rib -- so the operational
    hollow cavity (open ribs, or enclosed side sheets) is always sealed off
    from the pointy extension, keeping the finger watertight.

    Node sharing: spine, front and base (and, when enclosed, the side walls)
    share their boundary node rows so the shell is connected.  We build a
    structured node lattice indexed by (j along length, i across width, k
    across depth) and pick the surface shells from it.  This guarantees the
    open and enclosed meshes are node-for-node identical everywhere except
    the (removed) ribs / side walls.

    The finger is symmetric about the centerline x = base_width/2: both the
    spine (i=0) and the front flank / contact face (i=nx-1) taper inward
    toward that centerline at equal and opposite angles, from base_width
    apart at the base to tip_width apart at y=p.length (the old flat tip,
    now just the topmost rib), and CONTINUE at that same slope until they
    meet exactly at x=x_center -- a pointy apex ridge, beyond y=p.length.
    At that ridge the spine and front-flank node lattices are welded onto
    the same nodes (they are, geometrically, the same edge).
    """
    # rows spanning base(0) -> the 7th-rib mark: n_ribs+1 evenly-spaced gaps
    # (base->rib1, rib1->rib2, ..., rib6->bulkhead), each EXACTLY
    # n_elem_per_rib_gap elements -- see FingerParams.n_elem_per_rib_gap.
    n_total_ribs = p.n_ribs + 1
    ny_body = n_total_ribs * p.n_elem_per_rib_gap + 1
    nx = p.n_width_div + 1          # nodes across width (x)
    nz = p.n_depth_div + 1          # nodes across depth (z)
    x_center = p.base_width / 2.0   # fixed symmetry axis for both flanks

    dy = p.length / (ny_body - 1)   # row pitch, set by the base->7th-rib span

    # Extrapolate the SAME taper line past y=length until the half-width
    # hits exactly zero -- that's the pointy apex.
    yf_apex = p.base_width / (p.base_width - p.tip_width)
    y_apex = yf_apex * p.length
    extra_length = y_apex - p.length
    n_extra_rows = max(1, int(round(extra_length / dy)))
    dy_ext = extra_length / n_extra_rows
    ny = ny_body + n_extra_rows     # total rows, base(0) .. apex(ny-1)
    j_last_rib = ny_body - 1        # old flat-tip cross-section -> now a rib
    j_apex = ny - 1                 # pointy apex ridge

    def y_of_row(j):
        if j <= j_last_rib:
            return j * dy
        return p.length + (j - j_last_rib) * dy_ext

    # ---- full structured lattice of surface nodes -------------------------
    # We only actually need shell surfaces, but building the full lattice and
    # then selecting surface nodes keeps indexing simple and keeps the two
    # meshes perfectly consistent.
    node_id = {}
    nodes   = []

    def add(j, i, k):
        # At the apex ridge the spine (i=0) and front flank (i=nx-1)
        # coincide -- weld them onto the same node so the tip is one
        # connected edge instead of two free, overlapping edges.
        if j == j_apex and i == nx - 1:
            i = 0
        key = (j, i, k)
        if key in node_id:
            return node_id[key]
        y  = y_of_row(j)
        hw = max(p.width_at(y / p.length) / 2.0, 0.0)   # half-width, clipped
        x  = x_center - hw + (i / (nx - 1)) * (2.0 * hw)
        z  = (k / (nz - 1)) * p.depth
        nid = len(nodes)
        nodes.append([x, y, z])
        node_id[key] = nid
        return nid

    tris     = []
    tri_wall = []

    def emit(tlist, wall):
        for t in tlist:
            tris.append(t)
            tri_wall.append(wall)

    # ---- Side wall A (k=0) and B (k=nz-1) : full x–y sheets ---------------
    # ENCLOSED ONLY, and only over the ORIGINAL base->7th-rib span (ny_body
    # rows). The pointy extension beyond the 7th rib has no side skin in
    # either variant; it's sealed off by the solid 7th-rib bulkhead built
    # further down.
    if enclosed:
        for k, wall in ((0, WALL_SIDE_A), (nz - 1, WALL_SIDE_B)):
            grid = np.empty((ny_body, nx), dtype=int)
            for j in range(ny_body):
                for i in range(nx):
                    grid[j, i] = add(j, i, k)
            emit(_grid_tris(grid), wall)

    # ---- Spine wall (i=0) : y–z sheet ------------------------------------
    grid = np.empty((ny, nz), dtype=int)
    for j in range(ny):
        for k in range(nz):
            grid[j, k] = add(j, 0, k)
    emit(_grid_tris(grid), WALL_SPINE)

    # ---- Front flank (i=nx-1) : y–z sheet  = CONTACT FACE ----------------
    # At j_apex this aliases onto the spine's nodes (see add()), so the two
    # sheets close seamlessly into a single ridge instead of a flat tip cap.
    grid = np.empty((ny, nz), dtype=int)
    for j in range(ny):
        for k in range(nz):
            grid[j, k] = add(j, nx - 1, k)
    emit(_grid_tris(grid), WALL_FRONT)

    # ---- Base (j=0) : x–z sheet with rectangular camera window -----------
    # Build the base but skip cells falling inside the central window.
    wbase = p.width_at(0.0)
    x_lo  = wbase/2 - p.base_window_w/2
    x_hi  = wbase/2 + p.base_window_w/2
    z_lo  = p.depth/2 - p.base_window_h/2
    z_hi  = p.depth/2 + p.base_window_h/2
    bgrid = np.empty((nx, nz), dtype=int)
    for i in range(nx):
        for k in range(nz):
            bgrid[i, k] = add(0, i, k)
    for i in range(nx - 1):
        for k in range(nz - 1):
            # cell centre
            xc = 0.5 * (nodes[bgrid[i, k]][0]   + nodes[bgrid[i+1, k]][0])
            zc = 0.5 * (nodes[bgrid[i, k]][2]   + nodes[bgrid[i, k+1]][2])
            if x_lo < xc < x_hi and z_lo < zc < z_hi:
                continue  # window -> no material
            n00 = bgrid[i,   k]
            n10 = bgrid[i+1, k]
            n01 = bgrid[i,   k+1]
            n11 = bgrid[i+1, k+1]
            emit([[n00, n10, n11], [n00, n11, n01]], WALL_BASE)

    # ---- Ribs + sealing bulkhead -------------------------------------------
    # Each REGULAR rib is an x-z cross-section at a fixed y, parallel to the
    # base, spanning the full width from spine to front flank, OPEN-FINGER
    # ONLY.  With no side wall skinning the z=0 / z=depth faces, each regular
    # rib is cut in the middle depth-wise into two separate halves -- one
    # near the z=0 face, one near the z=depth face -- leaving an open gap
    # between them (rib_gap_frac of the depth).
    #
    # Rib rows land EXACTLY at j = k*n_elem_per_rib_gap for k=1..n_ribs+1 --
    # e.g. 13, 26, ..., 91 at the defaults -- with the base->rib1 gap the
    # SAME n_elem_per_rib_gap width as every inter-rib gap. The last of these
    # (k=n_total_ribs) is j_last_rib itself, the old flat tip cross-section,
    # now the 7th rib -- built SOLID (no depth gap) in BOTH variants, a
    # bulkhead sealing the operational hollow cavity off from the static
    # pointy tip extension beyond it, keeping the finger watertight there.
    rib_rows = [k * p.n_elem_per_rib_gap for k in range(1, n_total_ribs + 1)]
    regular_rib_rows = rib_rows[:-1]     # gapped, open finger only
    bulkhead_row = rib_rows[-1]          # == j_last_rib; solid, both variants

    if not enclosed:
        z_gap  = p.rib_gap_frac * p.depth
        z_gap_lo = p.depth/2 - z_gap/2
        z_gap_hi = p.depth/2 + z_gap/2
        for j in regular_rib_rows:
            grid = np.empty((nx, nz), dtype=int)
            for i in range(nx):
                for k in range(nz):
                    grid[i, k] = add(j, i, k)
            for k in range(nz - 1):
                zc = 0.5 * (nodes[grid[0, k]][2] + nodes[grid[0, k+1]][2])
                if z_gap_lo < zc < z_gap_hi:
                    continue  # open gap between the two rib halves
                for i in range(nx - 1):
                    n00 = grid[i,   k]
                    n10 = grid[i+1, k]
                    n01 = grid[i,   k+1]
                    n11 = grid[i+1, k+1]
                    emit([[n00, n10, n11], [n00, n11, n01]], WALL_RIB)

    # Sealing bulkhead (7th rib): solid, full x-z cross-section, no gap,
    # built in BOTH variants at j_last_rib.
    grid = np.empty((nx, nz), dtype=int)
    for i in range(nx):
        for k in range(nz):
            grid[i, k] = add(bulkhead_row, i, k)
    emit(_grid_tris(grid), WALL_TIP)

    nodes    = np.array(nodes, dtype=float)
    tris     = np.array(tris,  dtype=int)
    tri_wall = np.array(tri_wall, dtype=int)

    # ---- Prune nodes not referenced by any triangle -----------------------
    # (the structured lattice creates interior points we never turn into
    #  shells; drop them and remap all indices + the node_id lookup.)
    used = np.unique(tris)
    remap = -np.ones(len(nodes), dtype=int)
    remap[used] = np.arange(len(used))
    nodes = nodes[used]
    tris  = remap[tris]
    node_id = {key: remap[old] for key, old in node_id.items()
               if remap[old] >= 0}

    m = Mesh()
    m.nodes    = nodes
    m.tris     = tris
    m.tri_wall = tri_wall

    # ---- Tag contact-face nodes (front flank) ----------------------------
    # At j_apex the front flank was welded onto the spine's nodes (i=0, see
    # add()), so (j_apex, nx-1, k) was never stored as its own key -- look
    # it up under the aliased key there instead.
    def front_node(j, k):
        i = 0 if j == j_apex else nx - 1
        return node_id[(j, i, k)]

    contact_nodes = []
    for j in range(ny):
        for k in range(nz):
            contact_nodes.append(front_node(j, k))
    m.node_tags['contact'] = sorted(set(contact_nodes))

    # A reduced, representative set: one node per length row at mid-depth,
    # giving exactly ny masters (clean, interpretable C-matrix).
    kmid = (nz - 1) // 2
    m.node_tags['contact_reduced'] = [front_node(j, kmid) for j in range(ny)]

    # ---- Tag side-wall DESIGN nodes / elements (ENCLOSED only) -----------
    # tri_tags['side']  : every side-wall triangle -- all of them get an
    #   optimisable thickness, since thickness is just an element property
    #   and doesn't break geometric continuity with the frozen surroundings.
    # node_tags['side'] : only the INTERIOR side-wall nodes (i and j strictly
    #   inside the boundary) get an optimisable out-of-plane z-offset.  The
    #   perimeter rows/columns (i=0 shared with the spine, i=nx-1 shared with
    #   the front flank/contact face, j=0 shared with the base, j=j_last_rib
    #   shared with the sealing bulkhead) are EXCLUDED so those nodes stay
    #   exactly where they are in the open finger -- only the side walls
    #   themselves ever move.  The domain is the original base->7th-rib span
    #   (ny_body rows), same as before the pointy tip extension existed.
    if enclosed:
        side_nodes = set()
        for j in range(1, ny_body - 1):
            for i in range(1, nx - 1):
                side_nodes.add(node_id[(j, i, 0)])
                side_nodes.add(node_id[(j, i, nz - 1)])
        m.node_tags['side'] = sorted(side_nodes)
        m.tri_tags['side'] = [t for t in range(m.n_tris)
                              if m.tri_wall[t] in (WALL_SIDE_A, WALL_SIDE_B)]
    else:
        m.node_tags['side'] = []
        m.tri_tags['side'] = []

    # ---- Tag fixed support points on the base plate -----------------------
    # fixed_full  : the 4 corners of the camera-gap cutout -- fully clamped
    #               (all 6 DOF), snapped to the nearest existing base-row node.
    # fixed_trans : the 4 outer corners of the base-plate footprint --
    #               translational DOFs only (u,v,w), rotations free, matching
    #               the intended physical bolt-down clamp of the base plate.
    dx_base = wbase / (nx - 1)
    dz_full = p.depth / (nz - 1)
    i_lo = int(round(x_lo / dx_base)); i_hi = int(round(x_hi / dx_base))
    k_lo = int(round(z_lo / dz_full)); k_hi = int(round(z_hi / dz_full))
    fixed_full = {node_id[(0, i_lo, k_lo)], node_id[(0, i_hi, k_lo)],
                 node_id[(0, i_lo, k_hi)], node_id[(0, i_hi, k_hi)]}
    m.node_tags['fixed_full'] = sorted(fixed_full)

    fixed_trans = {node_id[(0, 0, 0)],      node_id[(0, nx - 1, 0)],
                   node_id[(0, 0, nz - 1)], node_id[(0, nx - 1, nz - 1)]}
    m.node_tags['fixed_trans'] = sorted(fixed_trans)

    # ---- Lattice metadata (for the nonlinear solver / driven-line lookup) ---
    # Publishes the indexing already used internally above so callers can pick
    # e.g. a driven z-column or the mid-depth contact line without recomputing
    # the geometry rules.
    m.lattice = dict(ny=ny, nx=nx, nz=nz, ny_body=ny_body, j_last_rib=j_last_rib,
                     j_apex=j_apex, node_id=node_id, y_of_row=y_of_row,
                     x_center=x_center)

    return m


# ==============================================================================
# PER-TRIANGLE THICKNESS -- uniform-per-wall-group profile
# ==============================================================================
def build_wall_thickness(m, p, t_contact=3.0, t_base=3.0, t_ribs=1.5,
                         contact_walls=(WALL_SPINE, WALL_FRONT),
                         rib_walls=(WALL_RIB, WALL_TIP),
                         verbose=False):
    """
    Per-triangle thickness array (m.n_tris,) for a mesh built by build_finger.
    Every triangle gets one of three constant thicknesses:

      - contact_walls (default: WALL_SPINE + WALL_FRONT, i.e. the back
        "slope" wall and the front flank / CONTACT FACE, which taper
        together at equal and opposite angles -- see the module docstring)
        -> t_contact
      - WALL_BASE (the bottom plate)                       -> t_base
      - rib_walls (default: WALL_RIB + WALL_TIP, i.e. the open finger's
        rungs plus the sealing bulkhead -- the docstring's "7th rib")
        -> t_ribs
      - everything else (WALL_SIDE_A/B, the enclosed variant's editable side
        sheets) -> t_contact as a placeholder; irrelevant in practice, since
        SideDesign.apply() always overwrites side-wall triangle thickness
        with its own default or optimised value before a solve ever uses it.

    Returns
    -------
    thickness : (m.n_tris,) float64
    info      : dict of per-wall thickness-value counts (for logging/audit)
    """
    # side walls (WALL_SIDE_A/B) fall through to this default and are never
    # explicitly assigned -- see the "everything else" note above.
    t = np.full(m.n_tris, float(t_contact), dtype=float)
    t[np.isin(m.tri_wall, list(contact_walls))] = float(t_contact)
    t[np.isin(m.tri_wall, list(rib_walls))] = float(t_ribs)
    t[m.tri_wall == WALL_BASE] = float(t_base)

    # ---- audit info ---------------------------------------------------------
    wall_names = {WALL_SIDE_A: 'WALL_SIDE_A', WALL_SIDE_B: 'WALL_SIDE_B',
                  WALL_SPINE: 'WALL_SPINE', WALL_FRONT: 'WALL_FRONT',
                  WALL_BASE: 'WALL_BASE', WALL_TIP: 'WALL_TIP',
                  WALL_RIB: 'WALL_RIB'}
    info = {}
    for wid, name in wall_names.items():
        wsel = (m.tri_wall == wid)
        if not np.any(wsel):
            continue
        vals, counts = np.unique(t[wsel], return_counts=True)
        info[name] = dict(zip((float(v) for v in vals), (int(c) for c in counts)))

    if verbose:
        print(f"[build_wall_thickness] t_contact={t_contact}mm (spine+front) "
              f"t_base={t_base}mm (bottom) t_ribs={t_ribs}mm (ribs+bulkhead)")
        for name in wall_names.values():
            if name in info:
                print(f"[build_wall_thickness]   {name}: {info[name]}")

    return t, info


# ==============================================================================
# ECCENTRIC-SHELL REFERENCE-SURFACE OFFSET
# ==============================================================================
def wall_eccentricity(m, thickness):
    """
    Per-triangle eccentricity (m.n_tris,) of the physical mid-surface from
    the mesh/reference surface (mm), for treating the mesh as the finger's
    INNER surface (material extends fully OUTWARD by `thickness`) instead of
    the standard shell assumption of the mesh being the mid-surface.

    eccentricity = WALL_OUTWARD_SIGN[wall] * thickness / 2.0 -- signed
    distance, along that triangle's own outward normal, from the mesh node
    surface to the true physical mid-surface. Zero (an ordinary mid-surface
    shell) for WALL_RIB and for any triangle whose wall isn't in
    WALL_OUTWARD_SIGN.

    Pass the result as `solve_nonlinear(..., eccentricity=...)` /
    `assemble_K(..., eccentricity=...)`. thickness may be scalar or
    (m.n_tris,), matching build_wall_thickness's own return shape.
    """
    thickness = np.broadcast_to(np.asarray(thickness, dtype=float), (m.n_tris,))
    sign = np.array([WALL_OUTWARD_SIGN.get(w, 0) for w in m.tri_wall], dtype=float)
    return sign * thickness / 2.0
