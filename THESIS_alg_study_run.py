r"""
Preliminary Algorithm Study: CMA-ES vs BOBYQA vs MADS on the coarse study model
(see THESIS_alg_study_env.py). Production code is imported unchanged; only this
study's processes get the study settings.

Same problem for all three algorithms:
  objective   production curl-match residual (fre_optimize_nonlinear's
              _solve_design + _weighted_residual), failed/timed-out solve = 10.0
  variables   60 (node_rows control layout, mirrored), normalised: offset =
              x * 7mm, bounds [-1, 10/7] (= -7..+10mm), base cap as production
  start       flat side sheet (x0 = 0); initial step 1/3 (= 2.33mm, the
              production CMA-ES sigma0) -- CMA sigma0, BOBYQA rhobeg, NOMAD
              INITIAL_FRAME_SIZE
  budget      3200 evaluations (production cap)
  stop        production convergence rule, applied identically to all three,
              per EVALUATION: stop when the best residual improved by less than
              0.5% (relative) over the last 320 evaluations (= the production
              20 generations x 16); or the algorithm's own termination.
Algorithms (published reference implementations):
  CMA-ES   pycma (Hansen), popsize 16 (default for n=60), seed 42; each
           generation evaluated in parallel on 16 workers (as production)
  BOBYQA   Py-BOBYQA (Cartis, Fiala, Marteau, Roberts 2019), defaults
           (npt = 2n+1 = 121); inherently SERIAL -> one evaluation at a time
  MADS     NOMAD 4.6 (Audet, Le Digabel, ...) via PyNomad; OrthoMADS 2n poll,
           default Nelder-Mead search, opportunistic, blocks of 16 points
           evaluated in parallel on 16 workers. NOMAD snaps the initial frame
           size to a power of ten, so it sees the variables scaled by 3
           (frame 1 = step 1/3). Two non-defaults, both because
           NOMAD's quadratic-model defaults stall for n >= 50 (measured: no
           progress for minutes on a 60-D test function): DIRECTION_TYPE
           ORTHO 2N (default N+1 QUAD builds a quad model per poll) and
           EVAL_QUEUE_SORT DIR_LAST_SUCCESS (default QUADRATIC_MODEL). NOMAD
           itself disables its model search for n >= 50.
Iteration = CMA-ES generation / BOBYQA trust-region iteration (from its
progress output) / NOMAD (mega-)iteration (end-of-iteration callback).

Run:  python -u THESIS_alg_study_run.py setup            (open target, once)
      python -u THESIS_alg_study_run.py cma|bobyqa|mads
Out:  Preliminary Algorithm Study/<ALG>/ : checkpoint.pkl (fre_optimize_
      nonlinear format + STUDY info), evals.csv (every evaluation), run.json,
      run log
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys, time, json, pickle, re, io
import numpy as np

import THESIS_alg_study_env as env

N_WORKERS = 16
BUDGET = 3200
STALL_EVALS = 320
STALL_TOL = 0.005
STEP0 = 1.0 / 3.0
SEED = 42
PENALTY = 10.0
BLOCK = 16
# NOMAD snaps the initial frame size to a power of ten (measured: 0.2..0.5 -> 1,
# 0.09 -> 0.1), so it works on y = 3x: initial frame 1 in y = 1/3 in x = STEP0
NOMAD_SCALE = 1.0 / STEP0
ALG_DIR = {'cma': 'CMA-ES', 'bobyqa': 'BOBYQA', 'mads': 'MADS'}
SETUP = os.path.join(env.STUDY_DIR, 'setup.pkl')


# ---------------------------------------------------------------------------
# setup: open target + match (shared by the three runs)
# ---------------------------------------------------------------------------
def make_setup():
    onl = env.apply()
    import fre_solver as fs
    from fre_mesh_coarse import build_finger, build_wall_thickness, wall_eccentricity
    os.makedirs(env.STUDY_DIR, exist_ok=True)
    P = onl.P
    m_open = build_finger(P, enclosed=False); onl._clamp_full_base(m_open)
    t_open, _ = build_wall_thickness(m_open, P, onl.T_CONTACT_THICK, onl.T_BOTTOM_THICK, onl.T_RIB_THICK)
    t0 = time.time()
    ro = fs.solve_nonlinear(m_open, P, t_open, stroke_mm=onl.STROKE_MM, driven_y_frac=onl.DRIVEN_Y_FRAC,
                            load_fracs=onl.LOAD_FRACS, n_sub=onl.N_SUB, max_newton=onl.MAX_NEWTON,
                            tol=onl.NEWTON_TOL, verbose=True, k_drive=1e4,
                            eccentricity=wall_eccentricity(m_open, t_open), **onl._bc_kwargs())
    t_open_s = time.time() - t0
    m_enc = build_finger(P, enclosed=True); onl._clamp_full_base(m_enc)
    des = onl.SideDesign(m_enc, P)
    mt = onl.build_match(m_open, m_enc, ro)
    x0 = np.zeros(des.nz)
    nodes, th = des.apply(x0)
    t0 = time.time()
    re0 = onl._solve_design(m_enc, nodes, th, onl._bc_kwargs())
    t_flat_s = time.time() - t0
    r0 = onl.match_residual(mt, m_enc, nodes, re0)
    S = dict(P=P, BC=onl._bc_kwargs(), res_open=ro, match_enc=mt['match_enc'], w=mt['w'],
             targets=mt['targets'], scale=mt['scale'], rows=mt['rows'], region=mt['region'],
             r0=r0, x0=x0, nz=des.nz, lo=np.array(des.bounds())[:, 0], hi=np.array(des.bounds())[:, 1],
             MATCH=onl._match_config(), CTRL=onl._ctrl_config(), Z_LIMITS=onl._z_limits(),
             WALLS=onl._walls(), BASE_CAP=onl.BASE_CAP, STROKE_MM=onl.STROKE_MM,
             SOLVE_MAX_WALL_S=onl.SOLVE_MAX_WALL_S, n_nodes=(m_open.n_nodes, m_enc.n_nodes),
             t_open_s=t_open_s, t_flat_s=t_flat_s)
    pickle.dump(S, open(SETUP, 'wb'))
    print(f"setup: open solve {t_open_s:.1f}s, flat enclosed {t_flat_s:.1f}s, baseline (flat) residual "
          f"{r0*100:.3f}%, {des.nz} variables, {len(mt['rows'])} match points "
          + ", ".join(f"{g}={mt['region'].count(g)}" for g in ('bottom', 'mid', 'upper', 'tip')))
    onl.SAVE_DIR = env.STUDY_DIR
    onl.show_mesh(m_open, "OPEN FRE finger (coarse study model)", os.path.join(env.STUDY_DIR, "fig1_open_mesh.png"))
    onl.show_mesh(m_enc, "ENCLOSED FRE finger (coarse study model)", os.path.join(env.STUDY_DIR, "fig1_enclosed_mesh.png"))


# ---------------------------------------------------------------------------
# evaluation (worker processes, or the main process for BOBYQA)
# ---------------------------------------------------------------------------
_WK = {}


def _init():
    onl = env.apply()
    from fre_mesh_coarse import build_finger
    S = pickle.load(open(SETUP, 'rb'))
    onl.P = S['P']
    m_enc = build_finger(S['P'], enclosed=True); onl._clamp_full_base(m_enc)
    _WK.update(onl=onl, S=S, m_enc=m_enc, des=onl.SideDesign(m_enc, S['P']))


def _eval(x):
    k = _WK; onl, S = k['onl'], k['S']
    t0 = time.time()
    nodes, th = k['des'].apply(np.asarray(x, dtype=float))
    res = onl._solve_design(k['m_enc'], nodes, th, S['BC'], None)
    r = None if res is None else float(onl._weighted_residual(
        k['m_enc'], nodes, res, S['match_enc'], S['w'], S['targets'], S['scale']))
    return r, time.time() - t0


class StopRun(Exception):
    pass


class Evaluator:
    """Evaluates designs (in parallel when given a pool), logs every
    evaluation, tracks the best and the common convergence rule."""

    def __init__(self, out, pool=None):
        self.pool = pool
        self.X, self.f, self.ok, self.t, self.solve_s, self.it = [], [], [], [], [], []
        self.best, self.best_x, self.best_hist = np.inf, None, []
        self.iter = 0
        self.rounds = 0                       # parallel rounds (wall-time units)
        self.stopped = None
        self.t0 = time.time()
        self.csv = open(os.path.join(out, 'evals.csv'), 'w', buffering=1)
        self.csv.write('eval,t_s,residual,ok,solve_s,iteration,best\n')

    def batch(self, X):
        X = [np.asarray(x, dtype=float) for x in X]
        if self.pool is not None and len(X) > 1:
            outs = self.pool.map(_eval, X, chunksize=1)
            self.rounds += -(-len(X) // N_WORKERS)
        else:
            outs = [_eval(x) for x in X]
            self.rounds += len(X)
        t = time.time() - self.t0
        fs = []
        for x, (r, st) in zip(X, outs):
            ok = r is not None
            fv = r if ok else PENALTY
            if ok and r < self.best:
                self.best, self.best_x = r, x.copy()
                print(f"      eval {len(self.f)+1:4d}: new best {r*100:.3f}%  (t={t:.0f}s)", flush=True)
            self.X.append(x); self.f.append(fv); self.ok.append(ok); self.t.append(t)
            self.solve_s.append(st); self.it.append(self.iter); self.best_hist.append(self.best)
            self.csv.write(f"{len(self.f)},{t:.2f},{fv:.8g},{int(ok)},{st:.2f},{self.iter},{self.best:.8g}\n")
            fs.append(fv)
        return fs

    def check_stop(self):
        n = len(self.best_hist)
        if self.stopped:
            return True
        if n >= BUDGET:
            self.stopped = f'budget ({BUDGET} evaluations)'
        elif n > STALL_EVALS and self.best_hist[-1] > self.best_hist[-1 - STALL_EVALS] * (1 - STALL_TOL):
            self.stopped = (f'converged: best improved < {STALL_TOL*100:.1f}% over the last {STALL_EVALS} '
                            f'evaluations ({self.best_hist[-1-STALL_EVALS]*100:.3f}% -> {self.best_hist[-1]*100:.3f}%)')
        return self.stopped is not None


def _pool():
    import multiprocessing as mp
    return mp.get_context('spawn').Pool(N_WORKERS, initializer=_init)


# ---------------------------------------------------------------------------
# drivers
# ---------------------------------------------------------------------------
def run_cma(S, ev, history):
    import cma
    opts = {'bounds': [S['lo'].tolist(), S['hi'].tolist()], 'maxfevals': BUDGET, 'seed': SEED, 'verbose': -3}
    es = cma.CMAEvolutionStrategy(S['x0'].tolist(), STEP0, opts)
    print(f"      CMA-ES popsize {es.popsize}, sigma0 {STEP0:.4f}", flush=True)
    native = None
    while True:
        ev.iter += 1
        sols = es.ask()
        fs = ev.batch(sols)
        es.tell(sols, fs)
        _hist_append(history, ev)
        print(f"      gen {ev.iter:4d}: pop best {min(fs)*100:.3f}%  best {ev.best*100:.3f}%  "
              f"evals {len(ev.f)}  t={ev.t[-1]:.0f}s", flush=True)
        if ev.check_stop():
            break
        if es.stop():
            native = f"CMA-ES own stop: {dict(es.stop())}"
            break
    return dict(native_stop=native, popsize=es.popsize)


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def run_bobyqa(S, ev, history):
    import pybobyqa
    progress = io.StringIO()

    def f(x):
        if ev.check_stop():
            raise StopRun()
        return ev.batch([x])[0]

    native = None
    old = sys.stdout
    sys.stdout = _Tee(old, progress)
    try:
        soln = pybobyqa.solve(f, S['x0'].copy(), bounds=(S['lo'], S['hi']), rhobeg=STEP0, maxfun=BUDGET,
                              print_progress=True)
        native = f"Py-BOBYQA own stop: {soln.msg}"
    except StopRun:
        pass
    finally:
        sys.stdout = old
    # iterations from the progress table: "Run Iter Obj Grad Delta rho Evals"
    its = []
    for line in progress.getvalue().splitlines():
        m = re.match(r'\s*(\d+)\s+(\d+)\s+\S+\s+\S+\s+\S+\s+\S+\s+(\d+)\s*$', line)
        if m:
            its.append((int(m.group(2)), int(m.group(3))))
    # tag evaluations with their iteration; history per iteration
    n_init = 2 * S['nz'] + 1
    it_of_eval = np.zeros(len(ev.f), dtype=int)
    prev = 0
    for k, nf in its:
        it_of_eval[prev:nf] = k
        prev = max(prev, nf)
    it_of_eval[prev:] = (its[-1][0] + 1) if its else 0
    it_of_eval[:min(n_init, len(ev.f))] = 0             # initial interpolation set
    ev.it = it_of_eval.tolist()
    bh = np.array(ev.best_hist)
    best_x_at = _best_x_series(ev)
    history['it'].append(0); history['res'].append(float(bh[min(n_init, len(bh)) - 1]))
    history['x'].append(best_x_at[min(n_init, len(bh)) - 1]); history['evals'].append(min(n_init, len(bh)))
    history['t'].append(ev.t[min(n_init, len(bh)) - 1])
    for k, nf in its:
        if nf < 1 or nf > len(bh):
            continue
        history['it'].append(k); history['res'].append(float(bh[nf - 1])); history['x'].append(best_x_at[nf - 1])
        history['evals'].append(nf); history['t'].append(ev.t[nf - 1])
    if history['evals'][-1] < len(bh):                   # evaluations after the last printed iteration
        history['it'].append(history['it'][-1] + 1); history['res'].append(float(bh[-1]))
        history['x'].append(best_x_at[-1]); history['evals'].append(len(bh)); history['t'].append(ev.t[-1])
    ev.iter = int(history['it'][-1])
    return dict(native_stop=native, npt=n_init, progress_rows=len(its))


def run_mads(S, ev, history):
    import PyNomad
    stop_flag = [False]

    def cb(*a):
        if stop_flag[0]:
            return None
        _hist_append(history, ev)            # end of iteration ev.iter
        ev.iter += 1
        if ev.iter % 5 == 0:
            print(f"      iter {ev.iter:4d}: best {ev.best*100:.3f}%  evals {len(ev.f)}  t={ev.t[-1] if ev.t else 0:.0f}s",
                  flush=True)
        return None

    def bb(block):
        n = block.size()
        if stop_flag[0] or ev.check_stop():
            stop_flag[0] = True
            return [0] * n                       # fast-forward NOMAD to its MAX_BB_EVAL
        pts = [block.get_x(i) for i in range(n)]
        X = [[p.get_coord(j) / NOMAD_SCALE for j in range(p.size())] for p in pts]
        room = BUDGET - len(ev.f)
        X, pts_eval = X[:room], pts[:room]
        fs = ev.batch(X)
        out = []
        for p, fv in zip(pts_eval, fs):
            p.setBBO(str(repr(float(fv))).encode('UTF-8')); out.append(1)
        out += [0] * (n - len(pts_eval))
        return out

    PyNomad.setCustomMegaIterEndCallback(cb)
    params = [f"DIMENSION {S['nz']}", "BB_OUTPUT_TYPE OBJ", f"MAX_BB_EVAL {BUDGET}", f"BB_MAX_BLOCK_SIZE {BLOCK}",
              "DIRECTION_TYPE ORTHO 2N", "EVAL_QUEUE_SORT DIR_LAST_SUCCESS", "INITIAL_FRAME_SIZE * 1.0",
              "DISPLAY_DEGREE 1", f"SEED {SEED}"]
    print("      NOMAD params: " + "; ".join(params) + f"  (variables scaled x{NOMAD_SCALE:g})", flush=True)
    ev.iter = 1                                  # evaluations are tagged with the running iteration
    r = PyNomad.optimize(bb, (S['x0'] * NOMAD_SCALE).tolist(), (S['lo'] * NOMAD_SCALE).tolist(),
                         (S['hi'] * NOMAD_SCALE).tolist(), params)
    if not history['evals'] or history['evals'][-1] < len(ev.f):
        _hist_append(history, ev)                # the interrupted last iteration
    else:
        ev.iter -= 1                             # = completed iterations
    native = None if stop_flag[0] else f"NOMAD own stop: {r.get('stop_reason')}"
    return dict(native_stop=native, nomad_params=params, nomad_stop_reason=r.get('stop_reason'))


def _hist_append(history, ev):
    history['it'].append(ev.iter); history['res'].append(float(ev.best))
    history['x'].append(None if ev.best_x is None else ev.best_x.copy())
    history['evals'].append(len(ev.f)); history['t'].append(ev.t[-1] if ev.t else 0.0)


def _best_x_series(ev):
    out, bx, bf = [], None, np.inf
    for x, fv, ok in zip(ev.X, ev.f, ev.ok):
        if ok and fv < bf:
            bf, bx = fv, x
        out.append(None if bx is None else bx.copy())
    return out


# ---------------------------------------------------------------------------
def main():
    which = sys.argv[1].lower()
    if which == 'setup':
        make_setup(); return
    assert which in ALG_DIR, which
    _init()
    onl, S = _WK['onl'], _WK['S']
    out = os.path.join(env.STUDY_DIR, ALG_DIR[which])
    os.makedirs(out, exist_ok=True)
    print("=" * 76)
    print(f" PRELIMINARY ALGORITHM STUDY -- {ALG_DIR[which]}")
    print(f" coarse model: {S['n_nodes']} nodes (open, enclosed), {S['nz']} variables, rod R {S['BC']['surface_radius']}mm, "
          f"stroke {S['STROKE_MM']}mm; baseline (flat) {S['r0']*100:.3f}%")
    print(f" budget {BUDGET}, stop rule {STALL_TOL*100:.1f}% / {STALL_EVALS} evals, step0 {STEP0:.4f}, "
          f"workers {N_WORKERS if which != 'bobyqa' else 1}, solve cap {S['SOLVE_MAX_WALL_S']}s")
    print("=" * 76, flush=True)
    pool = _pool() if which in ('cma', 'mads') else None
    if pool is not None:
        r0_par = pool.apply(_eval, (S['x0'],))[0]
        assert r0_par is not None and abs(r0_par - S['r0']) < 1e-9, (r0_par, S['r0'])
        print(f"      worker check: flat residual {r0_par*100:.6f}% (setup {S['r0']*100:.6f}%)", flush=True)
    ev = Evaluator(out, pool)
    history = dict(it=[], res=[], x=[], evals=[], t=[])
    t_start = time.time()
    try:
        info = dict(cma=run_cma, bobyqa=run_bobyqa, mads=run_mads)[which](S, ev, history)
    finally:
        if pool is not None:
            pool.close(); pool.join()
    wall = time.time() - t_start
    stop = ev.stopped or info.get('native_stop') or 'unknown'
    print(f"\n      {ALG_DIR[which]} finished: {stop}\n      best {ev.best*100:.3f}% after {len(ev.f)} evaluations, "
          f"{ev.iter} iterations, {wall:.0f}s", flush=True)

    # ---- final solve of the best design + checkpoint (production format) ----
    from fre_mesh_coarse import wall_eccentricity
    m_enc = _WK['m_enc']; des = _WK['des']
    nodes, th = des.apply(ev.best_x)
    res_opt = onl.solve_nonlinear(m_enc, S['P'], th, stroke_mm=onl.STROKE_MM, driven_y_frac=onl.DRIVEN_Y_FRAC,
                                  load_fracs=onl.LOAD_FRACS, n_sub=onl.N_SUB, max_newton=onl.MAX_NEWTON,
                                  tol=onl.NEWTON_TOL, verbose=False, node_override=nodes, k_drive=1e4,
                                  eccentricity=wall_eccentricity(m_enc, th), **S['BC'])
    r_chk = onl._weighted_residual(m_enc, nodes, res_opt, S['match_enc'], S['w'], S['targets'], S['scale'])
    print(f"      final re-solve residual {r_chk*100:.4f}% (search {ev.best*100:.4f}%)", flush=True)
    solve_s = np.array(ev.solve_s)
    run = dict(algorithm=ALG_DIR[which], stop=stop, native_stop=info.get('native_stop'),
               best_residual=ev.best, best_residual_resolve=float(r_chk), baseline=S['r0'],
               evaluations=len(ev.f), iterations=int(ev.iter), failed=int(np.sum(~np.array(ev.ok))),
               wall_s=wall, parallel_rounds=ev.rounds,
               solve_s_mean=float(solve_s.mean()), solve_s_median=float(np.median(solve_s)),
               solve_s_max=float(solve_s.max()), workers=N_WORKERS if which != 'bobyqa' else 1,
               budget=BUDGET, stall=dict(evals=STALL_EVALS, tol=STALL_TOL), step0=STEP0, seed=SEED,
               info={k: v for k, v in info.items() if k != 'native_stop'})
    json.dump(run, open(os.path.join(out, 'run.json'), 'w'), indent=1, default=str)
    np.savez_compressed(os.path.join(out, 'evals.npz'), X=np.array(ev.X), f=np.array(ev.f), ok=np.array(ev.ok),
                        t=np.array(ev.t), solve_s=solve_s, it=np.array(ev.it), best=np.array(ev.best_hist))
    d = dict(P=S['P'], N_CTRL_X=onl.N_CTRL_X, N_CTRL_Y=onl.N_CTRL_Y, x_opt=ev.best_x, res_open=S['res_open'],
             res_opt=res_opt, history=history, r0=S['r0'], r_opt=float(ev.best), BASE_FULLY_CLAMPED=True,
             BC=S['BC'], MATCH=S['MATCH'], Z_LIMITS=S['Z_LIMITS'], CTRL=S['CTRL'], WARM_START=None,
             CMA_START='flat', FAIL_FAST=(onl.SOLVE_FAIL_FAST, S['SOLVE_MAX_WALL_S']), WALLS=S['WALLS'],
             BASE_CAP=S['BASE_CAP'],
             STUDY=dict(name='Preliminary Algorithm Study', algorithm=ALG_DIR[which], stroke_mm=S['STROKE_MM'],
                        rod_radius=S['BC']['surface_radius'], run=run))
    pickle.dump(d, open(os.path.join(out, 'checkpoint.pkl'), 'wb'))
    print(f"      saved {out}", flush=True)


if __name__ == "__main__":
    main()
