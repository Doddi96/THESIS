r"""
Reports for the Preliminary Algorithm Study.

  python -u THESIS_alg_study_report.py [--skip-usual] [--only CMA-ES,BOBYQA,MADS] [--root <study folder>]

1) the usual per-run reports in each algorithm folder (existing scripts,
   unchanged, run through THESIS_alg_study_replay.py; no STL files):
     fig1 (open mesh), fig2 curl match, fig3 surface, fig4 convergence,
     fig5 thickness (onl._report), post_run_report.py (convergence_fre/
     convergence_stiffness/offset_map/final_metrics + fig6/fig7 +
     curl_side_view_1mm.gif), baseline_curl_figures.py
2) the comparison in the study folder: comparison_*.png, comparison.json,
   COMPARISON.md
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, json, pickle, subprocess, time
import numpy as np

import THESIS_alg_study_env as env

ALGS = ['CMA-ES', 'BOBYQA', 'MADS']
COL = {'CMA-ES': '#1f77b4', 'BOBYQA': '#d62728', 'MADS': '#2ca02c'}
REPLAY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'THESIS_alg_study_replay.py')


def _c(a):
    return COL.get(a, 'k')


def usual_reports(folder):
    onl = env.apply()
    import matplotlib
    matplotlib.use("Agg")
    from fre_mesh_coarse import build_finger
    ck = os.path.join(folder, 'checkpoint.pkl')
    d = pickle.load(open(ck, 'rb'))
    onl.use_checkpoint_walls(d)
    P = d['P']; onl.P = P; onl.SAVE_DIR = folder; onl.CHECKPOINT_PATH = ck
    m_open = build_finger(P, enclosed=False); onl._clamp_full_base(m_open)
    m_enc = build_finger(P, enclosed=True); onl._clamp_full_base(m_enc)
    des = onl.design_from_checkpoint(m_enc, P, d)
    nodes, th = des.apply(d['x_opt'])
    m_opt = build_finger(P, enclosed=True); m_opt.nodes = nodes
    mt = onl.build_match(m_open, m_enc, d['res_open'], cfg=d['MATCH'])
    onl.show_mesh(m_open, "OPEN FRE finger (coarse study model)", os.path.join(folder, "fig1_open_mesh.png"))
    onl._report(m_open, m_opt, des, th, d['res_open'], d['res_opt'], mt['targets'], mt['match_open'],
                mt['match_enc'], d['history'], d['r0'], d['r_opt'])
    for script in ('post_run_report.py', 'baseline_curl_figures.py'):
        t0 = time.time()
        p = subprocess.run([sys.executable, '-u', REPLAY, script, ck], capture_output=True, text=True)
        keep = [l for l in p.stdout.splitlines() if not l.strip().startswith(('level', 'newton'))]
        print(f"--- {script} ({time.time()-t0:.0f}s):\n" + "\n".join(keep[-14:]), flush=True)
        if p.returncode:
            print(p.stderr[-3000:], flush=True)


def _load(root, alg):
    f = os.path.join(root, alg)
    if not os.path.exists(os.path.join(f, 'checkpoint.pkl')):
        return None
    d = pickle.load(open(os.path.join(f, 'checkpoint.pkl'), 'rb'))
    e = dict(np.load(os.path.join(f, 'evals.npz'), allow_pickle=True))
    run = json.load(open(os.path.join(f, 'run.json')))
    fin = json.load(open(os.path.join(f, 'final_metrics.json'))) if os.path.exists(os.path.join(f, 'final_metrics.json')) else None
    return dict(d=d, e=e, run=run, fin=fin, folder=f)


def _first_reach(best, t, thr):
    idx = np.where(best <= thr)[0]
    return (int(idx[0]) + 1, float(t[idx[0]])) if len(idx) else (None, None)


def comparison(root, algs):
    onl = env.apply()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from fre_mesh_coarse import build_finger
    R = {a: _load(root, a) for a in algs}
    R = {a: r for a, r in R.items() if r is not None}
    if not R:
        print("no finished runs"); return
    r0 = next(iter(R.values()))['d']['r0']

    # ---- convergence: evaluations / wall time / iterations ------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    for a, r in R.items():
        e = r['e']; n = np.arange(1, len(e['best']) + 1); b = np.array(e['best'], float) * 100
        h = r['d']['history']
        axes[0].plot(n, b, color=_c(a), lw=2, label=f"{a}: {b[-1]:.2f}% ({len(n)} evals)")
        axes[1].plot(np.array(e['t']) / 60, b, color=_c(a), lw=2, label=f"{a}: {r['run']['wall_s']/60:.0f} min")
        axes[2].plot(h['it'], np.array(h['res']) * 100, color=_c(a), lw=2, label=f"{a}: {r['run']['iterations']} iterations")
    for ax, xl in zip(axes, ('evaluations', 'wall time (min)', 'iteration (CMA-ES generation / BOBYQA / MADS iteration)')):
        ax.axhline(r0 * 100, color='gray', ls=':', lw=1, label=f'flat start {r0*100:.1f}%')
        ax.set_yscale('log'); ax.set_xlabel(xl); ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=8)
    axes[0].set_ylabel('best curl-match residual (%)')
    axes[2].set_xscale('symlog', linthresh=10); axes[2].set_xlim(left=0)
    fig.suptitle('Preliminary Algorithm Study: best residual so far (coarse model, 60 variables, same start/bounds/objective)',
                 fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(root, 'comparison_convergence.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)

    # ---- every evaluation (scatter) ------------------------------------------------
    fig, axes = plt.subplots(len(R), 1, figsize=(12, 3.2 * len(R)), sharex=True, squeeze=False)
    for ax, (a, r) in zip(axes[:, 0], R.items()):
        e = r['e']; f = np.array(e['f'], float) * 100; ok = np.array(e['ok'], bool); n = np.arange(1, len(f) + 1)
        ax.scatter(n[ok], f[ok], s=3, color=_c(a), alpha=0.35, label='evaluation')
        if (~ok).any():
            ax.scatter(n[~ok], np.full((~ok).sum(), f[ok].max() if ok.any() else 100), s=12, marker='x', color='k',
                       label=f'failed solve ({(~ok).sum()})')
        ax.plot(n, np.array(e['best'], float) * 100, color='k', lw=1.2, label='best so far')
        ax.set_yscale('log'); ax.set_ylabel('residual (%)'); ax.set_title(a, fontsize=10)
        ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=8, loc='upper right')
    axes[-1, 0].set_xlabel('evaluation')
    fig.tight_layout(); fig.savefig(os.path.join(root, 'comparison_all_evaluations.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)

    # ---- curl overlay + offset maps ------------------------------------------------------
    d0 = next(iter(R.values()))['d']
    P = d0['P']; onl.use_checkpoint_walls(d0); onl.P = P
    m_open = build_finger(P, enclosed=False); m_enc = build_finger(P, enclosed=True)
    onl._clamp_full_base(m_open); onl._clamp_full_base(m_enc)
    cr_o = m_open.node_tags['contact_reduced']; cr_e = m_enc.node_tags['contact_reduced']
    fig, axes = plt.subplots(1, len(onl.LOAD_FRACS), figsize=(3.4 * len(onl.LOAD_FRACS), 8), sharey=True)
    for ax, fr in zip(axes, onl.LOAD_FRACS):
        Uo = d0['res_open'][fr].reshape(-1, 6); do = m_open.nodes + Uo[:, :3]
        ax.plot(m_open.nodes[cr_o, 0], m_open.nodes[cr_o, 1], 'k:', lw=1, label='neutral')
        ax.plot(do[cr_o, 0], do[cr_o, 1], 'k-o', ms=3, lw=2.5, label='OPEN target')
        for a, r in R.items():
            des = onl.design_from_checkpoint(m_enc, P, r['d']); nodes, _ = des.apply(r['d']['x_opt'])
            de = nodes + r['d']['res_opt'][fr].reshape(-1, 6)[:, :3]
            ax.plot(de[cr_e, 0], de[cr_e, 1], '--', color=_c(a), lw=1.6, label=f"{a} ({r['d']['r_opt']*100:.2f}%)")
        ax.set_title(f'{int(fr*100)}% stroke ({fr*onl.STROKE_MM:.1f} mm)'); ax.set_xlabel('x (mm)')
        ax.set_aspect('equal'); ax.grid(alpha=0.3)
        if fr == onl.LOAD_FRACS[0]:
            ax.set_ylabel('y (mm)'); ax.legend(fontsize=8)
    fig.suptitle('Contact-line curl: open target vs the best design of each algorithm', fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(root, 'comparison_curl_match.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(1, len(R), figsize=(4.6 * len(R), 7.5), squeeze=False)
    for ax, (a, r) in zip(axes[0], R.items()):
        des = onl.design_from_checkpoint(m_enc, P, r['d']); nodes, _ = des.apply(r['d']['x_opt'])
        s = np.where(des.is_sideB, 1.0, -1.0); off = s * (nodes[des.side_nodes, 2] - des.base_z[des.side_nodes])
        A = ~des.is_sideB
        cs = ax.tricontourf(des.node_xy[A, 0], des.node_xy[A, 1], off[A], levels=np.linspace(des.z_min, des.z_max, 35),
                            cmap='RdBu_r')
        for k in range(1, P.n_ribs + 1):
            ax.axhline(P.length * k / (P.n_ribs + 1), color='k', lw=0.6, ls='--')
        ax.scatter(des.ctrl_xy[:, 0], des.ctrl_xy[:, 1], s=5, c='k')
        ax.set_aspect('equal'); ax.set_title(f"{a}: {r['d']['r_opt']*100:.2f}%", fontsize=10); ax.set_xlabel('x (mm)')
    axes[0, 0].set_ylabel('y (mm)')
    fig.colorbar(cs, ax=axes[0].tolist(), shrink=0.7, label='outward offset (mm)')
    fig.savefig(os.path.join(root, 'comparison_offset_maps.png'), dpi=130, bbox_inches='tight'); plt.close(fig)

    # ---- table ---------------------------------------------------------------------------
    worst_best = max(r['run']['best_residual'] for r in R.values())
    thresholds = sorted({0.10, 0.05, round(1.1 * worst_best, 4)}, reverse=True)
    rows = {}
    for a, r in R.items():
        e = r['e']; run = r['run']; best = np.array(e['best'], float); t = np.array(e['t'], float)
        q = dict(best_residual_pct=100 * run['best_residual'], evaluations=run['evaluations'],
                 iterations=run['iterations'], evals_per_iteration=run['evaluations'] / max(run['iterations'], 1),
                 wall_min=run['wall_s'] / 60, parallel_rounds=run['parallel_rounds'], workers=run['workers'],
                 solve_s_mean=run['solve_s_mean'], failed=run['failed'], stop=run['stop'],
                 evals_to_best=int(np.argmax(best <= best[-1])) + 1,
                 min_to_best=float(t[int(np.argmax(best <= best[-1]))]) / 60,
                 reach={})
        for thr in thresholds:
            ne, te = _first_reach(best, t, thr)
            q['reach'][f'{thr*100:.2f}%'] = dict(evals=ne, min=None if te is None else te / 60)
        if r['fin']:
            z = r['fin']['per_level']['1.0']
            q.update(tip_rotation_deg=z['tip_rotation_deg'], tip_rotation_open_deg=z['open']['tip_rotation_deg'],
                     wrap_length_mm=z['wrap_length_mm'], wrap_length_open_mm=z['open']['wrap_length_mm'],
                     reversals=z['n_reversals_above_contact'], apex_error_mm=z['apex_mm'])
        rows[a] = q
    json.dump(dict(baseline_pct=100 * r0, thresholds=thresholds, algorithms=rows,
                   settings={a: R[a]['run'] for a in R}), open(os.path.join(root, 'comparison.json'), 'w'),
              indent=1, default=str)

    L = ["# Preliminary Algorithm Study: CMA-ES vs BOBYQA vs MADS", "",
         f"Coarse study model (fre_mesh_coarse: ~3 mm elements, 6 ribs at 9 mm, bulkhead 63 mm, base 30 mm, side sheet "
         f"{P.t_shell} mm), 25 mm rod, {onl.STROKE_MM:g} mm stroke, production objective and limits, 60 variables, "
         f"flat start ({100*r0:.2f}%), initial step 1/3 (2.33 mm), budget 3200 evaluations, common stop rule "
         f"(< 0.5% improvement over 320 evaluations).", "",
         "| | " + " | ".join(R) + " |", "|---|" + "---|" * len(R)]

    def line(label, fn):
        L.append(f"| {label} | " + " | ".join(fn(rows[a]) for a in R) + " |")
    line("best residual", lambda q: f"**{q['best_residual_pct']:.2f}%**")
    line("evaluations", lambda q: f"{q['evaluations']}")
    line("iterations (CMA-ES: generations)", lambda q: f"{q['iterations']}")
    line("evaluations / iteration", lambda q: f"{q['evals_per_iteration']:.1f}")
    line("total run time", lambda q: f"{q['wall_min']:.1f} min")
    line("parallel workers used", lambda q: f"{q['workers']}")
    line("parallel rounds (wall-time units)", lambda q: f"{q['parallel_rounds']}")
    line("mean solve time / evaluation", lambda q: f"{q['solve_s_mean']:.1f} s")
    line("failed solves (penalty 10)", lambda q: f"{q['failed']}")
    line("evaluations to its best", lambda q: f"{q['evals_to_best']}")
    line("time to its best", lambda q: f"{q['min_to_best']:.1f} min")
    for thr in thresholds:
        k = f'{thr*100:.2f}%'
        line(f"first below {k}: evals / min", lambda q, k=k: "not reached" if q['reach'][k]['evals'] is None
             else f"{q['reach'][k]['evals']} / {q['reach'][k]['min']:.1f}")
    if all('tip_rotation_deg' in rows[a] for a in R):
        line("tip rotation at 100% (open)", lambda q: f"{q['tip_rotation_deg']:.1f} ({q['tip_rotation_open_deg']:.1f}) deg")
        line("wrap length at 100% (open)", lambda q: f"{q['wrap_length_mm']:.1f} ({q['wrap_length_open_mm']:.1f}) mm")
        line("reversals above the rod", lambda q: f"{q['reversals']}")
        line("apex error at 100%", lambda q: f"{q['apex_error_mm']:.2f} mm")
    line("stopped by", lambda q: q['stop'].split(':')[0])
    L += ["", "Figures: comparison_convergence.png (vs evaluations / wall time / iterations), "
          "comparison_all_evaluations.png, comparison_curl_match.png, comparison_offset_maps.png; "
          "each algorithm's folder has the usual report figures."]
    open(os.path.join(root, 'COMPARISON.md'), 'w', encoding='utf-8').write("\n".join(L))
    print("\n".join(L))


def main():
    root = os.path.abspath(sys.argv[sys.argv.index('--root') + 1]) if '--root' in sys.argv else env.STUDY_DIR
    algs = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else ALGS
    if '--skip-usual' not in sys.argv:
        for a in algs:
            f = os.path.join(root, a)
            if os.path.exists(os.path.join(f, 'checkpoint.pkl')):
                print(f"\n===== usual reports: {a}", flush=True)
                usual_reports(f)
    comparison(root, algs)


if __name__ == "__main__":
    main()
