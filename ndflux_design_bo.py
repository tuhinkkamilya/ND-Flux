"""
ND-Flux design optimisation with Bayesian optimisation
======================================================


"""

import os
import sys
import glob

os.environ.setdefault('NUMBA_CACHE_DIR', os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '__pycache__', 'ndflux_design_numba'))
import json
import time
import argparse
import pickle
import importlib.util
import warnings
import multiprocessing as mp

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

GEOMETRIES = ['QUU_short', 'QUU_tall']
DRY_RANGE_H = (48.0, 96.0)
COD_ADD_RANGE = (0.0, 150.0)
SMAX_RANGE = (50.0, 500.0)
TESTED_DRY_H = (48.0, 96.0)

CASES = {
    'quu': {'label': 'QUU columns, sewer overflow', 'datasets': None,
            'geometries': ['QUU_short', 'QUU_tall'],
            'flow_files': {'QUU_short': 'MPiRe_output_QUU_short.xlsx',
                           'QUU_tall': 'MPiRe_output_QUU_tall.xlsx'},
            'geom_labels': {'QUU_short': 'Short column', 'QUU_tall': 'Tall column'},
            'baseline_dry': [96.0], 'smax_range': None, 'smax_fixed': False},
    'veljko_high': {'label': "Prodanovic et al. (2026), high-strength wastewater",
                    'datasets': ['1', '2'], 'geometries': ['Veljko_HLR130'],
                    'flow_files': {'Veljko_HLR130': 'MPiRe_output_130.xlsx'},
                    'geom_labels': {'Veljko_HLR130': 'Tested column'},
                    'baseline_dry': [48.0], 'smax_range': None, 'smax_fixed': True},
    'veljko_medium': {'label': "Prodanovic et al. (2026), medium-strength wastewater",
                      'datasets': ['3', '4', '5', '6'], 'geometries': ['Veljko_HLR130'],
                      'flow_files': {'Veljko_HLR130': 'MPiRe_output_130.xlsx'},
                      'geom_labels': {'Veljko_HLR130': 'Tested column'},
                      'baseline_dry': [48.0, 96.0], 'smax_range': None, 'smax_fixed': True},
    'harsha': {'label': "Fowdar et al. (2017), greywater",
               'datasets': ['O1', 'O2', 'O3'], 'geometries': ['Harsha_HLR110'],
               'flow_files': {'Harsha_HLR110': 'MPiRe_output_HLR110.xlsx'},
               'geom_labels': {'Harsha_HLR110': 'Tested column'},
               'baseline_dry': [48.0], 'smax_range': None, 'smax_fixed': True},
}
N_DRAWS = 30
N_INIT = 12
N_ITER = 15
BATCH = 4
N_CONFIRM = 100
OBJECTIVE = 'p10'
SEED = 2026
SPECIES = ['Org_N', 'NH4_N', 'NO2_N', 'NO3_N']
COLS = {'Org_N': 'organic_N', 'NH4_N': 'ammonium_N',
        'NO2_N': 'nitrite_N', 'NO3_N': 'nitrate_N'}
LABEL = {'dry_h': 'Dry period (h)', 'cod_add': 'COD added (mg/L)',
         'smax_nh4': 'NH$_4$ sorption capacity (mg N/kg)'}

M = None
_W = {}


def load_model_module(model_file):
    global M
    if M is not None:
        return M
    spec = importlib.util.spec_from_file_location('ndflux_model', model_file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['ndflux_model'] = mod
    spec.loader.exec_module(mod)
    M = mod
    return M


def base_inflow(m, scenario='average'):
    """Mean QUU inflow of the 'average' (or 'high') events."""
    ev = [v['inflow'] for v in m.QUU_EVENTS.values()
          if v['event_type'] == scenario and v['design'] == 'short']
    if not ev:
        raise ValueError(f"no QUU events of type '{scenario}'")
    return {k: float(np.mean([e[k] for e in ev])) for k in ev[0]}


def case_inflow(m, case):
    """Mean inflow of the events of a non-QUU case."""
    ev = [m.DATASET_CONFIG[d]['inflow'] for d in case['datasets']]
    keys = sorted(set().union(*ev))
    return {k: float(np.mean([e.get(k, 0.0) for e in ev])) for k in keys}


def tested_smax(m, case):
    """Sorption capacity of the tested media (mg N/kg)."""
    return float(m.QUU_NH4_SMAX_MG_KG if case['datasets'] is None else m.SMAX_MG_PER_KG)


def _sz_cod(m, design):
    v = [e['sz_cod'] for e in m.QUU_EVENTS.values() if e['design'] == design]
    return float(np.median(v))


def setup_worker(cfg):
    """Build ND-Flux, the flow data of each geometry and the inflow."""
    m = load_model_module(cfg['model_file'])
    m.ACTIVE_ANOX[:] = np.asarray(cfg['anox'], dtype=float)
    case = CASES[cfg['case']]
    ref = m.DATASET_CONFIG[cfg['exp_dataset']]
    exp = m.read_experimental_data(m.dataset_file(cfg['base_dir'], ref['exp_file']), ref)
    model = m.IntegratedNitrogenModel(experimental_data=exp, dry_duration=96.0)
    flows = {}
    if case['datasets'] is None:
        for g in cfg['geometries']:
            design = g.replace('QUU_', '')
            fcfg = {'geometry': g, 'wet_start': 'inflow',
                    'default_cod': {'saturated': _sz_cod(m, design)}}
            flows[g] = m.load_flow_file(
                m.dataset_file(cfg['base_dir'], case['flow_files'][g]), fcfg)
    else:
        m.activate_geometry(model, None)
        leg = m._LEGACY_GEOMETRY
        for g in cfg['geometries']:
            m.DATASET_GEOMETRY[g] = {
                'zone_bulk_volume_L': dict(leg['zone_bulk_volume_L']),
                'zone_porosity': dict(leg['zone_porosity']),
                'sz_depth_m': float(m.SZ_DEPTH_M),
                'sz_root_depth_m': float(m.SZ_ROOT_DEPTH_M),
                'theta_s': float(leg['theta_s']),
                'sorption': (m.SMAX_MG_PER_KG, m.KADS_L_PER_MG,
                             m.SMAX_ORGN_MG_PER_KG, m.KADS_ORGN_L_PER_MG)}
            fcfg = {'geometry': g}
            if ref.get('wet_start') is not None:
                fcfg['wet_start'] = ref['wet_start']
            flows[g] = m.load_flow_file(
                m.dataset_file(cfg['base_dir'], case['flow_files'][g]), fcfg)
    _W.update({'model': model, 'flows': flows, 'inflow': cfg['inflow'],
               'draws': np.asarray(cfg['draws'], dtype=float),
               'sorp_default': {g: m.DATASET_GEOMETRY[g].get('sorption')
                                for g in cfg['geometries']}})


def _init_worker(cfg):
    warnings.filterwarnings('ignore')
    setup_worker(cfg)


def evaluate_one(task):
    """One design with one posterior draw: TN load removal and outflow EMCs."""
    design, i_draw = task
    m, model = M, _W['model']
    g = design['geometry']
    flow = _W['flows'][g]
    theta = _W['draws'][i_draw]
    inflow = dict(_W['inflow'])
    inflow['COD'] = inflow.get('COD', 0.0) + float(design['cod_add'])
    geo = m.DATASET_GEOMETRY[g]
    sorp0 = _W['sorp_default'][g] or (m.SMAX_MG_PER_KG, m.KADS_L_PER_MG,
                                      m.SMAX_ORGN_MG_PER_KG, m.KADS_ORGN_L_PER_MG)
    geo['sorption'] = (float(design['smax_nh4']),) + tuple(sorp0[1:])
    out = {'ok': False}
    try:
        wps = m.detect_wet_phases_with_natural_transitions(flow, debug=False)
        eq = m.spin_up_to_equilibrium(model, flow, inflow, theta, wps,
                                      float(design['dry_h']),
                                      max_cycles=m.VALIDATION_SPINUP_MAX_CYCLES,
                                      N_tanks=3, verbose=False)
        ic = {'saturated': dict(eq['saturated']), 'unsaturated': dict(eq['unsaturated'])}
        res = m.simulate_wet_phase_tanks_in_series(model, flow, inflow, ic, theta,
                                                   wps[0], 3)
        d = res['results'].sort_values('time_hours')
        t = d['time_hours'].values.astype(float)
        q = np.clip(d['flow_mL_s'].values.astype(float), 0.0, None)
        dt_s = np.diff(t) * 3600.0
        v_out = float(np.sum(0.5 * (q[1:] + q[:-1]) * dt_s)) / 1000.0
        loads = {}
        for sp, col in COLS.items():
            c = d[col].values.astype(float)
            cq = c * q
            loads[sp] = float(np.sum(0.5 * (cq[1:] + cq[:-1]) * dt_s)) / 1000.0
        f = flow.sort_values('time')
        tin = f['time'].values.astype(float)
        qin = np.clip(f['Qin'].values.astype(float), 0.0, None)
        v_in = float(np.sum(0.5 * (qin[1:] + qin[:-1]) * np.diff(tin))) / 1000.0
        load_in = v_in * sum(float(inflow.get(sp, 0.0)) for sp in SPECIES)
        load_out = sum(loads.values())
        out = {'ok': True, 'TN_removal_pct': 100.0 * (1.0 - load_out / load_in),
               'V_in_L': v_in, 'V_out_L': v_out,
               'TN_emc': load_out / v_out if v_out > 0 else np.nan}
        for sp in SPECIES:
            out[f'{sp}_emc'] = loads[sp] / v_out if v_out > 0 else np.nan
    except Exception as exc:
        out['error'] = str(exc)[:200]
    finally:
        geo['sorption'] = _W['sorp_default'][g]
    return out


class Evaluator:
    def __init__(self, cfg, workers, n_draws):
        self.cfg, self.n_draws = cfg, n_draws
        self.pool = None
        if workers > 1:
            self.pool = mp.get_context().Pool(workers, initializer=_init_worker,
                                              initargs=(cfg,))
        else:
            setup_worker(cfg)
        self.n_runs = 0

    def run(self, designs, draw_idx, label=''):
        tasks = [(d, i) for d in designs for i in draw_idx]
        t0 = time.time()
        if self.pool is not None:
            res = []
            for k, r in enumerate(self.pool.imap(evaluate_one, tasks, chunksize=1), 1):
                res.append(r)
                _progress(k, len(tasks), t0, label)
        else:
            res = []
            for k, t in enumerate(tasks, 1):
                res.append(evaluate_one(t))
                _progress(k, len(tasks), t0, label)
        print()
        self.n_runs += len(tasks)
        out, n = [], len(draw_idx)
        for j, d in enumerate(designs):
            out.append(summarise(d, res[j * n:(j + 1) * n]))
        return out

    def close(self):
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()


def _progress(k, n, t0, label):
    el = time.time() - t0
    left = el / k * (n - k)
    bar = '#' * int(28 * k / n)
    sys.stdout.write(f"\r  {label} |{bar:<28}| {k}/{n} | {el / 60:4.1f} min | "
                     f"~{left / 60:4.1f} min left ")
    sys.stdout.flush()


def summarise(design, runs):
    ok = [r for r in runs if r.get('ok') and np.isfinite(r.get('TN_removal_pct', np.nan))]
    rec = dict(design)
    rec['n_ok'] = len(ok)
    rec['n_failed'] = len(runs) - len(ok)
    if len(ok) < max(3, 0.8 * len(runs)):
        rec.update({'TN_mean': np.nan, 'TN_p10': np.nan, 'TN_p90': np.nan})
        return rec
    tn = np.array([r['TN_removal_pct'] for r in ok])
    rec.update({'TN_mean': tn.mean(), 'TN_p10': np.percentile(tn, 10),
                'TN_p90': np.percentile(tn, 90), 'TN_sd': tn.std(ddof=1)})
    for k in ['TN_emc'] + [f'{sp}_emc' for sp in SPECIES] + ['V_out_L']:
        rec[k] = float(np.nanmean([r[k] for r in ok]))
    rec['_draw_TN'] = tn.tolist()
    return rec


def objective(rec, args):
    v = rec.get('TN_p10' if args.objective == 'p10' else 'TN_mean', np.nan)
    if not np.isfinite(v):
        return np.nan
    for sp, lim in (('NH4_N', args.nh4_limit), ('NO3_N', args.no3_limit)):
        if lim is not None and rec.get(f'{sp}_emc', 0.0) > lim:
            v -= 100.0 * (rec[f'{sp}_emc'] - lim) / lim
    return v


def smax_is_fixed():
    return SMAX_RANGE[1] <= SMAX_RANGE[0]


def encode(d, geoms):
    u_s = 0.0 if smax_is_fixed() else ((np.log(d['smax_nh4']) - np.log(SMAX_RANGE[0]))
                                      / (np.log(SMAX_RANGE[1]) - np.log(SMAX_RANGE[0])))
    x = [(d['dry_h'] - DRY_RANGE_H[0]) / (DRY_RANGE_H[1] - DRY_RANGE_H[0]),
         (d['cod_add'] - COD_ADD_RANGE[0]) / (COD_ADD_RANGE[1] - COD_ADD_RANGE[0]),
         u_s]
    return np.array(x + [1.0 if d['geometry'] == g else 0.0 for g in geoms])


def decode(u, g):
    u = np.clip(u, 0.0, 1.0)
    return {'geometry': g,
            'dry_h': float(DRY_RANGE_H[0] + u[0] * (DRY_RANGE_H[1] - DRY_RANGE_H[0])),
            'cod_add': float(COD_ADD_RANGE[0] + u[1] * (COD_ADD_RANGE[1] - COD_ADD_RANGE[0])),
            'smax_nh4': float(SMAX_RANGE[0]) if smax_is_fixed() else
                        float(np.exp(np.log(SMAX_RANGE[0]) + u[2]
                                     * (np.log(SMAX_RANGE[1]) - np.log(SMAX_RANGE[0]))))}


def fit_gp(X, y, seed, optimise=True, kernel=None):
    if kernel is None:
        kernel = (ConstantKernel(1.0, (1e-2, 1e2))
                  * Matern(length_scale=np.ones(X.shape[1]), length_scale_bounds=(0.05, 20.0), nu=2.5)
                  + WhiteKernel(1e-2, (1e-6, 1.0)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                  n_restarts_optimizer=5 if optimise else 0,
                                  optimizer='fmin_l_bfgs_b' if optimise else None,
                                  random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gp.fit(X, y)
    return gp


def expected_improvement(gp, X, best, xi=0.01):
    mu, sd = gp.predict(np.atleast_2d(X), return_std=True)
    sd = np.maximum(sd, 1e-9)
    imp = mu - best - xi
    z = imp / sd
    return imp * norm.cdf(z) + sd * norm.pdf(z)


def propose_batch(X, y, geoms, batch, rng):
    """Batch of designs by expected improvement with the 'constant liar'."""
    gp = fit_gp(X, y, int(rng.integers(1e9)))
    Xb, yb = X.copy(), y.copy()
    out = []
    for _ in range(batch):
        best = float(np.max(yb))
        cand = []
        for gi, g in enumerate(geoms):
            onehot = np.eye(len(geoms))[gi]
            U = rng.random((3000, 3))
            if smax_is_fixed():
                U[:, 2] = 0.0
            Xc = np.hstack([U, np.tile(onehot, (len(U), 1))])
            ei = expected_improvement(gp, Xc, best)
            for j in np.argsort(ei)[-3:]:
                fun = lambda u: -expected_improvement(gp, np.r_[u, onehot], best)[0]
                bnds = [(0, 1), (0, 1), (0, 0) if smax_is_fixed() else (0, 1)]
                r = minimize(fun, U[j], bounds=bnds, method='L-BFGS-B')
                cand.append((-r.fun, np.r_[np.clip(r.x, 0, 1), onehot], g))
        cand.sort(key=lambda c: -c[0])
        for ei_val, x, g in cand:
            if np.min(np.linalg.norm(Xb - x, axis=1)) > 0.02:
                break
        out.append(decode(x[:3], g))
        mu = float(gp.predict(x[None, :])[0])
        Xb = np.vstack([Xb, x])
        yb = np.r_[yb, mu]
        gp = fit_gp(Xb, yb, 0, optimise=False, kernel=gp.kernel_)
    return out, gp


def latin_hypercube(n, geoms, rng):
    u = (rng.permuted(np.tile(np.arange(n), (3, 1)), axis=1).T + rng.random((n, 3))) / n
    if smax_is_fixed():
        u[:, 2] = 0.0
    return [decode(u[i], geoms[i % len(geoms)]) for i in range(n)]


def _keep_earlier_run(m, out_dir):
    """Rename an earlier run in out_dir made with another sorption setting."""
    old_json = os.path.join(out_dir, 'best_design.json')
    if not os.path.isfile(m._long_path(old_json)):
        return
    try:
        with open(m._long_path(old_json), encoding='utf-8') as fh:
            old = json.load(fh).get('smax_range')
    except (OSError, ValueError):
        return
    if old is not None and np.allclose(old, SMAX_RANGE):
        return
    k, new = 1, out_dir + ' sorption searched'
    while os.path.exists(m._long_path(new)):
        k += 1
        new = f"{out_dir} sorption searched {k}"
    try:
        os.rename(m._long_path(out_dir), m._long_path(new))
    except OSError as err:
        import shutil
        print(f"  Could not rename the earlier run folder ({err}); copying it instead")
        shutil.copytree(m._long_path(out_dir), m._long_path(new))
    print(f"  Earlier run with sorption range {old} kept as: {os.path.basename(new)}")


def main(argv=None):
    global DRY_RANGE_H, SMAX_RANGE
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_dir', help='run folder with calibration_checkpoint.pkl')
    ap.add_argument('--case', choices=list(CASES), default='quu',
                    help='data set to optimise (default: quu)')
    ap.add_argument('--smax-range', type=float, nargs=2, default=None,
                    metavar=('MIN', 'MAX'),
                    help='NH4 sorption capacity range in mg N/kg (default: per case)')
    ap.add_argument('--smax-fixed', type=float, nargs='?', const=-1.0, default=None,
                    metavar='MG_N_KG',
                    help='hold the NH4 sorption capacity fixed (no value: the tested '
                         'media; default for the sand columns)')
    ap.add_argument('--search-smax', action='store_true',
                    help='search the sorption capacity even for a sand case')
    ap.add_argument('--model-file', default=None)
    ap.add_argument('--draws', type=int, default=N_DRAWS)
    ap.add_argument('--init', type=int, default=N_INIT)
    ap.add_argument('--iterations', type=int, default=N_ITER)
    ap.add_argument('--batch', type=int, default=BATCH)
    ap.add_argument('--confirm-draws', type=int, default=N_CONFIRM)
    ap.add_argument('--objective', choices=['p10', 'mean'], default=OBJECTIVE)
    ap.add_argument('--inflow', choices=['average', 'high'], default='average',
                    help="QUU only: mean of the 'average' or 'high' events")
    ap.add_argument('--nh4-limit', type=float, default=None, help='mg N/L outflow EMC')
    ap.add_argument('--no3-limit', type=float, default=None, help='mg N/L outflow EMC')
    ap.add_argument('--no-random-baseline', action='store_true',
                    help='skip the random-search comparison (saves about half the time)')
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--dry-range', type=float, nargs=2, default=list(DRY_RANGE_H),
                    metavar=('MIN_H', 'MAX_H'),
                    help='dry-period search range in hours (default: tested range 48 96)')
    args = ap.parse_args(argv)
    DRY_RANGE_H = (float(args.dry_range[0]), float(args.dry_range[1]))

    here = os.path.dirname(os.path.abspath(__file__))
    model_file = args.model_file
    if model_file is None:
        cands = sorted(glob.glob(os.path.join(here, 'Nitrification_Denitrification*.py')),
                       key=os.path.getmtime)
        if not cands:
            sys.exit('ND-Flux script not found next to this file; give --model-file')
        model_file = cands[-1]
    m = load_model_module(model_file)
    base_dir = os.path.dirname(os.path.abspath(model_file))
    ck_path = os.path.join(args.run_dir, 'calibration_checkpoint.pkl')
    with open(m._long_path(ck_path), 'rb') as fh:
        ck = pickle.load(fh)
    P = np.asarray(ck['results']['parameter_estimates'], dtype=float)
    anox = ck.get('anox') or ([0.0, m.USZ_ANOXIC_FRACTION] + [0.0] * m.ANOX_N_WEIGHTS)
    rng = np.random.default_rng(SEED)
    n_conf = min(args.confirm_draws, len(P))
    draws_all = P[np.sort(rng.choice(len(P), n_conf, replace=False))]
    draw_idx = list(range(min(args.draws, n_conf)))
    case = CASES[args.case]
    geoms = list(case['geometries'])
    smax0 = tested_smax(m, case)
    if args.smax_fixed is not None:
        fixed_val = smax0 if args.smax_fixed < 0 else float(args.smax_fixed)
    elif case.get('smax_fixed') and not args.search_smax and args.smax_range is None:
        fixed_val = smax0
    else:
        fixed_val = None
    if fixed_val is not None:
        SMAX_RANGE = (fixed_val, fixed_val)
    elif args.smax_range is not None:
        SMAX_RANGE = (float(args.smax_range[0]), float(args.smax_range[1]))
    else:
        SMAX_RANGE = tuple(case['smax_range'] or (0.5 * smax0, 5.0 * smax0))
    if case['datasets'] is None:
        inflow, exp_ds = base_inflow(m, args.inflow), 'Q11S'
        inflow_note = f"QUU mean '{args.inflow}' event"
    else:
        inflow, exp_ds = case_inflow(m, case), case['datasets'][0]
        inflow_note = 'mean of events ' + ', '.join(case['datasets'])
    cfg = {'model_file': model_file, 'base_dir': base_dir, 'anox': list(anox),
           'case': args.case, 'exp_dataset': exp_ds, 'geometries': geoms,
           'inflow': inflow, 'draws': draws_all.tolist()}
    workers = args.workers or max(1, int(m.physical_cpu_cores() or 1))
    out_dir = os.path.join(args.run_dir, f"Design_Optimisation_{args.case}_"
                                         f"{DRY_RANGE_H[0]:.0f}-{DRY_RANGE_H[1]:.0f}h")
    _keep_earlier_run(m, out_dir)
    os.makedirs(m._long_path(out_dir), exist_ok=True)

    print("=" * 80)
    print("ND-FLUX DESIGN OPTIMISATION (Bayesian optimisation, GP surrogate)")
    print("=" * 80)
    print(f"  Checkpoint: {ck_path}  ({len(P)} posterior draws)")
    print(f"  Anoxic closure: {'ANN' if anox[0] > 0.5 else f'constant {anox[1]:.2f}'}")
    print(f"  Case: {case['label']}")
    print(f"  Geometries: {geoms}; inflow: {inflow_note}")
    if smax_is_fixed():
        print(f"  Sorption capacity held at {SMAX_RANGE[0]:g} mg N/kg (tested media {smax0:g})")
    else:
        print(f"  Sorption capacity searched: {SMAX_RANGE[0]:g}-{SMAX_RANGE[1]:g} mg N/kg "
              f"(tested media {smax0:g})")
    print(f"  Dry-period range searched: {DRY_RANGE_H[0]:.0f}-{DRY_RANGE_H[1]:.0f} h")
    print(f"  {len(draw_idx)} draws per design, objective = {args.objective} of TN "
          f"load removal; {workers} worker(s)")

    ev = Evaluator(cfg, workers, len(draw_idx))
    hist = []
    t_start = time.time()
    try:
        base = [{'geometry': g, 'dry_h': float(d), 'cod_add': 0.0, 'smax_nh4': smax0}
                for g in geoms for d in case['baseline_dry']]
        base_names = [f"{case['geom_labels'][g]}, tested ({d:.0f} h)"
                      for g in geoms for d in case['baseline_dry']]
        for r in ev.run(base, draw_idx, 'baseline designs'):
            r.update(method='baseline', round=0)
            hist.append(r)
        for r in ev.run(latin_hypercube(args.init, geoms, rng), draw_idx, 'initial designs'):
            r.update(method='BO', round=0)
            hist.append(r)
        for it in range(1, args.iterations + 1):
            bo = [h for h in hist if h['method'] in ('BO', 'baseline')]
            X = np.array([encode(h, geoms) for h in bo])
            y = np.array([objective(h, args) for h in bo])
            ok = np.isfinite(y)
            if ok.sum() < 3:
                raise RuntimeError('too few successful designs to fit the GP')
            y[~ok] = np.nanmin(y) - 5.0
            batch, gp = propose_batch(X, y, geoms, args.batch, rng)
            for r in ev.run(batch, draw_idx, f'BO round {it}/{args.iterations}'):
                r.update(method='BO', round=it)
                hist.append(r)
            best = max((h for h in hist if np.isfinite(objective(h, args))),
                       key=lambda h: objective(h, args))
            print(f"    best so far: {objective(best, args):.2f}% "
                  f"({best['geometry']}, dry {best['dry_h']:.0f} h, COD +{best['cod_add']:.0f}, "
                  f"Smax {best['smax_nh4']:.0f})")
        if not args.no_random_baseline:
            n_rand = sum(1 for h in hist if h['method'] == 'BO')
            rs = [decode(rng.random(3), geoms[int(rng.integers(len(geoms)))])
                  for _ in range(n_rand)]
            for r in ev.run(rs, draw_idx, 'random-search comparison'):
                r.update(method='random', round=-1)
                hist.append(r)
        best = max((h for h in hist if h['method'] in ('BO', 'baseline')
                    and np.isfinite(objective(h, args))), key=lambda h: objective(h, args))
        best_d = {k: best[k] for k in ('geometry', 'dry_h', 'cod_add', 'smax_nh4')}
        confirm, conf_names = base + [best_d], base_names + ['Best design']
        inside = [h for h in hist if h['method'] in ('BO', 'baseline')
                  and TESTED_DRY_H[0] - 1e-6 <= h['dry_h'] <= TESTED_DRY_H[1] + 1e-6
                  and np.isfinite(objective(h, args))]
        best_in_d = None
        if inside and not (TESTED_DRY_H[0] - 1e-6 <= best_d['dry_h'] <= TESTED_DRY_H[1] + 1e-6):
            b = max(inside, key=lambda h: objective(h, args))
            best_in_d = {k: b[k] for k in ('geometry', 'dry_h', 'cod_add', 'smax_nh4')}
            if not any(all(abs(best_in_d[k] - t[k]) < 1e-9 for k in ('dry_h', 'cod_add', 'smax_nh4'))
                       and best_in_d['geometry'] == t['geometry'] for t in base):
                confirm.append(best_in_d)
                conf_names.append('Best within tested dry periods')
        conf = ev.run(confirm, list(range(n_conf)), 'confirmation runs')
    finally:
        ev.close()

    df = pd.DataFrame([{k: v for k, v in h.items() if not k.startswith('_')} for h in hist])
    df['objective'] = [objective(h, args) for h in hist]
    df.to_csv(os.path.join(out_dir, 'bo_designs.csv'), index=False)
    cf = pd.DataFrame([{k: v for k, v in c.items() if not k.startswith('_')} for c in conf])
    cf['design'] = conf_names
    cf['case'] = args.case
    cf.to_csv(os.path.join(out_dir, 'best_design_confirmation.csv'), index=False)
    rows = []
    for name, c in zip(conf_names, conf):
        for i, v in enumerate(c.get('_draw_TN', [])):
            rows.append({'case': args.case, 'design': name, 'geometry': c['geometry'],
                         'dry_h': c['dry_h'], 'cod_add': c['cod_add'],
                         'smax_nh4': c['smax_nh4'], 'draw': i, 'TN_removal_pct': v})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'confirmation_draws.csv'), index=False)

    _plot_convergence(df, args, out_dir)
    _plot_maps(hist, geoms, args, best_d, out_dir)
    _plot_confirmation(conf, cf['design'].tolist(), out_dir)
    info = {'case': args.case, 'case_label': case['label'],
            'geometries': geoms, 'geom_labels': case['geom_labels'],
            'best_design': best_d, 'best_within_tested': best_in_d or best_d,
            'objective': args.objective,
            'dry_range_h': list(DRY_RANGE_H), 'tested_dry_h': list(TESTED_DRY_H),
            'smax_range': list(SMAX_RANGE), 'smax_fixed': smax_is_fixed(), 'tested_smax': smax0,
            'baseline_designs': base, 'inflow': inflow, 'inflow_note': inflow_note,
            'best_objective_search': objective(best, args),
            'confirmation': cf.drop(columns=[c for c in cf.columns if c.startswith('_')])
                              .to_dict(orient='records'),
            'n_designs': len(hist), 'n_simulations': ev.n_runs,
            'minutes': (time.time() - t_start) / 60.0, 'checkpoint': ck_path,
            'anox_closure': 'ANN' if anox[0] > 0.5 else 'constant'}
    with open(os.path.join(out_dir, 'best_design.json'), 'w', encoding='utf-8') as fh:
        json.dump(info, fh, indent=2, default=float)

    print("\n" + "-" * 80)
    print(cf[['design', 'geometry', 'dry_h', 'cod_add', 'smax_nh4', 'TN_mean', 'TN_p10',
              'TN_p90', 'NH4_N_emc', 'NO3_N_emc']].round(2).to_string(index=False))
    print(f"\n  {len(hist)} designs, {ev.n_runs} ND-Flux simulations, "
          f"{info['minutes']:.0f} min. Outputs in {out_dir}")


def _plot_convergence(df, args, out_dir):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for meth, col in (('BO', 'tab:red'), ('random', '0.4')):
        d = df[df['method'] == meth]
        if d.empty:
            continue
        ax.plot(np.arange(1, len(d) + 1), np.fmax.accumulate(d['objective'].fillna(-np.inf).values),
                color=col, lw=2, label='Bayesian optimisation' if meth == 'BO' else 'Random search')
    for _, r in df[df['method'] == 'baseline'].iterrows():
        ax.axhline(r['objective'], ls=':', color='tab:blue', lw=1)
    ax.set_xlabel('Designs simulated')
    ax.set_ylabel(f"Best TN load removal so far, {args.objective} (%)")
    ax.set_title('Search efficiency (dotted: QUU experiment designs)', fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'fig_bo_convergence.png'), dpi=300)
    plt.close(fig)


def _plot_maps(hist, geoms, args, best_d, out_dir):
    bo = [h for h in hist if h['method'] in ('BO', 'baseline')]
    X = np.array([encode(h, geoms) for h in bo])
    y = np.array([objective(h, args) for h in bo])
    ok = np.isfinite(y)
    gp = fit_gp(X[ok], y[ok], SEED)
    n = 60
    a, b = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    u_s = encode(dict(best_d), geoms)[2]
    fig, axs = plt.subplots(1, len(geoms), figsize=(6 * len(geoms), 4.8), squeeze=False)
    for ax, (gi, g) in zip(axs[0], enumerate(geoms)):
        Xg = np.column_stack([a.ravel(), b.ravel(), np.full(a.size, u_s),
                              np.tile(np.eye(len(geoms))[gi], (a.size, 1))])
        mu = gp.predict(Xg).reshape(a.shape)
        dry = DRY_RANGE_H[0] + a * (DRY_RANGE_H[1] - DRY_RANGE_H[0])
        cod = COD_ADD_RANGE[0] + b * (COD_ADD_RANGE[1] - COD_ADD_RANGE[0])
        cs = ax.contourf(dry, cod, mu, levels=15, cmap='viridis')
        fig.colorbar(cs, ax=ax, label=f'TN load removal, {args.objective} (%)')
        pts = [h for h in bo if h['geometry'] == g]
        ax.scatter([h['dry_h'] for h in pts], [h['cod_add'] for h in pts], s=12,
                   c='w', edgecolors='k', lw=0.5, label='simulated designs')
        if best_d['geometry'] == g:
            ax.scatter(best_d['dry_h'], best_d['cod_add'], marker='*', s=220, c='tab:red',
                       edgecolors='k', label='optimum')
        ax.set_xlabel(LABEL['dry_h'])
        ax.set_ylabel(LABEL['cod_add'])
        ax.set_title(f"{g.replace('_', ' ')} (sorption capacity {best_d['smax_nh4']:.0f} mg N/kg)",
                     fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc='upper right')
    fig.suptitle('GP surrogate of ND-Flux: predicted TN load removal', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(out_dir, 'fig_bo_response_maps.png'), dpi=300)
    plt.close(fig)


def _plot_confirmation(conf, names, out_dir):
    data = [c.get('_draw_TN', []) for c in conf]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.boxplot(data, widths=0.5, showfliers=False)
    for i, d in enumerate(data, 1):
        ax.scatter(np.random.default_rng(i).normal(i, 0.05, len(d)), d, s=6, alpha=0.4)
    ax.set_xticks(range(1, len(names) + 1), names, fontsize=9)
    ax.set_ylabel('TN load removal per event (%)')
    ax.set_title('Across posterior draws: experiment designs vs BO optimum', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'fig_bo_best_vs_experiment.png'), dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
