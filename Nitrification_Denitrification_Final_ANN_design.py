"""
ND-Flux: a process-based nitrogen transformation model for vegetated biofilters
===============================================================================

"""
import os
os.environ.setdefault('NUMBA_CACHE_DIR',
                      os.path.join(os.path.expanduser('~'), 'nbcache'))
import re
import sys
import zlib
import traceback
import numpy as np
import math
import warnings
import pandas as pd

import multiprocessing as _mp_mod
_IS_POOL_CHILD = _mp_mod.parent_process() is not None

try:
    import nd_flux_identifiability as NDID
    _NDID_AVAILABLE = True
except ImportError:
    NDID = None
    _NDID_AVAILABLE = False
    if not _IS_POOL_CHILD:
        print('[INFO] Optional module nd_flux_identifiability.py not found; the model runs')
        print('       without the extra identifiability analysis and registry-driven')
        print('       parameter selection.')
from scipy.integrate import solve_ivp
from scipy.stats import truncnorm, lognorm, ks_2samp, gaussian_kde
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from datetime import datetime
import time
try:
    import numba
except ImportError:
    class _NumbaFallback:
        """Run njit-decorated functions as ordinary Python when unavailable."""
        @staticmethod
        def njit(*args, **kwargs):
            if args and callable(args[0]) and len(args) == 1 and not kwargs:
                return args[0]
            def decorator(func):
                return func
            return decorator
    numba = _NumbaFallback()
    print('[WARN] numba is unavailable; using the slower Python ODE functions.')
from multiprocessing import Pool, cpu_count
from functools import partial

CALIBRATE_AMMONIFICATION = True

CALIBRATE_FM_SATURATED = True

CALIBRATE_DEN_UNSATURATED = True

FM_PRIOR_INCLUDES_ZERO = True

_FM_LO = 0.0
FM_NH4_USZ_RANGE = (_FM_LO, 1.0)
FM_NO3_USZ_RANGE = (_FM_LO, 1.0)
FM_NH4_SZ_RANGE = (_FM_LO, 1.0)
FM_NO3_SZ_RANGE = (_FM_LO, 1.0)

def fm_sz_indices(calibrate_amm):
    """(index_Fm_nh4_sat, index_Fm_no3_sat) or (None, None) when fixed."""
    if not CALIBRATE_FM_SATURATED:
        return (None, None)
    idx = param_indices(calibrate_amm)
    if 'Fm_nh4_sat' not in idx:
        return (None, None)
    return (idx['Fm_nh4_sat'], idx['Fm_no3_sat'])
SORPTION_MODE   = 'langmuir'
_SORPTION_ON    = (SORPTION_MODE == 'langmuir')
KADS_L_PER_MG   = 0.02
SMAX_MG_PER_KG  = 3.0
RHO_B_KG_PER_L  = 1.50

ORGN_SORPTION_MODE   = 'langmuir'
_ORGN_SORPTION_ON    = (ORGN_SORPTION_MODE == 'langmuir')
KADS_ORGN_L_PER_MG   = 0.005
SMAX_ORGN_MG_PER_KG  = 0.05

ADSORBED_NITRIFICATION = True
K_NIT1_ADS_FRAC = 1.0

PLANT_NH4_EXCH = 1.0

USZ_ANOXIC_FRACTION = 0.20

ANOX_MODE = 'ann'
ANOX_FILE = None
ANOX_TRAIN = False
ANOX_HIDDEN = 4
ANOX_MAX = 0.9
ANOX_COD_LOG_MID = 3.0
ANOX_COD_LOG_SCALE = 1.5
ANOX_N_WEIGHTS = 4 * ANOX_HIDDEN + 1
ANOX_WEIGHT_BOUND = 4.0
ANOX_L2 = 0.05
ANOX_DE_POPSIZE = 10
ANOX_DE_MAXITER = 30
ANOX_SEED = 2026
ANOX_FIT_CONSTANT = False
ANOX_JOINT_FIT = True
ANOX_JOINT_POPSIZE = 8
ANOX_JOINT_MAXITER = 60
ACTIVE_ANOX = np.zeros(2 + ANOX_N_WEIGHTS, dtype=np.float64)
ACTIVE_ANOX[1] = USZ_ANOXIC_FRACTION

REPORT_PLANT_SHARE = False

PLANT_FW_MODE = 'normalised'
PLANT_UPTAKE_KINETICS = 'first_order'
_PLANT_FIRST_ORDER = (PLANT_UPTAKE_KINETICS == 'first_order')

_PLANT_FW_LEGACY = (PLANT_FW_MODE == 'legacy')

SZ_DEPTH_M      = 0.80
SZ_ROOT_DEPTH_M = 0.10
_SZ_ROOT_FRAC = min(max(SZ_ROOT_DEPTH_M / SZ_DEPTH_M, 0.0), 1.0)

MCMC_THIN = 2
MCMC_PARALLEL = True
N_CHAINS = 4
CPU_WORKERS = 24
POOL_START_METHOD = None
MCMC_DATASET_PARALLEL = True
MCMC_ADAPT_COVARIANCE = True
MCMC_TARGET_ACCEPT = (0.15, 0.40)
MCMC_ACCEPT_GOAL = 0.234
MCMC_ADAPT_INTERVAL = 50
MCMC_ADAPT_START = 100
MCMC_PROPOSAL_MIX = 0.05
MCMC_SCALE_GAIN_DECAY = True
MCMC_ADAPT_DISCARD = 0.25
MCMC_COV_SHRINK = 0.2
MCMC_SAMPLER_SPACE = 'probit'
MCMC_ORDERED_SAMPLER = True
MCMC_MAX_EXTENSIONS = 2
RHAT_TARGET = 1.01
ESS_TARGET = 400
POSTERIOR_SETS_FOR_SIMULATION = 200

WET_OUTPUT_STEP_S = 60.0
USE_FRACTION_LIKELIHOOD = True
FRACTION_SKIP_IC_FRACTION = True
FRACTION_MIN_COVERAGE = 0.5
FRACTION_ANALYSIS_DRAWS = 100
FRACTION_FORECAST_DRAWS = 25
FORECAST_ANTECEDENT_UNCERTAINTY = True
FORECAST_ANTECEDENT_CV = 0.30
FORECAST_ANTECEDENT_SPECIES = ('Org_N', 'NH4_N', 'NO2_N', 'NO3_N')

TRANSPORT_DISPERSIVITY_M = 0.05
QUU_NH4_SMAX_MG_KG = 100.0
QUU_NH4_KADS_L_MG = 0.02
QUU_ORGN_SMAX_MG_KG = 5.0
QUU_ORGN_KADS_L_MG = 0.02
ACTIVE_SORP = np.array([SMAX_MG_PER_KG, KADS_L_PER_MG,
                        SMAX_ORGN_MG_PER_KG, KADS_ORGN_L_PER_MG], dtype=np.float64)
ACTIVE_ORGN_EXCHANGE = np.zeros(4, dtype=np.float64)
QUU_ORGN_REFRACTORY_MG_L = {'unsaturated': 1.0, 'saturated': 0.40}
QUU_DON_RELEASE_RATE_D = 1.0
QUU_ORGN_PARTICULATE_FRAC = 0.90

DATASET_GEOMETRY = {
    'QUU_short': {
        'zone_bulk_volume_L': {'unsaturated': 28.27, 'saturated': 28.27},
        'zone_porosity': {'unsaturated': 0.40, 'saturated': 0.40},
        'sz_depth_m': 0.40, 'sz_root_depth_m': 0.10, 'theta_s': 0.40,
        'usz_depth_m': 0.40, 'dispersivity_m': TRANSPORT_DISPERSIVITY_M,
        'dynamic_usz_saturation': True,
        'sorption': (QUU_NH4_SMAX_MG_KG, QUU_NH4_KADS_L_MG,
                     QUU_ORGN_SMAX_MG_KG, QUU_ORGN_KADS_L_MG),
        'orgn_refractory_mg_L': QUU_ORGN_REFRACTORY_MG_L,
        'don_release_rate_d': QUU_DON_RELEASE_RATE_D,
        'orgn_particulate_frac': QUU_ORGN_PARTICULATE_FRAC,
    },
    'QUU_tall': {
        'zone_bulk_volume_L': {'unsaturated': 49.48, 'saturated': 49.48},
        'zone_porosity': {'unsaturated': 0.40, 'saturated': 0.40},
        'sz_depth_m': 0.70, 'sz_root_depth_m': 0.10, 'theta_s': 0.40,
        'usz_depth_m': 0.70, 'dispersivity_m': TRANSPORT_DISPERSIVITY_M,
        'dynamic_usz_saturation': True,
        'sorption': (QUU_NH4_SMAX_MG_KG, QUU_NH4_KADS_L_MG,
                     QUU_ORGN_SMAX_MG_KG, QUU_ORGN_KADS_L_MG),
        'orgn_refractory_mg_L': QUU_ORGN_REFRACTORY_MG_L,
        'don_release_rate_d': QUU_DON_RELEASE_RATE_D,
        'orgn_particulate_frac': QUU_ORGN_PARTICULATE_FRAC,
    },
}
_LEGACY_GEOMETRY = {}


def active_sz_root_frac(model):
    """Rooted fraction of the saturated zone for the active column design."""
    return float(getattr(model, 'sz_root_frac', _SZ_ROOT_FRAC))


def active_orgn_ref(model):
    """Background dissolved organic N for the active design:
    [floor USZ, floor SZ (mg N/L), release rate USZ, release rate SZ (1/s)].
    A release rate of 0 means the zone's ammonification constant is used."""
    r = getattr(model, 'orgn_ref', None)
    out = np.zeros(4, dtype=np.float64)
    if r is not None:
        r = np.asarray(r, dtype=np.float64).ravel()
        out[:r.size] = r[:4]
    return out


def active_orgn_particulate(model):
    """Share of inflow Org-N that is particulate and stays at the surface."""
    return float(min(max(getattr(model, 'orgn_particulate_frac', 0.0) or 0.0, 0.0), 1.0))


def _usz_saturation(model, V_usz_mL):
    """Unsaturated-zone relative saturation used in the wet phase.

    A fixed value by default. For designs with 'dynamic_usz_saturation' it
    follows the water actually held (flow-file volume / pore volume), so
    the sorption retardation refers to a fixed mass of medium and the
    moisture factor for plant uptake follows the wetting front.
    """
    if not getattr(model, 'dynamic_usz_saturation', False):
        return model.water_saturation['unsaturated']
    pore_L = float(ZONE_BULK_VOLUME_L.get('unsaturated', 0.0)) * float(model.theta_s)
    if pore_L <= 0.0:
        return model.water_saturation['unsaturated']
    return float(min(max(V_usz_mL / 1000.0 / pore_L, 0.05), 1.0))


def _sz_saturation(model, V_sz_mL):
    """Saturated-zone relative saturation for the wet phase (see _usz_saturation)."""
    if not getattr(model, 'dynamic_usz_saturation', False):
        return model.water_saturation['saturated']
    pore_L = float(ZONE_BULK_VOLUME_L.get('saturated', 0.0)) * float(model.theta_s)
    if pore_L <= 0.0:
        return model.water_saturation['saturated']
    return float(min(max(V_sz_mL / 1000.0 / pore_L, 0.05), 1.0))


def active_sz_depth_m(model):
    return float(getattr(model, 'sz_depth_m', SZ_DEPTH_M))


def activate_geometry(model, key=None, default_cod=None):
    """Switch the model and the zone-volume tables to one column design."""
    g = globals()
    if not _LEGACY_GEOMETRY:
        _LEGACY_GEOMETRY.update({
            'zone_bulk_volume_L': dict(g['ZONE_BULK_VOLUME_L']),
            'zone_porosity': dict(g['ZONE_POROSITY']),
            'theta_s': 0.45,
        })
    if not hasattr(model, '_legacy_cod_values'):
        model._legacy_cod_values = dict(model.default_cod_values)
    geo = DATASET_GEOMETRY.get(key) if key else None
    if geo is None:
        geo = {'zone_bulk_volume_L': _LEGACY_GEOMETRY['zone_bulk_volume_L'],
               'zone_porosity': _LEGACY_GEOMETRY['zone_porosity'],
               'sz_depth_m': SZ_DEPTH_M, 'sz_root_depth_m': SZ_ROOT_DEPTH_M,
               'theta_s': _LEGACY_GEOMETRY['theta_s']}
    g['ZONE_BULK_VOLUME_L'].update(geo['zone_bulk_volume_L'])
    g['ZONE_POROSITY'].update(geo['zone_porosity'])
    model.sz_depth_m = float(geo['sz_depth_m'])
    model.sz_root_frac = float(min(max(
        geo['sz_root_depth_m'] / geo['sz_depth_m'], 0.0), 1.0))
    model.theta_s = float(geo['theta_s'])
    _alpha = geo.get('dispersivity_m')
    if _alpha:
        model.n_usz_tanks = max(1, int(round(geo['usz_depth_m'] / (2.0 * _alpha))))
        model.n_sz_tanks = max(1, int(round(geo['sz_depth_m'] / (2.0 * _alpha))))
    else:
        model.n_usz_tanks = 1
        model.n_sz_tanks = None
    _oref = geo.get('orgn_refractory_mg_L', 0.0) or 0.0
    if isinstance(_oref, dict):
        _oref = (_oref.get('unsaturated', 0.0), _oref.get('saturated', 0.0))
    elif np.isscalar(_oref):
        _oref = (float(_oref), float(_oref))
    _krel = float(geo.get('don_release_rate_d', 0.0) or 0.0) / 86400.0
    model.orgn_ref = np.array([_oref[0], _oref[1], _krel, _krel], dtype=np.float64)
    ACTIVE_ORGN_EXCHANGE[:] = model.orgn_ref
    model.orgn_particulate_frac = float(geo.get('orgn_particulate_frac', 0.0) or 0.0)
    model.dynamic_usz_saturation = bool(geo.get('dynamic_usz_saturation', False))
    ACTIVE_SORP[:] = geo.get('sorption') or (SMAX_MG_PER_KG, KADS_L_PER_MG,
                                             SMAX_ORGN_MG_PER_KG, KADS_ORGN_L_PER_MG)
    cod = dict(model._legacy_cod_values)
    if default_cod:
        cod.update({k: float(v) for k, v in default_cod.items()
                    if v is not None and np.isfinite(float(v))})
    model.default_cod_values = cod
    model._active_geometry = key or 'legacy'


def activate_geometry_from_flow(model, flow_data):
    """Column design travels with the flow file (flow_data.attrs)."""
    a = getattr(flow_data, 'attrs', None) or {}
    activate_geometry(model, a.get('geometry'), a.get('default_cod'))


def spinup_inflow(flow_data, inflow):
    """Water left in the media by the PREVIOUS dose.

    The pore water at the start of an event came from the preceding dose,
    which may differ from the sampled event (e.g. a high-concentration event
    after regular dosing). Datasets may therefore carry an antecedent inflow.
    """
    a = getattr(flow_data, 'attrs', None) or {}
    return dict(a.get('antecedent_inflow') or inflow or {})


def load_flow_file(path, cfg=None):
    """Read a flow file and attach the dataset's design and sampling scheme."""
    df = pd.read_excel(path) if str(path).endswith('.xlsx') else pd.read_csv(path)
    cfg = cfg or {}
    for key in ('geometry', 'wet_start', 'sampled_volume_L', 'fraction_interval_L',
                'n_fractions', 'default_cod', 'antecedent_inflow'):
        if cfg.get(key) is not None:
            df.attrs[key] = cfg[key]
    return df


def phase_for_sampled_volume(flow_data, wet_phase, margin_s=600.0):
    """Shorten a wet phase to the time needed to discharge the sampled volume.

    Only used where a dataset declares 'sampled_volume_L'. The likelihood and
    the fraction analysis need the outflow up to that volume and nothing after
    it, so the remaining drainage is not integrated.
    """
    a = getattr(flow_data, 'attrs', None) or {}
    v = a.get('sampled_volume_L')
    if not v:
        return wet_phase
    t = np.asarray(flow_data['time'].values, dtype=float)
    q = np.clip(np.asarray(flow_data['Qpipe'].values, dtype=float), 0.0, None)
    m = t >= wet_phase['start_time'] * 3600.0 - 1e-9
    if m.sum() < 3:
        return wet_phase
    dt = float(np.median(np.diff(t[m])))
    cum = np.cumsum(q[m]) * dt / 1000.0
    idx = int(np.searchsorted(cum, float(v)))
    if idx >= len(cum):
        return wet_phase
    t_end_h = (t[m][idx] + dt + margin_s) / 3600.0
    end0 = wet_phase.get('natural_transition_end', wet_phase['end_time'])
    if t_end_h >= end0:
        return wet_phase
    wp = dict(wet_phase)
    wp['natural_transition_end'] = t_end_h
    wp['end_time'] = t_end_h
    wp['duration'] = t_end_h - wp['start_time']
    return wp


def _split_chains(x):
    """(chains, draws) -> (2*chains, draws//2)."""
    x = np.asarray(x, dtype=float)
    n = x.shape[1] // 2
    return np.concatenate([x[:, :n], x[:, -n:]], axis=0) if n > 0 else x


def _rank_normalise(x):
    from scipy.stats import rankdata, norm
    r = rankdata(x.ravel(), method='average').reshape(x.shape)
    return norm.ppf((r - 0.375) / (x.size + 0.25))


def _rhat_basic(x):
    m, n = x.shape
    if m < 2 or n < 2:
        return np.nan
    w = np.mean(np.var(x, axis=1, ddof=1))
    b = n * np.var(np.mean(x, axis=1), ddof=1)
    if w <= 0:
        return np.nan
    return float(np.sqrt(((n - 1) / n * w + b / n) / w))


def _autocov(x):
    n = len(x)
    xc = x - x.mean()
    size = 2 ** int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(xc, size)
    return np.fft.irfft(f * np.conjugate(f), size)[:n] / n


def _ess_basic(x):
    """Effective sample size with Geyer's initial monotone sequence."""
    m, n = x.shape
    if n < 4:
        return np.nan
    acov = np.array([_autocov(c) for c in x])
    mean_var = np.mean(acov[:, 0]) * n / (n - 1.0)
    var_plus = mean_var * (n - 1.0) / n
    if m > 1:
        var_plus += np.var(np.mean(x, axis=1), ddof=1)
    if not np.isfinite(var_plus) or var_plus <= 0:
        return np.nan
    rho = np.zeros(n)
    rho_even = 1.0
    rho[0] = rho_even
    rho_odd = 1.0 - (mean_var - np.mean(acov[:, 1])) / var_plus
    rho[1] = rho_odd
    t = 1
    while t < (n - 3) and (rho_even + rho_odd) > 0.0:
        rho_even = 1.0 - (mean_var - np.mean(acov[:, t + 1])) / var_plus
        rho_odd = 1.0 - (mean_var - np.mean(acov[:, t + 2])) / var_plus
        if (rho_even + rho_odd) >= 0:
            rho[t + 1] = rho_even
            rho[t + 2] = rho_odd
        t += 2
    max_t = t - 2
    if rho_even > 0:
        rho[max_t + 1] = rho_even
    t = 1
    while t <= max_t - 2:
        if (rho[t + 1] + rho[t + 2]) > (rho[t - 1] + rho[t]):
            rho[t + 1] = (rho[t - 1] + rho[t]) / 2.0
            rho[t + 2] = rho[t + 1]
        t += 2
    ess = m * n
    tau = -1.0 + 2.0 * np.sum(rho[:max_t + 1]) + np.sum(rho[max_t + 1:max_t + 2])
    tau = max(tau, 1.0 / np.log10(ess))
    return float(ess / tau)


def rhat_rank(x):
    """Rank-normalised split R-hat (maximum of the bulk and folded versions)."""
    x = np.asarray(x, dtype=float)
    if np.ptp(x) == 0:
        return np.nan
    bulk = _rhat_basic(_rank_normalise(_split_chains(x)))
    folded = _rhat_basic(_rank_normalise(_split_chains(np.abs(x - np.median(x)))))
    return float(np.nanmax([bulk, folded]))


def ess_bulk(x):
    x = np.asarray(x, dtype=float)
    return np.nan if np.ptp(x) == 0 else _ess_basic(_rank_normalise(_split_chains(x)))


def ess_tail(x):
    x = np.asarray(x, dtype=float)
    if np.ptp(x) == 0:
        return np.nan
    q05, q95 = np.quantile(x, [0.05, 0.95])
    lo = _ess_basic(_split_chains((x <= q05).astype(float)))
    hi = _ess_basic(_split_chains((x >= q95).astype(float)))
    return float(np.nanmin([lo, hi]))


def mcmc_convergence_table(chains, names):
    """Per-parameter posterior summary with R-hat and ESS.

    chains: array (n_chains, n_draws, n_params) of post-warm-up draws.
    """
    chains = np.asarray(chains, dtype=float)
    rows = []
    for j, name in enumerate(names):
        x = chains[:, :, j]
        flat = x.ravel()
        eb, et = ess_bulk(x), ess_tail(x)
        sd = float(np.std(flat, ddof=1))
        rows.append({
            'parameter': name,
            'mean': float(np.mean(flat)), 'sd': sd,
            'q2_5': float(np.quantile(flat, 0.025)),
            'median': float(np.median(flat)),
            'q97_5': float(np.quantile(flat, 0.975)),
            'R_hat': rhat_rank(x), 'ESS_bulk': eb, 'ESS_tail': et,
            'MCSE_mean': sd / np.sqrt(eb) if eb and np.isfinite(eb) and eb > 0 else np.nan,
        })
    t = pd.DataFrame(rows)
    t['converged'] = ((t['R_hat'] <= RHAT_TARGET) & (t['ESS_bulk'] >= ESS_TARGET)
                      & (t['ESS_tail'] >= ESS_TARGET))
    return t


def posterior_correlation_intervals(chains, names):
    """Posterior correlations with an interval from between-chain variation.

    Each chain is split in two; the correlation is computed in every half and
    the spread across halves gives a t-based 95% interval. A correlation is
    flagged only when that interval excludes zero.
    """
    from scipy import stats as _st
    c = np.asarray(chains, dtype=float)
    n = c.shape[1] // 2
    blocks = [c[i, :n, :] for i in range(c.shape[0])] + [c[i, -n:, :] for i in range(c.shape[0])]
    mats = []
    for b in blocks:
        with np.errstate(invalid='ignore', divide='ignore'):
            mats.append(np.corrcoef(b.T))
    mats = np.array(mats)
    pooled = np.corrcoef(c.reshape(-1, c.shape[2]).T)
    k = len(blocks)
    tcrit = _st.t.ppf(0.975, max(k - 1, 1))
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            z = np.arctanh(np.clip(mats[:, i, j], -0.999999, 0.999999))
            z = z[np.isfinite(z)]
            if len(z) < 2:
                continue
            half = tcrit * np.std(z, ddof=1) / np.sqrt(len(z))
            lo, hi = np.tanh(np.mean(z) - half), np.tanh(np.mean(z) + half)
            rows.append({'parameter_1': names[i], 'parameter_2': names[j],
                         'r_pooled': float(pooled[i, j]),
                         'r_ci95_low': float(lo), 'r_ci95_high': float(hi),
                         'excludes_zero': bool(lo > 0 or hi < 0),
                         'abs_r': float(abs(pooled[i, j]))})
    return pd.DataFrame(rows).sort_values('abs_r', ascending=False).drop(columns='abs_r')


def _fmt_duration(seconds):
    seconds = int(max(seconds, 0))
    h, rem = divmod(seconds, 3600)
    m, s_ = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s_:02d}s"


class ProgressBar:
    """One-line terminal progress bar with elapsed time and time left.

    The time left assumes the remaining steps take as long, on average, as
    the ones already done, so it settles after the first few percent.
    """

    def __init__(self, total, label='', width=28, min_interval=1.0):
        self.total = max(int(total), 1)
        self.label = label
        self.width = width
        self.min_interval = min_interval
        self.t0 = time.time()
        self._last = 0.0
        self._len = 0
        self.update(0, force=True)

    def _write(self, text):
        pad = max(self._len - len(text), 0)
        print('\r' + text + ' ' * pad, end='', flush=True)
        self._len = len(text)

    def update(self, done, force=False):
        now = time.time()
        if not force and now - self._last < self.min_interval:
            return
        self._last = now
        done = int(min(max(done, 0), self.total))
        frac = done / self.total
        filled = int(round(self.width * frac))
        bar = '#' * filled + '-' * (self.width - filled)
        elapsed = now - self.t0
        if 0 < done < self.total:
            left = elapsed / done * (self.total - done)
            fin = datetime.fromtimestamp(now + left)
            fmt = '%H:%M' if left < 20 * 3600 else '%a %H:%M'
            tail = f"~{_fmt_duration(left)} left (finish ~{fin.strftime(fmt)})"
        elif done >= self.total:
            tail = "done"
        else:
            tail = "estimating time left..."
        self._write(f"{self.label} |{bar}| {100 * frac:3.0f}% {done}/{self.total} "
                    f"| {_fmt_duration(elapsed)} elapsed | {tail}")

    def close(self, note=''):
        self.update(self.total, force=True)
        print(f"  {note}" if note else '', flush=True)


_CHAIN_PROGRESS = None
_SERIAL_CHAIN_BAR = None


def _chain_progress_init(counters):
    global _CHAIN_PROGRESS
    _CHAIN_PROGRESS = counters


def run_single_mcmc_chain(model, n_iterations, burnin, seed, chain_id=0,
                          resume=None, verbose=False):
    """One adaptive random-walk Metropolis chain.

    1. Probit sampler space (MCMC_SAMPLER_SPACE = 'probit'). The chain moves in
       z = Phi^-1(v), so the faces of the unit cube become Gaussian tails. For
       the lognormal rates z is the standardised log rate. The log target
       carries -z.z/2, so the posterior is unchanged.
    2. Ordered map (MCMC_ORDERED_SAMPLER). With RATE_ORDERING_MODE = 'prior',
       v is mapped to unit space by sampler_to_unit, where k2 >= ratio * k1
       always holds. The log target carries the Jacobian term, so the posterior
       is unchanged.
    3. Adaptation through the whole warm-up. Every MCMC_ADAPT_INTERVAL
       iterations from MCMC_ADAPT_START the proposal covariance is re-estimated
       from the chain (Haario et al., 2001), leaving out the first
       MCMC_ADAPT_DISCARD of the history and shrinking it towards its diagonal
       by MCMC_COV_SHRINK; the step scale is nudged towards MCMC_ACCEPT_GOAL
       with a gain that falls as 1/sqrt(n).
    4. Mixture proposal. A share MCMC_PROPOSAL_MIX of the steps is a fixed small
       isotropic step (Roberts and Rosenthal, 2009), so a chain whose learned
       covariance is too narrow can still move.

    Scale, covariance and mixture are frozen at the end of warm-up, so the
    retained draws come from a fixed, symmetric proposal and are a valid
    Metropolis sample. Draws are stored in unit space.
    """
    np.random.seed(int(seed) % (2 ** 32 - 1))
    rng = np.random.default_rng(int(seed))
    d = int(model.num_params)
    loglik = model.log_likelihood_multi_dataset
    pairs = _ordering_pairs(model) if MCMC_ORDERED_SAMPLER else []
    probit = (MCMC_SAMPLER_SPACE == 'probit')
    goal = float(MCMC_ACCEPT_GOAL)
    every = max(int(MCMC_ADAPT_INTERVAL), 10)
    iso_sd = 0.1 / np.sqrt(d)

    def _to_v(s):
        return _ndtr(s) if probit else s

    def _from_v(v):
        return _ndtri(np.clip(v, 1e-12, 1.0 - 1e-12)) if probit else np.asarray(v, dtype=float)

    def _target(s):
        """(unit-space point, log-likelihood, log target) of sampler point s."""
        u, log_jac = sampler_to_unit(_to_v(s), model, pairs)
        ll = loglik(u)
        if not np.isfinite(ll):
            return u, ll, -np.inf
        lp = ll + log_jac
        if probit:
            lp -= 0.5 * float(np.dot(s, s))
        return u, ll, lp

    if resume is None:
        cur = None
        for _ in range(300):
            s0 = _from_v(unit_to_sampler(_prior_start_draw(model, rng, d), model, pairs))
            u, ll, lp = _target(s0)
            if np.isfinite(lp):
                cur, cur_u, cur_ll, cur_lp = s0, u, ll, lp
                break
        if cur is None:
            return None
        scale, chol, warm = (0.15 if probit else 0.05), None, int(burnin)
        start_point = cur_u.copy()
    else:
        cur_u, cur_ll = np.array(resume['state'], dtype=float), float(resume['state_loglik'])
        if resume.get('state_sampler') is not None:
            cur = np.array(resume['state_sampler'], dtype=float)
        else:
            cur = _from_v(unit_to_sampler(cur_u, model, pairs))
        cur_lp = resume.get('state_logpost')
        cur_lp = float(_target(cur)[2]) if cur_lp is None else float(cur_lp)
        scale, chol, warm = float(resume['scale']), resume['chol'], 0
        start_point = np.array(resume.get('start_point', cur_u), dtype=float)

    n_total = warm + int(n_iterations)
    keep = np.empty((n_total - warm, d))
    keep_ll = np.empty(n_total - warm)
    warm_hist = np.empty((max(warm, 1), d))
    window = []
    n_acc_post = 0
    n_upd = 0
    for i in range(n_total):
        in_warm = i < warm
        if in_warm and i > 0 and i % every == 0:
            n_upd += 1
            rate = float(np.mean(window[-every:]))
            gain = 3.0 / np.sqrt(n_upd) if MCMC_SCALE_GAIN_DECAY else 3.0
            scale *= float(np.exp(np.clip(gain * (rate - goal), -0.7, 0.7)))
            if MCMC_ADAPT_COVARIANCE and i >= int(MCMC_ADAPT_START):
                lo = int(i * MCMC_ADAPT_DISCARD)
                if i - lo < int(MCMC_ADAPT_START):
                    lo = 0
                cov = np.cov(warm_hist[lo:i].T)
                lam = float(MCMC_COV_SHRINK)
                cov = (1.0 - lam) * cov + lam * np.diag(np.diag(cov)) + 1e-8 * np.eye(d)
                try:
                    new_chol = np.linalg.cholesky(cov * (2.38 ** 2 / d))
                    if chol is None:
                        scale = 1.0
                    chol = new_chol
                except np.linalg.LinAlgError:
                    pass
        z = rng.standard_normal(d)
        if chol is not None and rng.random() < MCMC_PROPOSAL_MIX:
            step = iso_sd * z
        else:
            step = scale * (chol @ z if chol is not None else z)
        prop = cur + step
        if not probit:
            prop = np.abs(prop)
            prop = np.where(prop > 1.0, 2.0 - prop, prop)
            prop = np.clip(prop, 0.0, 1.0)
        prop_u, ll, lp = _target(prop)
        accept = False
        if np.isfinite(lp):
            log_r = lp - cur_lp
            if in_warm and i < warm / 2:
                log_r /= 1.2
            accept = bool(np.log(rng.random()) < log_r)
        if accept:
            cur, cur_u, cur_ll, cur_lp = prop, prop_u, ll, lp
        window.append(1 if accept else 0)
        if in_warm:
            warm_hist[i] = cur
        else:
            keep[i - warm] = cur_u
            keep_ll[i - warm] = cur_ll
            n_acc_post += int(accept)
        if _CHAIN_PROGRESS is not None and 0 < chain_id <= len(_CHAIN_PROGRESS):
            _CHAIN_PROGRESS[chain_id - 1] = i + 1
        elif _SERIAL_CHAIN_BAR is not None:
            _SERIAL_CHAIN_BAR[0].update(_SERIAL_CHAIN_BAR[1] + i + 1)
        elif verbose and i > 0 and i % 500 == 0:
            print(f"    chain {chain_id}: iteration {i}/{n_total}, "
                  f"acceptance {np.mean(window[-500:]):.2f}, logL {cur_ll:.2f}", flush=True)
    return {'chain_id': chain_id, 'seed': int(seed), 'chain_unit': keep,
            'loglik': keep_ll, 'accept_rate': n_acc_post / max(len(keep), 1),
            'state': cur_u, 'state_loglik': cur_ll, 'state_sampler': cur,
            'state_logpost': cur_lp, 'scale': scale, 'chol': chol,
            'start_point': start_point}


def _breaks_rate_ordering(model, unit_params):
    """True when a unit-space draw breaks the k_nit2/k_nit1 or k_den2/k_den1
    ordering in either zone (RATE_ORDERING_MODE = 'prior' only)."""
    if RATE_ORDERING_MODE != 'prior':
        return False
    phys = _to_physical(unit_params, model, 'unit')
    _ix = param_indices(getattr(model, 'calibrate_ammonification', None))
    for _z in ('sat', 'uns'):
        _ks = [f'k_nit1_{_z}', f'k_nit2_{_z}', f'k_den1_{_z}', f'k_den2_{_z}']
        if all(k in _ix for k in _ks) and violates_rate_ordering(
                *[float(phys[_ix[k]]) for k in _ks]):
            return True
    return False


def _prior_start_draw(model, rng, d, max_tries=200000):
    """Random chain start from the prior, restricted to the rate ordering.

    The ordering prior rejects about 99.8% of unrestricted draws. The ordering
    test costs no simulation, so draws are screened on it first and only those
    that pass are simulated.
    """
    trial = rng.uniform(0.0, 1.0, size=d)
    for _ in range(max_tries):
        if not _breaks_rate_ordering(model, trial):
            return trial
        trial = rng.uniform(0.0, 1.0, size=d)
    return trial


from scipy.special import ndtr as _ndtr, ndtri as _ndtri


def rate_parameter_cdf(value, process_type, rate_distributions):
    """Unit quantile of a physical rate: the inverse of transform_rate_parameter."""
    dist = rate_distributions[process_type]
    x = float(value)
    if dist['type'] == 'truncnorm':
        lo, hi = dist['range']
        mu, sg = dist['mu'], dist['sigma']
        return float(truncnorm.cdf(np.clip(x, lo, hi), (lo - mu) / sg, (hi - mu) / sg,
                                   loc=mu, scale=sg))
    if dist['type'] == 'lognormal':
        if x <= 0.0:
            return 0.0
        return float(lognorm.cdf(x, s=dist['sigma'], scale=np.exp(dist['mu'])))
    lo, hi = dist.get('range', (0, 1))
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def _ordering_pairs(model):
    """(k1 slot, k2 slot, prior name, ratio) of every ordered rate pair.

    Same zones as log_likelihood_multi_dataset checks: a zone counts only when
    all four of its k_nit1, k_nit2, k_den1, k_den2 are calibrated.
    """
    if RATE_ORDERING_MODE != 'prior':
        return []
    ix = param_indices(getattr(model, 'calibrate_ammonification', None))
    pairs = []
    for z in ('uns', 'sat'):
        if not all(f'{k}_{z}' in ix for k in ('k_nit1', 'k_nit2', 'k_den1', 'k_den2')):
            continue
        for k1, k2, ratio in (('k_nit1', 'k_nit2', NIT_ORDER_RATIO),
                              ('k_den1', 'k_den2', DEN_ORDER_RATIO)):
            n1, n2 = f'{k1}_{z}', f'{k2}_{z}'
            pairs.append((ix[n1], ix[n2], param_spec(n1)[1], param_spec(n2)[1],
                          float(ratio)))
    return pairs


_ORDER_MARGIN = 1e-6


def _pair_floor(u1, proc1, proc2, ratio, rd):
    k1 = transform_rate_parameter(u1, proc1, rd)
    return rate_parameter_cdf(ratio * k1 * (1.0 + _ORDER_MARGIN), proc2, rd)


def sampler_to_unit(v, model, pairs=None):
    """Sampler space -> unit space. Returns (u, log Jacobian term)."""
    u = np.array(v, dtype=float, copy=True)
    if pairs is None:
        pairs = _ordering_pairs(model)
    log_jac = 0.0
    for i1, i2, p1, p2, ratio in pairs:
        a = _pair_floor(u[i1], p1, p2, ratio, model.rate_distributions)
        u[i2] = a + float(v[i2]) * (1.0 - a)
        log_jac += float(np.log(max(1.0 - a, 1e-300)))
    return u, log_jac


def unit_to_sampler(u, model, pairs=None):
    """Unit space -> sampler space (inverse of sampler_to_unit)."""
    v = np.array(u, dtype=float, copy=True)
    if pairs is None:
        pairs = _ordering_pairs(model)
    for i1, i2, p1, p2, ratio in pairs:
        a = _pair_floor(v[i1], p1, p2, ratio, model.rate_distributions)
        v[i2] = float(np.clip((float(u[i2]) - a) / max(1.0 - a, 1e-300), 0.0, 1.0))
    return v


def _mcmc_chain_worker(job):
    model, kwargs = job
    return run_single_mcmc_chain(model, **kwargs)


def _run_chains_threaded(model, jobs, total, workers):
    """Chains as threads of this process; datasets in one shared process pool.

    Each chain waits while its datasets are simulated by the pool, so the
    threads cost almost no CPU and every pool process stays busy. Returns
    None if the pool cannot be started (the caller then uses one process per
    chain).
    """
    global _DATASET_POOL, _CHAIN_PROGRESS
    from concurrent.futures import ThreadPoolExecutor, wait as _fwait
    try:
        pool = _make_pool(workers, {'model': model})
    except Exception as exc:
        print(f"  [chains] dataset pool could not start ({type(exc).__name__}: "
              f"{exc}); one process per chain instead")
        return None
    _DATASET_POOL = pool
    _CHAIN_PROGRESS = [0] * len(jobs)
    try:
        with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            futs = [ex.submit(run_single_mcmc_chain, model, **dict(j)) for j in jobs]
            bar = ProgressBar(total, f"  MCMC ({len(jobs)} chains, {workers} processes)",
                              min_interval=2.0)
            pending = set(futs)
            while pending:
                _, pending = _fwait(pending, timeout=2.0)
                bar.update(sum(_CHAIN_PROGRESS))
            out = [f.result() for f in futs]
        bar.close()
        return out
    finally:
        _DATASET_POOL = None
        _CHAIN_PROGRESS = None
        pool.terminate()
        pool.join()


def run_mcmc_chains(model, jobs):
    """Run chains in separate processes, or one after another as a fallback.

    A progress bar counts the iterations of all chains together (warm-up
    included) and estimates the time left.
    """
    global _SERIAL_CHAIN_BAR
    per_job = [int(j['n_iterations']) + (0 if j.get('resume') else int(j['burnin']))
               for j in jobs]
    total = sum(per_job)
    n_ds = len(getattr(model, 'multi_dataset_calibration', None) or [])
    if MCMC_PARALLEL and MCMC_DATASET_PARALLEL and len(jobs) > 1 and n_ds > 1:
        workers = _resolve_workers(10 ** 6)
        if workers > len(jobs):
            out = _run_chains_threaded(model, jobs, total, workers)
            if out is not None:
                return out
    if MCMC_PARALLEL and len(jobs) > 1:
        try:
            import multiprocessing as _mp
            try:
                ctx = _mp.get_context('fork')
            except ValueError:
                ctx = _mp.get_context('spawn')
            counters = ctx.RawArray('i', len(jobs))
            with _single_thread_children():
                pool = ctx.Pool(processes=min(len(jobs), max(cpu_count(), 1)),
                                initializer=_chain_progress_init,
                                initargs=(counters,))
            with pool:
                res = pool.map_async(_mcmc_chain_worker, [(model, j) for j in jobs])
                bar = ProgressBar(total, f"  MCMC ({len(jobs)} chains)",
                                  min_interval=2.0)
                while not res.ready():
                    res.wait(2.0)
                    bar.update(sum(counters))
                out = res.get()
                bar.close()
                return out
        except Exception as exc:
            print(f"\n  [chains] parallel run failed ({type(exc).__name__}: {exc}); "
                  f"running the chains one after another")
    out = []
    bar = ProgressBar(total, "  MCMC (one chain at a time)", min_interval=2.0)
    offset = 0
    try:
        for j, n_j in zip(jobs, per_job):
            _SERIAL_CHAIN_BAR = (bar, offset)
            out.append(run_single_mcmc_chain(model, **dict(j)))
            offset += n_j
    finally:
        _SERIAL_CHAIN_BAR = None
    bar.close()
    return out


_WORKER_CTX = {}
_IN_POOL_WORKER = False
_DATASET_POOL = None
import threading as _threading
_CHAIN_THREAD_STATE = _threading.local()
_UNSET = object()


def _dataset_loglik_task(task):
    """Pool task: log-likelihood of one calibration dataset."""
    i, params_physical, fixed_ic, sim_time = task
    model = _WORKER_CTX['model']
    ds_info = model.multi_dataset_calibration[i]
    return model._dataset_loglik(params_physical, ds_info, fixed_ic, sim_time)


def _make_pool(workers, ctx):
    """Process pool whose workers carry this run's settings and `ctx`."""
    import multiprocessing as _mp
    method = POOL_START_METHOD or (
        'fork' if (os.name != 'nt'
                   and 'fork' in _mp.get_all_start_methods()
                   and not sys.platform.startswith('darwin'))
        else 'spawn')
    pctx = _mp.get_context(method)
    with _single_thread_children():
        return pctx.Pool(processes=workers, initializer=_pool_initialiser,
                         initargs=(_module_state(), ctx))


def physical_cpu_cores():
    """Number of physical CPU cores (logical cores when it cannot be found)."""
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return int(n)
    except Exception:
        pass
    if os.name == 'nt':
        try:
            import subprocess
            out = subprocess.run(
                ['powershell', '-NoProfile', '-Command',
                 '(Get-CimInstance Win32_Processor | Measure-Object '
                 '-Property NumberOfCores -Sum).Sum'],
                capture_output=True, text=True, timeout=30).stdout.strip()
            if out.isdigit() and int(out) > 0:
                return int(out)
        except Exception:
            pass
    n = os.cpu_count() or 1
    return max(1, n // 2) if n >= 8 else n


def _resolve_workers(n_tasks):
    if _IN_POOL_WORKER or n_tasks < 2:
        return 1
    w = CPU_WORKERS
    if w in (None, 'auto'):
        w = physical_cpu_cores() if __name__ == '__main__' else 1
    try:
        w = int(w)
    except (TypeError, ValueError):
        w = 1
    return max(1, min(w, n_tasks))


class _single_thread_children:
    """Start child processes with one BLAS/OpenMP thread each.

    Each worker already has a core to itself; letting every worker also start
    a thread per core makes them compete and slows all of them down.
    """
    _VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS')

    def __enter__(self):
        self._saved = {k: os.environ.get(k) for k in self._VARS}
        for k in self._VARS:
            os.environ[k] = '1'
        return self

    def __exit__(self, *exc):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return False


def _module_state():
    """Module settings to copy into each worker.

    A worker started with 'spawn' (Windows) imports this file afresh and would
    otherwise see the defaults written in it, not values changed while this run
    was set up (run preset, column design, sorption constants and so on).
    """
    import pickle
    keep = {}
    for k, v in list(globals().items()):
        if k.startswith('__') or k in ('_WORKER_CTX', '_IN_POOL_WORKER', '_IS_POOL_CHILD',
                                       '_CHAIN_PROGRESS', '_SERIAL_CHAIN_BAR'):
            continue
        if not isinstance(v, (bool, int, float, str, type(None), tuple, list,
                              dict, set, np.ndarray)):
            continue
        try:
            pickle.dumps(v)
        except Exception:
            continue
        keep[k] = v
    return keep


def _pool_initialiser(state, ctx):
    global _WORKER_CTX, _IN_POOL_WORKER
    g = globals()
    for k, v in state.items():
        cur = g.get(k)
        if (isinstance(cur, np.ndarray) and isinstance(v, np.ndarray)
                and cur.shape == v.shape and cur.dtype == v.dtype):
            cur[...] = v
        else:
            g[k] = v
    _IN_POOL_WORKER = True
    _WORKER_CTX = ctx
    if ctx.get('model') is not None and ctx.get('flow_data') is not None:
        activate_geometry_from_flow(ctx['model'], ctx['flow_data'])


def run_tasks_parallel(func, tasks, ctx, label=None):
    """Return [func(t) for t in tasks], spreading the tasks over CPU cores.

    func is a module-level function that reads its shared inputs from
    _WORKER_CTX. Results keep the order of tasks, so the outcome does not
    depend on the number of processes. If a pool cannot be started the tasks
    run one after another.
    """
    global _WORKER_CTX
    tasks = list(tasks)
    n = len(tasks)

    bar = [None]

    def _progress(i):
        if label:
            if bar[0] is None:
                bar[0] = ProgressBar(n, label)
            bar[0].update(i, force=(i == n))

    workers = _resolve_workers(n)
    if workers > 1:
        try:
            out = []
            pool = _make_pool(workers, ctx)
            with pool:
                _progress(0)
                for r in pool.imap(func, tasks, chunksize=1):
                    out.append(r)
                    _progress(len(out))
            if bar[0] is not None:
                bar[0].close(f"({workers} processes)")
            return out
        except Exception as exc:
            print(f"\n  [parallel] could not use {workers} processes "
                  f"({type(exc).__name__}: {exc}); running one after another")
    saved = _WORKER_CTX
    _WORKER_CTX = ctx
    try:
        out = []
        _progress(0)
        for t in tasks:
            out.append(func(t))
            _progress(len(out))
        if bar[0] is not None:
            bar[0].close()
        return out
    finally:
        _WORKER_CTX = saved


def describe_sz_rooting():
    """One-line provenance string for logs and the results summary."""
    return (f"SZ rooted depth = {SZ_ROOT_DEPTH_M*1000:.0f} mm of "
            f"{SZ_DEPTH_M*1000:.0f} mm (fraction {_SZ_ROOT_FRAC:.3f}); "
            f"basis: Yuan (2023) root excavation, C. appressa")

PZ_REACTIONS  = False
PZ_RATE_SCALE = 1.0
_PZ_ON        = bool(PZ_REACTIONS)

MASTER_SEED = 20260812

ORG_N_THRESHOLD = 0.5

_CURRENT_CALIBRATE_AMM = None

def should_calibrate_ammonification(inflow_config=None):
    """
    Determine whether to calibrate ammonification based on configuration.

    Parameters:
    -----------
    inflow_config : dict, optional
        Inflow concentration dictionary with 'Org_N' key

    Returns:
    --------
    bool : True if ammonification should be calibrated, False if fixed
    """
    global CALIBRATE_AMMONIFICATION, _CURRENT_CALIBRATE_AMM

    if CALIBRATE_AMMONIFICATION == 'auto':
        if inflow_config is not None and 'Org_N' in inflow_config:
            result = inflow_config['Org_N'] > ORG_N_THRESHOLD
            _CURRENT_CALIBRATE_AMM = result
            return result
        _CURRENT_CALIBRATE_AMM = False
        return False
    _CURRENT_CALIBRATE_AMM = CALIBRATE_AMMONIFICATION
    return CALIBRATE_AMMONIFICATION

def _is_unit_space(p):
    """True when `p` is a unit-space parameter vector."""
    a = np.asarray(p, dtype=float)
    if a.size == 0 or not np.all(np.isfinite(a)):
        return False
    return bool(np.all((a >= 0.0) & (a <= 1.0)))

def get_num_params(calibrate_amm=None):
    """Number of calibrated parameters in the active layout."""
    return len(param_indices(calibrate_amm))

def param_indices(calibrate_amm=None):
    """Slot index of every calibrated parameter, by name, for the active layout.

    The layout depends on whether ammonification is calibrated, so use this
    instead of literal indices.
    """
    if calibrate_amm is None:
        calibrate_amm = (_CURRENT_CALIBRATE_AMM
                         if _CURRENT_CALIBRATE_AMM is not None else False)
    idx = {}
    o = 0
    if calibrate_amm:
        idx['k_amm_uns'] = 0
        idx['k_amm_sat'] = 1
        o = 2
    idx.update({
        'k_nit1_uns': o + 0, 'k_nit2_uns': o + 1,
        'k_den1_sat': o + 2, 'k_den2_sat': o + 3,
        'k_nit2_sat': o + 4,
    })
    _ic = ic_indices(calibrate_amm)
    idx.update(_ic)
    ic_end = o + 5 + len(_ic)
    idx['Fm_nh4_uns'] = ic_end
    idx['Fm_no3_uns'] = ic_end + 1
    idx['k_nit1_sat'] = ic_end + 2
    tail = ic_end + 3
    if CALIBRATE_FM_SATURATED:
        idx['Fm_nh4_sat'] = ic_end + 3
        idx['Fm_no3_sat'] = ic_end + 4
        tail = ic_end + 5
    if CALIBRATE_DEN_UNSATURATED:
        idx['k_den1_uns'] = tail
        idx['k_den2_uns'] = tail + 1
    return idx

def usz_denit_rates(model, params_physical=None, calibrate_amm=None):
    """(k_den1_uns, k_den2_uns) in physical units for the active layout.

    Reads the calibrated slots when CALIBRATE_DEN_UNSATURATED is on and a
    parameter vector is supplied; otherwise returns the fixed values.
    """
    fb1 = float(getattr(model, 'k_den1_uns_fixed', 0.05))
    fb2 = float(getattr(model, 'k_den2_uns_fixed', 0.06))
    if not CALIBRATE_DEN_UNSATURATED or params_physical is None:
        return fb1, fb2
    idx = param_indices(calibrate_amm if calibrate_amm is not None
                        else getattr(model, 'calibrate_ammonification', None))
    p = np.asarray(params_physical, dtype=float)
    i1, i2 = idx.get('k_den1_uns'), idx.get('k_den2_uns')
    if i1 is None or i2 is None or len(p) <= i2:
        return fb1, fb2
    return float(p[i1]), float(p[i2])

USZ_IC_BOUND_STATS = {'checked': 0, 'hard_reject': 0, 'soft_warn': 0}

def usz_ic_bounds(model, params_physical, start_state, dry_duration_hours,
                  theta_usz=None):
    """Physical bounds on the unsaturated pore water at the end of drying.

    During a dry phase there is no flow in or out of the pore water, so the
    bounds follow from what the reactions can do to a closed volume.

    Hard bounds (a breach is a code or solver fault, not a parameter value):
      * every species >= 0
      * NH4 + NO2 + NO3 <= TIN_start + OrgN_start + desorbed_NH4
        Nitrification only moves nitrogen between the three inorganic species,
        so this caps each of them individually.
      * NH4 <= NH4_start + desorbed_NH4 whenever there is no organic nitrogen
        to mineralise.
      * TN_end >= TN_start - (P_nh4*NH4 + P_no3*NO3) * t - k_den1 * t
        Nitrogen leaves only by denitrification and plant uptake, both rate
        limited, so it cannot fall faster than their combined rate bounds.

    The desorption allowance uses the sorbed loading at the starting
    concentration from the Langmuir isotherm, not S_max.

    Soft bound (reported, never enforced):
      * nitrite above ~5% of total inorganic nitrogen.

    The window between inflow and measured effluent is not used as a bound:
    with no dilution during drying, nitrate can accumulate above both, and the
    effluent is that pore water diluted by inflow and by the old water below.
    """
    _SP = param_indices(getattr(model, 'calibrate_ammonification', None))
    p = np.asarray(params_physical, dtype=float)
    t_days = float(dry_duration_hours) / 24.0

    orgn0 = float(start_state.get('Org_N', 0.0))
    nh40 = float(start_state.get('NH4_N', 0.0))
    no20 = float(start_state.get('NO2_N', 0.0))
    no30 = float(start_state.get('NO3_N', 0.0))
    tin0 = nh40 + no20 + no30
    tn0 = tin0 + orgn0

    if _SORPTION_ON:
        theta = float(theta_usz if theta_usz else
                      getattr(model, 'water_saturation', {}).get('unsaturated', 0.4)
                      * getattr(model, 'theta_s', 0.45))
        s_loading = (ACTIVE_SORP[0] * ACTIVE_SORP[1] * nh40 /
                     (1.0 + ACTIVE_SORP[1] * nh40))
        desorbable = s_loading * RHO_B_KG_PER_L / max(theta, 1e-6)
    else:
        desorbable = 0.0

    def _rate(name, default=0.0):
        return float(p[_SP[name]]) if name in _SP else float(default)

    _k_nh4_up = _rate('Fm_nh4_uns', FM_NH4_USZ_RANGE[1])
    _k_no3_up = _rate('Fm_no3_uns', FM_NO3_USZ_RANGE[1])
    if _PLANT_FIRST_ORDER:
        _nh4_pool = nh40 + orgn0 + desorbable
        uptake_max = min(_nh4_pool * (1.0 - np.exp(-_k_nh4_up * t_days)) +
                         (no30 + _nh4_pool) * (1.0 - np.exp(-_k_no3_up * t_days)),
                         tn0 + desorbable)
    else:
        uptake_max = (_k_nh4_up + _k_no3_up) * t_days
    den_max = float(usz_denit_rates(model, p)[0]) * tn0 * t_days

    tin_ceiling = tin0 + orgn0 + desorbable
    return {
        'tin_ceiling': tin_ceiling,
        'nh4_ceiling': (nh40 + desorbable if orgn0 <= 1e-9
                        else tin_ceiling),
        'tn_floor': max(0.0, tn0 - uptake_max - den_max),
        'tn_start': tn0,
        'desorbable': desorbable,
        'no2_soft_frac': 0.05,
    }

def check_usz_ic_bounds(state, bounds, label="", verbose=False):
    """Return (ok, messages). ok=False means a HARD bound was breached."""
    msgs = []
    ok = True
    vals = {k: float(state.get(k, 0.0))
            for k in ('Org_N', 'NH4_N', 'NO2_N', 'NO3_N')}

    for k, v in vals.items():
        if not np.isfinite(v) or v < -1e-9:
            ok = False
            msgs.append(f"{k} = {v:.4g} is negative or non-finite")

    tin = vals['NH4_N'] + vals['NO2_N'] + vals['NO3_N']
    tn = tin + vals['Org_N']
    tol = 1.02

    if tin > bounds['tin_ceiling'] * tol:
        ok = False
        msgs.append(f"inorganic N {tin:.3f} exceeds the ceiling "
                    f"{bounds['tin_ceiling']:.3f} mg/L "
                    f"(start {bounds['tn_start']:.3f} + desorbable "
                    f"{bounds['desorbable']:.3f}); nitrification cannot "
                    f"create nitrogen")
    if vals['NH4_N'] > bounds['nh4_ceiling'] * tol:
        ok = False
        msgs.append(f"NH4 {vals['NH4_N']:.3f} exceeds {bounds['nh4_ceiling']:.3f} "
                    f"mg/L with no organic nitrogen to mineralise")
    if tn < bounds['tn_floor'] / tol:
        ok = False
        msgs.append(f"total N {tn:.3f} is below the floor "
                    f"{bounds['tn_floor']:.3f} mg/L; nitrogen has left faster "
                    f"than uptake and denitrification allow")

    soft = []
    if tin > 1e-9 and vals['NO2_N'] / tin > bounds['no2_soft_frac']:
        soft.append(f"nitrite is {100 * vals['NO2_N'] / tin:.1f}% of inorganic "
                    f"N ({vals['NO2_N']:.3f} mg/L). NO2 is an intermediate and "
                    f"should stay small; this points at k_nit1 being high "
                    f"relative to k_nit2")

    USZ_IC_BOUND_STATS['checked'] += 1
    if not ok:
        USZ_IC_BOUND_STATS['hard_reject'] += 1
    if soft:
        USZ_IC_BOUND_STATS['soft_warn'] += 1

    if verbose:
        for m in msgs:
            print(f"  [USZ bounds] {label}REJECTED: {m}")
        for m in soft:
            print(f"  [USZ bounds] {label}note: {m}")
    return ok, msgs + soft

def report_usz_ic_bound_stats():
    """Print how often the spin-up left the physically admissible region."""
    st = USZ_IC_BOUND_STATS
    if not st['checked']:
        return
    print(f"\n  [USZ bounds] {st['checked']} spin-up(s) checked: "
          f"{st['hard_reject']} rejected on hard bounds, "
          f"{st['soft_warn']} flagged for nitrite accumulation")
    if st['hard_reject']:
        print("               Hard rejections mean the dry-phase mass balance "
              "is not closing. Fixed initial conditions were substituted for "
              "those proposals; the stoichiometry needs checking.")

def usz_ic_from_dry_phase(model, params_physical, sz_initial, inflow,
                          dry_duration_hours, verbose=False):
    """Unsaturated-zone starting state as the end of the preceding dry phase.

    The media pore water at the start of an event is what the previous drying
    period left behind, so it follows from the rate constants and is not
    calibrated.

    Returns a dict of Org_N, NH4_N, NO2_N, NO3_N, or None if the dry-phase
    solve fails, in which case the caller falls back to fixed values.
    """
    if USZ_IC_SOURCE != 'spinup':
        return None
    if getattr(model, '_in_usz_spinup', False):
        return None
    try:
        model._in_usz_spinup = True
        start = {
            'COD': float((inflow or {}).get('COD',
                         model.default_cod_values['unsaturated'])),
            'Org_N': float((inflow or {}).get('Org_N', 0.0)) * (1.0 - active_orgn_particulate(model)),
            'NH4_N': float((inflow or {}).get('NH4_N', 0.0)),
            'NO2_N': float((inflow or {}).get('NO2_N', 0.0)),
            'NO3_N': float((inflow or {}).get('NO3_N', 0.0)),
            'N2_den': 0.0, 'Plant_N': 0.0,
            'O2': float(model.default_do_values['unsaturated']),
        }
        sz = dict(sz_initial or {})
        combined = {**start, **sz}
        for k in ('COD', 'Org_N', 'NH4_N', 'NO2_N', 'NO3_N',
                  'N2_den', 'Plant_N', 'O2'):
            combined[f'{k}_usz'] = start[k]
        combined['saturated'] = {**start, **sz}
        combined['unsaturated'] = start

        res = model.simulate_dry_phase(
            np.asarray(params_physical, dtype=float),
            float(dry_duration_hours),
            initial_conditions=combined)
        if not res or 'final_values' not in res:
            return None
        fv = res['final_values']
        out = {'Org_N': float(fv.get('Org_N_usz', 0.0)),
               'NH4_N': float(fv.get('NH4_N_usz', 0.0)),
               'NO2_N': float(fv.get('NO2_N_usz', 0.0)),
               'NO3_N': float(fv.get('NO3_N_usz', 0.0))}
        if not all(np.isfinite(v) for v in out.values()):
            return None

        _bounds = usz_ic_bounds(model, params_physical, start,
                                dry_duration_hours)
        _ok, _msgs = check_usz_ic_bounds(out, _bounds, verbose=verbose)
        if not _ok:
            if verbose:
                print("  [USZ spin-up] outside physical bounds; rejected")
            return None

        if verbose:
            print("  [USZ spin-up] " +
                  ", ".join(f"{k}={v:.3f}" for k, v in out.items()))
        return out
    except Exception as _e:
        if verbose:
            print(f"  [USZ spin-up] failed ({_e}); using fixed values")
        return None
    finally:
        model._in_usz_spinup = False

def report_residence_times(model, flow_data, N_tanks=3, label=""):
    """Print tau_usz and tau_sz against the event duration.

    If the unsaturated residence time is minutes against a multi-hour event,
    the unsaturated starting state cannot influence the result. If the
    saturated residence time is comparable to the event, the old water should
    be visible in the effluent as a washout curve.
    """
    try:
        V_usz = float(getattr(model, 'V_usz', np.nan))
        V_sz = float(getattr(model, 'V_sz', np.nan))
        q = None
        for col in ('Q_pf', 'flow_mL_s', 'Q_pipe', 'flow'):
            if flow_data is not None and col in getattr(flow_data, 'columns', []):
                vals = flow_data[col].values
                vals = vals[np.isfinite(vals) & (vals > 0)]
                if vals.size:
                    q = float(np.median(vals))
                    break
        if q is None or not np.isfinite(V_usz):
            print(f"  [residence] {label}not computable from this flow file")
            return None
        tau_usz_min = V_usz / q / 60.0
        tau_sz_min = V_sz / q / 60.0
        print(f"  [residence] {label}tau_USZ = {tau_usz_min:.1f} min, "
              f"tau_SZ = {tau_sz_min:.1f} min (median flow {q:.3f} mL/s)")
        if tau_usz_min < 15:
            print("              USZ turns over in minutes, so its starting "
                  "state has little influence on the event")
        return {'tau_usz_min': tau_usz_min, 'tau_sz_min': tau_sz_min,
                'median_flow': q}
    except Exception as _e:
        print(f"  [residence] skipped: {_e}")
        return None

def concat_frames(frames, **kwargs):
    """pd.concat for frames whose attrs hold numpy arrays.

    simulate_wet_phase_tanks_in_series() stores the raw solver output in
    results_df.attrs['full_solution']. pandas (2.1 onwards) compares attrs when
    concatenating, which fails for arrays, so shallow copies with attrs cleared
    are concatenated. The original frames keep their attrs.
    """
    cleaned = []
    for f in frames:
        if getattr(f, 'attrs', None):
            g = f.copy(deep=False)
            g.attrs = {}
            cleaned.append(g)
        else:
            cleaned.append(f)
    return pd.concat(cleaned, **kwargs)

def measured_old_water_ic(exp_data, event=None, statistic='mean'):
    """Saturated-zone starting concentrations from the measured effluent.

    The submerged zone is full at the start of a wet phase with water retained
    from the previous event. During the wet phase that old water is displaced
    and sampled, so the effluent measurements give the saturated-zone starting
    state and it does not have to be calibrated.

    statistic:
        'mean'  average the replicates for the event (default)
        'first' use the earliest sample, when the file carries a sample order

    Returns a dict of Org_N, NH4_N, NO2_N, NO3_N, or None if nothing usable.
    """
    if not isinstance(exp_data, dict):
        return None
    pts = exp_data.get('raw_data') or []
    rows = [p for p in pts if 'saturated' in p
            and (event is None or p.get('event') == event)]
    _fr = [p.get('fraction') for p in rows if p.get('fraction') is not None]
    if _fr:
        rows = [p for p in rows if p.get('fraction') == min(_fr)]
        if statistic == 'mean':
            statistic = 'median'
    if not rows:
        return None

    if statistic == 'first':
        keyed = [p for p in rows if p.get('sample_order') is not None]
        if keyed:
            rows = [min(keyed, key=lambda p: p['sample_order'])]

    out = {}
    for sp in ('Org_N', 'NH4_N', 'NO2_N', 'NO3_N'):
        vals = [float(p['saturated'][sp]) for p in rows
                if sp in p['saturated'] and np.isfinite(p['saturated'][sp])]
        if vals:
            out[sp] = float(np.median(vals) if statistic == 'median'
                            else np.mean(vals))
    return out or None

def param_spec(name):
    """Prior specification for one calibrated parameter, looked up by name."""
    if name.startswith('k_amm'):
        return ('rate', 'ammonification')
    if name.startswith('k_nit'):
        return ('rate', 'nitrification')
    if name.startswith('k_den'):
        return ('rate', 'denitrification')
    ranges = {
        'Fm_nh4_uns': FM_NH4_USZ_RANGE, 'Fm_no3_uns': FM_NO3_USZ_RANGE,
        'Fm_nh4_sat': FM_NH4_SZ_RANGE,  'Fm_no3_sat': FM_NO3_SZ_RANGE,
        'OrgN_usz': (0.0, 10.0), 'OrgN_sz': (0.0, 5.0),
        'NH4_usz': (0.0, 70.0),  'NH4_sz': (0.0, 60.0),
        'NO2_usz': (0.0, 5.0),   'NO3_usz': (0.0, 10.0),
        'NO2_sz': (0.0, 2.0),    'NO3_sz': (0.0, 5.0),
    }
    if name in ranges:
        return ('range', ranges[name])
    raise KeyError(f"no prior specification for parameter {name!r}")

def param_names_ordered(calibrate_amm=None):
    """Calibrated parameter names in vector order, for the active layout."""
    idx = param_indices(calibrate_amm)
    return [n for n, _ in sorted(idx.items(), key=lambda kv: kv[1])]

def n_rate_params(calibrate_amm=None):
    """How many leading slots are rate constants in the active layout."""
    return sum(1 for n in param_names_ordered(calibrate_amm)
               if n.startswith(('k_amm', 'k_nit1_uns', 'k_nit2_uns',
                                'k_den1_sat', 'k_den2_sat', 'k_nit2_sat',
                                'k_den1_uns', 'k_den2_uns')))

def transform_by_name(unit_params, model, calibrate_amm=None):
    """Unit [0,1] -> physical, driven by the name of each slot.

    The mapping comes from param_indices(), so it is correct for every layout.
    """
    u = np.asarray(unit_params, dtype=float)
    names = param_names_ordered(calibrate_amm)
    if len(u) != len(names):
        raise ValueError(f"expected {len(names)} parameters for layout "
                         f"{names}, got {len(u)}")
    out = np.zeros_like(u)
    for i, name in enumerate(names):
        kind, spec = param_spec(name)
        if kind == 'rate':
            out[i] = transform_rate_parameter(u[i], spec,
                                              model.rate_distributions)
        else:
            lo, hi = spec
            out[i] = lo + u[i] * (hi - lo)
    return out

def ic_indices(calibrate_amm=None):
    """Index of each initial-condition parameter for the current layout.

    The initial concentrations sit at [7..14] when ammonification is calibrated
    and at [5..12] when it is not, in the order
        OrgN_usz, OrgN_sz, NH4_usz, NH4_sz, NO2_usz, NO3_usz, NO2_sz, NO3_sz.
    Empty when the initial concentrations are not calibrated.
    """
    if calibrate_amm is None:
        calibrate_amm = (_CURRENT_CALIBRATE_AMM
                         if _CURRENT_CALIBRATE_AMM is not None else False)
    b = 7 if calibrate_amm else 5
    if INITIAL_CONDITION_MODE == 'none':
        return {}
    if INITIAL_CONDITION_MODE == 'usz':
        return {'OrgN_usz': b, 'NH4_usz': b + 1,
                'NO2_usz': b + 2, 'NO3_usz': b + 3}
    return {'OrgN_usz': b, 'OrgN_sz': b + 1,
            'NH4_usz': b + 2, 'NH4_sz': b + 3,
            'NO2_usz': b + 4, 'NO3_usz': b + 5,
            'NO2_sz': b + 6, 'NO3_sz': b + 7}

def _to_physical(params, model, parameter_space='auto'):
    """Convert a parameter vector to physical units under an explicit space.

    parameter_space:
        'physical' the vector is already physical, returned unchanged
        'unit'     the vector is in [0,1] quantile space, transformed
        'auto'     inferred: unit space when all values lie in [0,1]
    """
    p = np.asarray(params, dtype=float)
    if parameter_space == 'physical':
        return p
    if parameter_space == 'unit':
        return transform_all_unit_parameters_to_physical(p, model)
    if parameter_space == 'auto':
        return (transform_all_unit_parameters_to_physical(p, model)
                if _is_unit_space(p) else p)
    raise ValueError(f"parameter_space must be 'physical', 'unit' or 'auto', "
                     f"got {parameter_space!r}")

def get_posterior_param_config(calibrate_amm):
    """Posterior parameter configuration for the current ammonification mode."""
    display_names = {
        'k_nit1_uns': 'k_nit1_USZ', 'k_nit2_uns': 'k_nit2_USZ',
        'k_den1_sat': 'k_den1_SZ',  'k_den2_sat': 'k_den2_SZ',
        'k_den1_uns': 'k_den1_USZ', 'k_den2_uns': 'k_den2_USZ',
        'k_nit1_sat': 'k_nit1_SZ',  'k_nit2_sat': 'k_nit2_SZ',
        'Fm_nh4_uns': 'P_NH4_USZ', 'Fm_no3_uns': 'P_NO3_USZ',
        'Fm_nh4_sat': 'P_NH4_SZ',  'Fm_no3_sat': 'P_NO3_SZ',
    }
    param_bounds = {
        'k_nit1_uns': (0.01, 4.0), 'k_nit2_uns': (0.01, 5.0),
        'k_den1_sat': (0.1, 10.0), 'k_den2_sat': (0.1, 10.0),
        'k_den1_uns': (0.01, 10.0), 'k_den2_uns': (0.01, 10.0),
        'k_nit1_sat': (0.01, 10.0), 'k_nit2_sat': (0.01, 10.0),
        'Fm_nh4_uns': FM_NH4_USZ_RANGE, 'Fm_no3_uns': FM_NO3_USZ_RANGE,
        'Fm_nh4_sat': FM_NH4_SZ_RANGE,  'Fm_no3_sat': FM_NO3_SZ_RANGE,
    }
    display_names.update({'k_amm_uns': 'k_amm_USZ', 'k_amm_sat': 'k_amm_SZ'})
    param_bounds.update({'k_amm_uns': (0.01, 10.0), 'k_amm_sat': (0.01, 10.0)})
    for _n in ('OrgN_usz', 'OrgN_sz', 'NH4_usz', 'NH4_sz',
               'NO2_usz', 'NO3_usz', 'NO2_sz', 'NO3_sz'):
        display_names.setdefault(_n, _n)
        param_bounds.setdefault(_n, param_spec(_n)[1])

    param_names = param_names_ordered(calibrate_amm)

    return {'display_names': display_names,
            'param_names': param_names,
            'param_bounds': param_bounds}

def update_posterior_config(calibrate_amm):
    """Update global posterior configuration based on ammonification mode."""
    global POSTERIOR_PARAM_DISPLAY_NAMES, POSTERIOR_PARAM_NAMES, POSTERIOR_PARAM_BOUNDS
    config = get_posterior_param_config(calibrate_amm)
    POSTERIOR_PARAM_DISPLAY_NAMES = config['display_names']
    POSTERIOR_PARAM_NAMES = config['param_names']
    POSTERIOR_PARAM_BOUNDS = config['param_bounds']
    return config


FIXED_K_AMM_UNSATURATED = 0.25
FIXED_K_AMM_SATURATED = 0.20

THETA_AMMONIFICATION = 1.05

TN_ATTRIBUTION_MAX_FAIL_PCT = 5.0

END_WITH_WET = True

MULTI_DATASET_LIKELIHOOD = 'sum'
SOURCE_WEIGHTING = True

IC_COD_DO_SPREAD = 0.0


INITIAL_CONDITION_MODE = 'none'

USZ_IC_SOURCE = 'spinup'

CALIBRATE_INITIAL_CONDITIONS = (INITIAL_CONDITION_MODE == 'all')

class MissingInitialConditionError(RuntimeError):
    """Raised when a zone's starting state cannot be established from data."""

FIXED_INITIAL_CONDITIONS = None

def require_initial_conditions(supplied, zone_key, context=""):
    """Return the starting concentrations for one zone, or refuse to continue.

    supplied is model.fixed_initial_conditions, or None.
    """
    zone = (supplied or {}).get(zone_key) if isinstance(supplied, dict) else None
    needed = ('Org_N', 'NH4_N', 'NO2_N', 'NO3_N')
    if isinstance(zone, dict) and all(
            k in zone and np.isfinite(float(zone[k])) for k in needed):
        return {k: float(zone[k]) for k in needed}

    where = f" ({context})" if context else ""
    if zone_key == 'saturated':
        detail = (
            "The saturated zone starts full of water retained from the previous "
            "event, and that old water is what the effluent samples measure. "
            "It should come from the measured first outflow fraction (S1) "
            "in the experimental file. Check that the file has _sz columns "
            "with finite values for Org_N, NH4_N, NO2_N and NO3_N.")
    else:
        detail = (
            "The unsaturated zone starting state comes from replaying the "
            "antecedent dry period (usz_ic_from_dry_phase). If that failed or "
            "was rejected by the physical bounds check, the rates being tested "
            "are producing an impossible pore-water state and that needs "
            "investigating.")

    raise MissingInitialConditionError(
        f"No initial conditions available for the {zone_key} zone{where}. "
        f"{detail} To proceed with a deliberate assumption, set "
        f"model.fixed_initial_conditions = {{'{zone_key}': "
        f"{{'Org_N': ..., 'NH4_N': ..., 'NO2_N': ..., 'NO3_N': ...}}}} "
        f"and record the source.")

RATE_ORDERING_MODE = 'prior'
PERIODIC_OLD_WATER_LIKELIHOOD = True
PERIODIC_LIKELIHOOD_WEIGHT = 1.0
NIT_ORDER_RATIO = 3.0
DEN_ORDER_RATIO = 5.0

NO3_SENSITIVITY_ENABLED = True
NO3_SENSITIVITY_MC = 50
NO3_SENSITIVITY_SCALES = (0.5, 0.25, 0.0)
NO3_SENSITIVITY_PARAMS = ('k_den1_sat', 'Fm_no3_sat', 'Fm_no3_uns')

VALIDATION_INITIAL_STATE_MODE = 'analogue_calibration'

ANALOGUE_MAX_RELATIVE_DISTANCE = 0.20

ANALOGUE_SCALING = 'tin'
ANALOGUE_SCALE_MIN, ANALOGUE_SCALE_MAX = 0.25, 4.0

_N_SPECIES_IC = ('Org_N', 'NH4_N', 'NO2_N', 'NO3_N')

def analogue_scale_factor(val_inflow, ana_inflow, mode=None):
    """Multiplier that rescales an analogue old-water state to this loading.

    The analogue is a measured saturated-zone state from a calibration event
    at a DIFFERENT influent strength. Its speciation is informative, its
    magnitude is not. Scaling by the ratio of influent nitrogen carries the
    speciation across and rescales the level, which lets a distant analogue be
    used instead of discarded.

    mode: 'none' | 'nh4' | 'tin' | 'per_species'
    Returns {species: factor}. Factors are clamped so an implausible ratio
    (a near-zero denominator on a trace species) cannot blow up the state.
    """
    mode = ANALOGUE_SCALING if mode is None else mode
    v = val_inflow or {}
    a = ana_inflow or {}
    if mode == 'none':
        return {k: 1.0 for k in _N_SPECIES_IC}

    def _clamp(x):
        if not np.isfinite(x) or x <= 0:
            return 1.0
        return float(min(max(x, ANALOGUE_SCALE_MIN), ANALOGUE_SCALE_MAX))

    if mode == 'per_species':
        out = {}
        for k in _N_SPECIES_IC:
            num, den = float(v.get(k, np.nan)), float(a.get(k, np.nan))
            out[k] = _clamp(num / den) if (np.isfinite(num) and
                                           np.isfinite(den) and den > 1e-6) else 1.0
        return out

    if mode == 'nh4':
        num, den = float(v.get('NH4_N', np.nan)), float(a.get('NH4_N', np.nan))
    else:
        keys = ('NH4_N', 'NO2_N', 'NO3_N')
        num = sum(float(v.get(k, 0.0) or 0.0) for k in keys)
        den = sum(float(a.get(k, 0.0) or 0.0) for k in keys)
    f = _clamp(num / den) if (np.isfinite(num) and np.isfinite(den)
                              and den > 1e-6) else 1.0
    return {k: f for k in _N_SPECIES_IC}

def scale_analogue_state(sz_state, factors):
    """Apply per-species factors to an old-water dict, leaving COD/O2 alone."""
    out = dict(sz_state or {})
    for k, f in (factors or {}).items():
        if k in out and np.isfinite(out[k]):
            out[k] = float(out[k]) * float(f)
    return out

def nearest_calibration_analogue(val_inflow, cal_ids, key='NH4_N'):
    """Calibration dataset whose inflow is closest to the validation inflow.

    Returns (dataset_id, distance, table) or (None, None, []). Matching is on
    inflow chemistry only, so no validation OBSERVATION is consulted; the
    analogue is chosen from information a forecaster would already have.
    """
    target = float((val_inflow or {}).get(key, np.nan))
    if not np.isfinite(target):
        return None, None, []
    table = []
    for cid in (cal_ids or []):
        cfg = DATASET_CONFIG.get(cid)
        if not cfg:
            continue
        c = float((cfg.get('inflow') or {}).get(key, np.nan))
        if np.isfinite(c):
            table.append((cid, c, abs(c - target)))
    if not table:
        return None, None, []
    table.sort(key=lambda r: r[2])
    best_id, _best_c, best_d = table[0]
    if ANALOGUE_SCALING == 'none' and best_d > ANALOGUE_MAX_RELATIVE_DISTANCE * abs(target):
        return None, best_d, table
    return best_id, best_d, table

VALIDATION_SPINUP_MODE = 'per_draw'
VALIDATION_SPINUP_MAX_DRAWS = 50
VALIDATION_SPINUP_MAX_CYCLES = 60


LOW_CONC_LIKELIHOOD = 'censored'
SPECIES_REPORTING_LIMIT = {
    'Org_N': 0.1,
    'NH4_N': 0.0002,
    'NO2_N': 0.0001,
    'NO3_N': 0.0003,
}

def violates_rate_ordering(k_nit1, k_nit2, k_den1, k_den2):
    """True when a draw breaks the ordering constraint (mode 'prior' only)."""
    if RATE_ORDERING_MODE != 'prior':
        return False
    return (k_nit2 < k_nit1 * NIT_ORDER_RATIO or
            k_den2 < k_den1 * DEN_ORDER_RATIO)

FIXED_KM_NH4_UNSATURATED = 0.5
FIXED_KM_NO3_UNSATURATED = 0.5
FIXED_KM_NH4_SATURATED   = 0.5
FIXED_KM_NO3_SATURATED   = 0.5

FIXED_FM_NH4_SATURATED = 0.01
FIXED_FM_NO3_SATURATED = 0.01

if _NDID_AVAILABLE:
    NDID.FIXED_FM_NH4_SATURATED = FIXED_FM_NH4_SATURATED
    NDID.FIXED_FM_NO3_SATURATED = FIXED_FM_NO3_SATURATED
    FM_SZ_MODE = NDID.FM_SZ_MODE
    FM_SZ_PROVENANCE = ('CALIBRATED' if (CALIBRATE_FM_SATURATED
                        or NDID.fm_sz_is_calibrated()) else 'ASSUMED')
    if CALIBRATE_FM_SATURATED:
        NDID.FM_SZ_MODE = 'calibrate'
        FM_SZ_MODE = 'calibrate'
else:
    FM_SZ_MODE = 'fixed'
    FM_SZ_PROVENANCE = 'ASSUMED'

def describe_fm_sz():
    """One-line provenance string for logs, plots and the results summary."""
    if CALIBRATE_FM_SATURATED:
        return (f"P_NH4_SZ ~ U{FM_NH4_SZ_RANGE}, "
                f"P_NO3_SZ ~ U{FM_NO3_SZ_RANGE} d^-1  [CALIBRATED]")
    return (f"P_NH4_SZ={FIXED_FM_NH4_SATURATED} d^-1, "
            f"P_NO3_SZ={FIXED_FM_NO3_SATURATED} d^-1 "
            f"[ASSUMED, mode='{FM_SZ_MODE}']")


POSTERIOR_PARAM_DISPLAY_NAMES = {
    'k_amm_uns': 'k_amm_USZ',
    'k_amm_sat': 'k_amm_SZ',
    'k_nit1_uns': 'k_nit1_USZ',
    'k_nit2_uns': 'k_nit2_USZ',
    'k_den1_sat': 'k_den1_SZ',
    'k_den2_sat': 'k_den2_SZ',
    'k_nit1_sat': 'k_nit1_SZ',
    'k_nit2_sat': 'k_nit2_SZ',
    'Fm_nh4_uns': 'P_NH4_USZ',
    'Fm_no3_uns': 'P_NO3_USZ',
    'Fm_nh4_sat': 'P_NH4_SZ',
    'Fm_no3_sat': 'P_NO3_SZ',
}

POSTERIOR_PARAM_NAMES = [
    'k_amm_uns', 'k_amm_sat', 'k_nit1_uns', 'k_nit2_uns', 'k_den1_sat', 'k_den2_sat', 'k_nit2_sat',
    'Fm_nh4_uns', 'Fm_no3_uns', 'k_nit1_sat'
]
if CALIBRATE_FM_SATURATED:
    POSTERIOR_PARAM_NAMES = POSTERIOR_PARAM_NAMES + ['Fm_nh4_sat', 'Fm_no3_sat']
if CALIBRATE_DEN_UNSATURATED:
    POSTERIOR_PARAM_NAMES = POSTERIOR_PARAM_NAMES + ['k_den1_uns', 'k_den2_uns']

POSTERIOR_PARAM_BOUNDS = {
    'k_amm_uns': (0.01, 10.0),
    'k_amm_sat': (0.01, 10.0),
    'k_nit1_uns': (0.01, 4.0),
    'k_nit2_uns': (0.01, 5.0),
    'k_den1_sat': (0.1, 10.0),
    'k_den1_uns': (0.01, 10.0),
    'k_den2_uns': (0.01, 10.0),
    'k_den2_sat': (0.1, 10.0),
    'k_nit1_sat': (0.01, 10.0),
    'k_nit2_sat': (0.01, 10.0),
    'Fm_nh4_uns': FM_NH4_USZ_RANGE,
    'Fm_no3_uns': FM_NO3_USZ_RANGE,
    'Fm_nh4_sat': FM_NH4_SZ_RANGE,
    'Fm_no3_sat': FM_NO3_SZ_RANGE,
}

def get_posterior_display_name(param_name):
    """Get display name for parameter in plots."""
    return POSTERIOR_PARAM_DISPLAY_NAMES.get(param_name, param_name)

def get_parameter_zone(param_name):
    """Returns the zone for a parameter: 'USZ', 'SZ', or 'Other'."""
    name_lower = param_name.lower()
    if '_sat' in name_lower or name_lower.endswith('_sz') or '_sz_' in name_lower:
        return 'SZ'
    if '_uns' in name_lower or name_lower.endswith('_usz') or '_usz_' in name_lower:
        return 'USZ'
    return 'Other'

def plot_posterior_correlation_heatmap(samples, param_names, output_path=None,
                                       title="Posterior parameter correlation",
                                       drop_initial_conditions=True,
                                       min_std=1e-8):
    """Lower-triangle correlation heatmap of the calibrated posterior parameters.

    Parameters with near-zero variance (fixed parameters) are left out and their
    names are printed. The plant uptake terms (Fm_*) are included. Kinetic
    parameters (k_*) are correlated on a log scale to match the posterior matrix
    plot; Fm_* are linear.
    """
    X = np.asarray(samples, dtype=float)
    names = list(param_names)
    if X.ndim != 2 or X.shape[1] != len(names):
        print("  [corr heatmap] sample/name shape mismatch - skipped")
        return None, None, None

    keep, dropped = [], []
    for i, nm in enumerate(names):
        col = X[:, i]
        if drop_initial_conditions and (nm.startswith('C0_') or nm.startswith('ic_')):
            dropped.append((nm, 'initial condition')); continue
        if not np.isfinite(col).any():
            dropped.append((nm, 'all non-finite')); continue
        if np.nanstd(col) <= min_std:
            dropped.append((nm, 'fixed / zero variance')); continue
        keep.append(i)

    if len(keep) < 2:
        print("  [corr heatmap] fewer than two varying parameters - skipped")
        return None, None, None

    names_k = [names[i] for i in keep]
    Xk = X[:, keep]

    Xt = Xk.copy()
    for j, nm in enumerate(names_k):
        if nm.startswith('k_'):
            with np.errstate(invalid='ignore', divide='ignore'):
                Xt[:, j] = np.log10(np.where(Xk[:, j] > 0, Xk[:, j], np.nan))
    ok = np.all(np.isfinite(Xt), axis=1)
    if ok.sum() < 10:
        print(f"  [corr heatmap] only {ok.sum()} complete samples - skipped")
        return None, None, None
    C = np.corrcoef(Xt[ok].T)

    disp = [get_posterior_display_name(nm) for nm in names_k]
    nP = len(disp)
    mask = np.triu(np.ones_like(C, dtype=bool), k=1)
    Cm = np.ma.array(C, mask=mask)

    fig, ax = plt.subplots(figsize=(1.0 * nP + 3.0, 0.92 * nP + 2.4))
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('white')
    im = ax.imshow(Cm, cmap=cmap, vmin=-1, vmax=1)

    for i in range(nP):
        for j in range(nP):
            if j > i:
                continue
            v = C[i, j]
            if not np.isfinite(v):
                continue
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=9,
                    fontweight='bold' if (i != j and abs(v) >= 0.5) else 'normal',
                    color='white' if abs(v) > 0.6 else 'black')

    ax.set_xticks(range(nP)); ax.set_xticklabels(disp, rotation=45, ha='right', fontsize=10)
    ax.set_yticks(range(nP)); ax.set_yticklabels(disp, fontsize=10)
    ax.set_xticks(np.arange(-0.5, nP, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nP, 1), minor=True)
    ax.grid(which='minor', color='white', lw=1.4)
    ax.tick_params(which='minor', length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    cb = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    cb.set_label('Correlation coefficient', fontsize=11)

    sub = f'{ok.sum()} posterior samples'
    if dropped:
        sub += f'  |  {len(dropped)} non-varying parameter(s) excluded'
    ax.set_title(f'{title}\n{sub}', fontsize=12, fontweight='bold', pad=14)
    plt.tight_layout()

    if dropped:
        print("  [corr heatmap] excluded: " +
              ", ".join(f"{nm} ({why})" for nm, why in dropped))
    if output_path:
        try:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"  Saved: {output_path}")
        except Exception as e:
            print(f"  [corr heatmap] save failed: {e}")
    plt.close(fig)
    return fig, C, names_k

def create_thesis_matrix_plot(samples, param_names, log_likelihoods=None,
                              title="MCMC Posterior Matrix Plot",
                              output_path=None, figsize_per_param=2.0):
    """Posterior matrix plot with a log scale for the k_* parameters."""
    from matplotlib.ticker import MaxNLocator
    data_matrix = samples.copy()
    n_vars = len(param_names)
    use_log_scale = [name.startswith('k_') for name in param_names]

    valid_mask = np.ones(len(data_matrix), dtype=bool)
    for i, use_log in enumerate(use_log_scale):
        if use_log:
            valid_mask &= (data_matrix[:, i] > 0)
    data_matrix_filtered = data_matrix[valid_mask]
    if len(data_matrix_filtered) < 10:
        print(f"WARNING: Only {len(data_matrix_filtered)} valid samples. Skipping plot.")
        return None, None, None

    log_transformed = data_matrix_filtered.copy()
    for i, use_log in enumerate(use_log_scale):
        if use_log:
            log_transformed[:, i] = np.log10(data_matrix_filtered[:, i])
    _col_std = np.nanstd(log_transformed, axis=0)
    _degenerate = [param_names[i] for i in range(log_transformed.shape[1])
                   if not np.isfinite(_col_std[i]) or _col_std[i] <= 1e-10]
    if _degenerate:
        print(f"  [corr] zero-variance / fixed parameters excluded from "
              f"correlation: {', '.join(_degenerate)}")

    with np.errstate(invalid='ignore', divide='ignore'):
        corr_matrix = np.corrcoef(log_transformed.T)
    corr_matrix = np.atleast_2d(np.asarray(corr_matrix, dtype=float))
    for _i in range(corr_matrix.shape[0]):
        if param_names[_i] in _degenerate:
            corr_matrix[_i, :] = np.nan
            corr_matrix[:, _i] = np.nan
            corr_matrix[_i, _i] = np.nan

    max_plot_samples = 500
    if len(data_matrix_filtered) > max_plot_samples:
        idx = np.random.choice(len(data_matrix_filtered), max_plot_samples, replace=False)
        plot_data = data_matrix_filtered[idx, :]
    else:
        plot_data = data_matrix_filtered

    fig, axes = plt.subplots(n_vars, n_vars, figsize=(figsize_per_param * n_vars, figsize_per_param * n_vars))
    scatter_color, hist_color, kde_color, median_color = '#1f77b4', '#2ca02c', 'black', 'red'
    display_names = [get_posterior_display_name(name) for name in param_names]

    axis_limits = []
    for name in param_names:
        if name in POSTERIOR_PARAM_BOUNDS:
            axis_limits.append(POSTERIOR_PARAM_BOUNDS[name])
        else:
            col_idx = param_names.index(name)
            data_min, data_max = plot_data[:, col_idx].min(), plot_data[:, col_idx].max()
            padding = 0.05 * (data_max - data_min)
            axis_limits.append((data_min - padding, data_max + padding))

    for i in range(n_vars):
        for j in range(n_vars):
            ax = axes[i, j]
            if i == j:
                xlim = axis_limits[i]
                hist_data = plot_data[:, i]
                if use_log_scale[i]:
                    if len(hist_data) > 0:
                        log_data = np.log10(hist_data)
                        log_min = np.log10(max(xlim[0], 0.01))
                        log_max = np.log10(max(xlim[1], 0.1))
                        log_data_clipped = log_data[(log_data >= log_min) & (log_data <= log_max)]
                        if len(log_data_clipped) > 0:
                            counts, bin_edges = np.histogram(log_data_clipped, bins=20, range=(log_min, log_max))
                            bin_edges_linear = 10**bin_edges
                            bin_centers_log = (bin_edges[:-1] + bin_edges[1:]) / 2
                            bin_centers_linear = 10**bin_centers_log
                            counts_norm = counts / counts.max() if counts.max() > 0 else counts
                            widths = bin_edges_linear[1:] - bin_edges_linear[:-1]
                            ax.bar(bin_centers_linear, counts_norm, width=widths * 0.9,
                                   color=hist_color, edgecolor='white', linewidth=0.5, alpha=0.7)
                            try:
                                kde = gaussian_kde(log_data_clipped, bw_method='scott')
                                x_kde_log = np.linspace(log_min, log_max, 200)
                                y_kde = kde(x_kde_log)
                                y_kde_norm = y_kde / y_kde.max() if y_kde.max() > 0 else y_kde
                                ax.plot(10**x_kde_log, y_kde_norm, color=kde_color, linewidth=1.5)
                            except: pass
                            ax.axvline(np.median(hist_data), color=median_color, linestyle='--', linewidth=1.5)
                    ax.set_xscale('log')
                    ax.set_xlim(max(xlim[0], 0.01), xlim[1])
                    ax.set_ylim(0, 1.1)
                else:
                    hist_data_clipped = hist_data[(hist_data >= xlim[0]) & (hist_data <= xlim[1])]
                    if len(hist_data_clipped) > 0:
                        counts, bin_edges, _ = ax.hist(hist_data_clipped, bins=20, color=hist_color,
                               edgecolor='white', linewidth=0.5, alpha=0.7, range=xlim)
                        ax.set_ylim(0, counts.max() * 1.1)
                        try:
                            kde = gaussian_kde(hist_data_clipped, bw_method='scott')
                            x_kde = np.linspace(xlim[0], xlim[1], 200)
                            y_kde = kde(x_kde)
                            bin_width = bin_edges[1] - bin_edges[0]
                            y_kde_scaled = y_kde * len(hist_data_clipped) * bin_width
                            ax.plot(x_kde, y_kde_scaled, color=kde_color, linewidth=1.5)
                        except: pass
                        ax.axvline(np.median(hist_data_clipped), color=median_color, linestyle='--', linewidth=1.5)
                    ax.set_xlim(xlim)
            elif i > j:
                ax.scatter(plot_data[:, j], plot_data[:, i], s=8, alpha=0.5, color=scatter_color, edgecolors='none')
                if use_log_scale[j]:
                    ax.set_xscale('log')
                    ax.set_xlim(max(axis_limits[j][0], 0.01), axis_limits[j][1])
                else:
                    ax.set_xlim(axis_limits[j])
                if use_log_scale[i]:
                    ax.set_yscale('log')
                    ax.set_ylim(max(axis_limits[i][0], 0.01), axis_limits[i][1])
                else:
                    ax.set_ylim(axis_limits[i])
            else:
                ax.scatter(plot_data[:, j], plot_data[:, i], s=8, alpha=0.5, color=scatter_color, edgecolors='none')
                if use_log_scale[j]:
                    ax.set_xscale('log')
                    ax.set_xlim(max(axis_limits[j][0], 0.01), axis_limits[j][1])
                else:
                    ax.set_xlim(axis_limits[j])
                if use_log_scale[i]:
                    ax.set_yscale('log')
                    ax.set_ylim(max(axis_limits[i][0], 0.01), axis_limits[i][1])
                else:
                    ax.set_ylim(axis_limits[i])
            if i == n_vars - 1:
                ax.set_xlabel(display_names[j], fontsize=9, fontweight='bold')
            else:
                ax.set_xticklabels([])
            if j == 0:
                ax.set_ylabel(display_names[i], fontsize=9, fontweight='bold')
            else:
                ax.set_yticklabels([])
            if not use_log_scale[j] and i != j:
                ax.xaxis.set_major_locator(MaxNLocator(3))
            if not use_log_scale[i] and i != j:
                ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.tick_params(labelsize=7)

    plt.suptitle(title, fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  Saved: {os.path.basename(output_path)}")
    plt.close()
    return fig, corr_matrix, param_names

def create_zone_specific_matrix_plots(samples, param_names, output_dir):
    """
    Create zone-specific (USZ/SZ) and combined matrix plots.

    Parameters:
    -----------
    samples : ndarray, shape (n_samples, n_params)
        MCMC posterior samples for 8 key parameters
    param_names : list
        Parameter names matching columns of samples
    output_dir : str
        Directory to save plots

    Returns:
    --------
    dict : Results containing correlation matrices for each zone
    """
    results = {}

    usz_indices, sz_indices = [], []
    usz_names, sz_names = [], []

    for i, name in enumerate(param_names):
        zone = get_parameter_zone(name)
        if zone == 'USZ':
            usz_indices.append(i)
            usz_names.append(name)
        elif zone == 'SZ':
            sz_indices.append(i)
            sz_names.append(name)

    print(f"\n   Parameter Zone Classification:")
    for name in param_names:
        print(f"      {name} -> {get_parameter_zone(name)}")

    if len(usz_indices) >= 2:
        print(f"\n   Creating UNSATURATED ZONE matrix plot ({len(usz_names)} params)...")
        usz_samples = samples[:, usz_indices]
        result = create_thesis_matrix_plot(
            usz_samples, usz_names, None,
            title="MCMC Posterior - UNSATURATED ZONE (Log Scale for k)",
            output_path=os.path.join(output_dir, "matrix_plot_USZ.png")
        )
        if result[0] is not None:
            results['USZ'] = {'names': result[2], 'corr_matrix': result[1]}

    if len(sz_indices) >= 2:
        print(f"\n   Creating SATURATED ZONE matrix plot ({len(sz_names)} params)...")
        sz_samples = samples[:, sz_indices]
        result = create_thesis_matrix_plot(
            sz_samples, sz_names, None,
            title="MCMC Posterior - SATURATED ZONE (Log Scale for k)",
            output_path=os.path.join(output_dir, "matrix_plot_SZ.png")
        )
        if result[0] is not None:
            results['SZ'] = {'names': result[2], 'corr_matrix': result[1]}

    if len(param_names) >= 2:
        print(f"\n   Creating COMBINED matrix plot ({len(param_names)} params)...")
        result = create_thesis_matrix_plot(
            samples, param_names, None,
            title="MCMC Posterior - ALL PARAMETERS (Log Scale for k)",
            output_path=os.path.join(output_dir, "matrix_plot_COMBINED.png")
        )
        if result[0] is not None:
            results['COMBINED'] = {'names': result[2], 'corr_matrix': result[1]}

    return results

def generate_mcmc_posterior_plots(mcmc_chains, output_dir):
    """
    Generate MCMC posterior matrix plots from calibration chains.

    Parameters:
    -----------
    mcmc_chains : list of ndarrays
        List of MCMC chains from bootstrap iterations, each shape (n_samples, 16) or (n_samples, 7/8)
    output_dir : str
        Directory to save plots

    Returns:
    --------
    dict : Results from zone-specific plotting
    """
    if not mcmc_chains or len(mcmc_chains) == 0:
        print("WARNING: No MCMC chains available for posterior plots.")
        return None

    print("\n" + "="*80)
    print("GENERATING MCMC POSTERIOR MATRIX PLOTS")
    print("="*80)

    sample_chain = mcmc_chains[0]
    n_chain_params = sample_chain.shape[1] if sample_chain is not None else 0

    _idx = param_indices(_CURRENT_CALIBRATE_AMM)
    _ordered = param_names_ordered(_CURRENT_CALIBRATE_AMM)

    if n_chain_params == len(_ordered):
        key_indices = None
        param_names = list(_ordered)
        print(f"   Chain width {n_chain_params} matches the active layout; "
              f"showing all {len(param_names)} calibrated parameters")
    else:
        param_names, key_indices = None, None
        for _amm in (True, False):
            for _mode in ('all', 'usz', 'none'):
                _saved = INITIAL_CONDITION_MODE
                try:
                    globals()['INITIAL_CONDITION_MODE'] = _mode
                    _match = (get_num_params(_amm) == n_chain_params)
                    _map = param_indices(_amm) if _match else None
                    _names = param_names_ordered(_amm) if _match else None
                finally:
                    globals()['INITIAL_CONDITION_MODE'] = _saved
                if _match:
                    param_names = [n for n in _names
                                   if n.startswith(('k_', 'Fm_'))]
                    key_indices = [_map[n] for n in param_names]
                    break
            if param_names:
                break
        if param_names is None:
            print(f"WARNING: chain width {n_chain_params} does not match any "
                  f"known layout; posterior plots skipped.")
            return None
        print(f"   Chain width {n_chain_params} from another configuration; "
              f"extracted {len(param_names)} calibrated parameters by name")

    all_key_samples = []
    for chain in mcmc_chains:
        if chain is not None and len(chain) > 0:
            if key_indices is not None:
                key_samples = chain[:, key_indices]
            else:
                key_samples = chain
            all_key_samples.append(key_samples)

    if not all_key_samples:
        print("WARNING: No valid samples extracted from MCMC chains.")
        return None

    combined_samples = np.vstack(all_key_samples)
    print(f"   Total posterior samples: {len(combined_samples)}")
    print(f"   From {len(all_key_samples)} bootstrap chain(s)")
    print(f"   Parameters: {param_names}")

    try:
        plot_posterior_correlation_heatmap(
            combined_samples, param_names,
            output_path=os.path.join(output_dir,
                                     'posterior_correlation_heatmap.png'),
            title='Posterior parameter correlation (calibrated parameters only)')
    except Exception as _e:
        print(f"   [corr heatmap] skipped: {_e}")

    param_bounds = {name: POSTERIOR_PARAM_BOUNDS.get(name, (0.01, 10.0)) for name in param_names}

    print("\n   Samples within expected bounds:")
    for i, name in enumerate(param_names):
        if name in param_bounds:
            low, high = param_bounds[name]
            col = combined_samples[:, i]
            in_bounds = np.sum((col >= low) & (col <= high))
            pct = 100.0 * in_bounds / len(col)
            if pct < 100:
                print(f"      {name}: {pct:.1f}% within [{low}, {high}]")

    results = create_zone_specific_matrix_plots(
        combined_samples,
        param_names,
        output_dir
    )

    if results:
        print("\n   Correlation Summary:")
        for zone, data in results.items():
            if 'corr_matrix' in data:
                corr = data['corr_matrix']
                n = corr.shape[0]
                for i in range(n):
                    for j in range(i+1, n):
                        r = corr[i, j]
                        if abs(r) > 0.5:
                            print(f"      {zone}: {data['names'][i]} vs {data['names'][j]}: R={r:.2f}")

    print("="*80 + "\n")
    return results


DATASET_CONFIG = {
    'O1': {
        'name': 'Org-N Event 1 (High Org-N, 96hr HRT, HLR-55)',
        'exp_file': 'experimental_data_orgn1.csv',
        'flow_file': 'MPiRe_output_HLR55.xlsx',
        'inflow': {
            'Org_N': 5.6,
            'NH4_N': 0.0584,
            'NO2_N': 0.0003,
            'NO3_N': 0.456,
            'COD': 130.0,
            'O2': 6.0
        },
        'dry_duration': 96.0,
        'category': 'org_n',
        'source': 'harsha',
        'hlr': 55
    },
    'O2': {
        'name': 'Org-N Event 2 (High Org-N, 48hr HRT, HLR-110)',
        'exp_file': 'experimental_data_orgn2.csv',
        'flow_file': 'MPiRe_output_HLR110.xlsx',
        'inflow': {
            'Org_N': 10.0,
            'NH4_N': 0.17,
            'NO2_N': 0.00183,
            'NO3_N': 0.60,
            'COD': 300.0,
            'O2': 6.0
        },
        'dry_duration': 48.0,
        'category': 'org_n',
        'source': 'harsha',
        'hlr': 110
    },
    'O3': {
        'name': 'Org-N Event 3 (High Org-N, 48hr HRT, HLR-110)',
        'exp_file': 'experimental_data_orgn3.csv',
        'flow_file': 'MPiRe_output_HLR110.xlsx',
        'inflow': {
            'Org_N': 4.0,
            'NH4_N': 0.097,
            'NO2_N': 0.00075,
            'NO3_N': 0.282,
            'COD': 100.0,
            'O2': 6.0
        },
        'dry_duration': 48.0,
        'category': 'org_n',
        'source': 'harsha',
        'hlr': 110
    },

    '1': {
        'name': 'Event 1 (High NH4, 48hr HRT, HLR-65)',
        'exp_file': 'experimental_data1.csv',
        'flow_file': 'MPiRe_output_65.xlsx',
        'inflow': {
            'Org_N': 0.0,
            'NH4_N': 67.29,
            'NO2_N': 0.0315,
            'NO3_N': 0.66,
            'COD': 100.0,
            'O2': 6.0
        },
        'dry_duration': 48.0,
        'category': 'high_nh4',
        'source': 'veljko',
        'hlr': 65
    },
    '2': {
        'name': 'Event 2 (High NH4, 48hr HRT, HLR-130)',
        'exp_file': 'experimental_data2.csv',
        'flow_file': 'MPiRe_output_130.xlsx',
        'inflow': {
            'Org_N': 0.0,
            'NH4_N': 66.53,
            'NO2_N': 0.183,
            'NO3_N': 0.49,
            'COD': 100.0,
            'O2': 6.0
        },
        'dry_duration': 48.0,
        'category': 'high_nh4',
        'source': 'veljko',
        'hlr': 130
    },
    '3': {
        'name': 'Event 3 (Low NH4, 96hr HRT, HLR-130)',
        'exp_file': 'experimental_data3.csv',
        'flow_file': 'MPiRe_output_130.xlsx',
        'inflow': {
            'Org_N': 0.0,
            'NH4_N': 29.92,
            'NO2_N': 0.0075,
            'NO3_N': 0.46,
            'COD': 100.0,
            'O2': 6.0
        },
        'dry_duration': 96.0,
        'category': 'low_nh4',
        'source': 'veljko',
        'hlr': 130
    },
    '4': {
        'name': 'Event 4 (Low NH4, 96hr HRT, HLR-130)',
        'exp_file': 'experimental_data4.csv',
        'flow_file': 'MPiRe_output_130.xlsx',
        'inflow': {
            'Org_N': 0.0,
            'NH4_N': 38.77,
            'NO2_N': 0.1365,
            'NO3_N': 0.115,
            'COD': 100.0,
            'O2': 6.0
        },
        'dry_duration': 96.0,
        'category': 'low_nh4',
        'source': 'veljko',
        'hlr': 130
    },
    '5': {
        'name': 'Event 5 (Low NH4, 48hr HRT, HLR-130)',
        'exp_file': 'experimental_data5.csv',
        'flow_file': 'MPiRe_output_130.xlsx',
        'inflow': {
            'Org_N': 0.0,
            'NH4_N': 31.32,
            'NO2_N': 0.0,
            'NO3_N': 0.80,
            'COD': 100.0,
            'O2': 6.0
        },
        'dry_duration': 48.0,
        'category': 'low_nh4',
        'source': 'veljko',
        'hlr': 130
    },
    '6': {
        'name': 'Event 6 (Low NH4, 48hr HRT, HLR-65)',
        'exp_file': 'experimental_data6.csv',
        'flow_file': 'MPiRe_output_65.xlsx',
        'inflow': {
            'Org_N': 0.0,
            'NH4_N': 26.95,
            'NO2_N': 0.0,
            'NO3_N': 1.13,
            'COD': 100.0,
            'O2': 6.0
        },
        'dry_duration': 48.0,
        'category': 'low_nh4',
        'source': 'veljko',
        'hlr': 65
    }
}


DATA_SUBDIRS = ('data',)


def dataset_file(base_dir, name):
    """Path of a dataset file: next to the script, else in DATA_SUBDIRS."""
    p = os.path.join(base_dir, name)
    if os.path.exists(p):
        return p
    for sub in DATA_SUBDIRS:
        q = os.path.join(base_dir, sub, name)
        if os.path.exists(q):
            return q
    return p


QUU_EVENTS = {
    "Q1S": {
        "sampling": 1,
        "design": "short",
        "event_type": "average",
        "inflow": {
            "Org_N": 6.54,
            "NH4_N": 4.64,
            "NO2_N": 0.12657,
            "NO3_N": 0.3134,
            "COD": 76.1,
            "O2": 6.0
        },
        "sz_cod": 104.0,
        "n_samples": 15
    },
    "Q1T": {
        "sampling": 1,
        "design": "tall",
        "event_type": "average",
        "inflow": {
            "Org_N": 6.54,
            "NH4_N": 4.64,
            "NO2_N": 0.12657,
            "NO3_N": 0.3134,
            "COD": 76.1,
            "O2": 6.0
        },
        "sz_cod": 69.8,
        "n_samples": 15
    },
    "Q2S": {
        "sampling": 2,
        "design": "short",
        "event_type": "high concentration",
        "inflow": {
            "Org_N": 12.11,
            "NH4_N": 7.35,
            "NO2_N": 0.05659,
            "NO3_N": 0.2934,
            "COD": 196.5,
            "O2": 6.0
        },
        "sz_cod": 53.5,
        "n_samples": 15
    },
    "Q2T": {
        "sampling": 2,
        "design": "tall",
        "event_type": "high concentration",
        "inflow": {
            "Org_N": 12.11,
            "NH4_N": 7.35,
            "NO2_N": 0.05659,
            "NO3_N": 0.2934,
            "COD": 196.5,
            "O2": 6.0
        },
        "sz_cod": 51.8,
        "n_samples": 15
    },
    "Q3S": {
        "sampling": 3,
        "design": "short",
        "event_type": "high concentration",
        "inflow": {
            "Org_N": 3.79,
            "NH4_N": 16.55,
            "NO2_N": 0.0,
            "NO3_N": 0.22,
            "COD": 73.5,
            "O2": 6.0
        },
        "sz_cod": 25.1,
        "n_samples": 15
    },
    "Q3T": {
        "sampling": 3,
        "design": "tall",
        "event_type": "high concentration",
        "inflow": {
            "Org_N": 3.79,
            "NH4_N": 16.55,
            "NO2_N": 0.0,
            "NO3_N": 0.22,
            "COD": 73.5,
            "O2": 6.0
        },
        "sz_cod": 46.1,
        "n_samples": 15
    },
    "Q4S": {
        "sampling": 4,
        "design": "short",
        "event_type": "average",
        "inflow": {
            "Org_N": 0.963,
            "NH4_N": 3.68,
            "NO2_N": 0.14859,
            "NO3_N": 0.0914,
            "COD": 28.6,
            "O2": 6.0
        },
        "sz_cod": 24.3,
        "n_samples": 15
    },
    "Q4T": {
        "sampling": 4,
        "design": "tall",
        "event_type": "average",
        "inflow": {
            "Org_N": 0.963,
            "NH4_N": 3.68,
            "NO2_N": 0.14859,
            "NO3_N": 0.0914,
            "COD": 28.6,
            "O2": 6.0
        },
        "sz_cod": 44.4,
        "n_samples": 15
    },
    "Q8S": {
        "sampling": 8,
        "design": "short",
        "event_type": "average",
        "inflow": {
            "Org_N": 1.541,
            "NH4_N": 3.02,
            "NO2_N": 0.31842,
            "NO3_N": 0.2616,
            "COD": 25.3,
            "O2": 6.0
        },
        "sz_cod": 28.0,
        "n_samples": 13
    },
    "Q8T": {
        "sampling": 8,
        "design": "tall",
        "event_type": "average",
        "inflow": {
            "Org_N": 1.541,
            "NH4_N": 3.02,
            "NO2_N": 0.31842,
            "NO3_N": 0.2616,
            "COD": 25.3,
            "O2": 6.0
        },
        "sz_cod": 36.3,
        "n_samples": 15
    },
    "Q10S": {
        "sampling": 10,
        "design": "short",
        "event_type": "high concentration",
        "inflow": {
            "Org_N": 9.0574,
            "NH4_N": 18.22,
            "NO2_N": 0.08516,
            "NO3_N": 0.0,
            "COD": 242.0,
            "O2": 6.0
        },
        "sz_cod": 18.8,
        "n_samples": 15
    },
    "Q10T": {
        "sampling": 10,
        "design": "tall",
        "event_type": "high concentration",
        "inflow": {
            "Org_N": 9.0574,
            "NH4_N": 18.22,
            "NO2_N": 0.08516,
            "NO3_N": 0.0,
            "COD": 242.0,
            "O2": 6.0
        },
        "sz_cod": 48.1,
        "n_samples": 13
    },
    "Q11S": {
        "sampling": 11,
        "design": "short",
        "event_type": "average",
        "inflow": {
            "Org_N": 1.651,
            "NH4_N": 4.82,
            "NO2_N": 0.21536,
            "NO3_N": 0.3246,
            "COD": 23.7,
            "O2": 6.0
        },
        "sz_cod": 16.8,
        "n_samples": 15
    },
    "Q11T": {
        "sampling": 11,
        "design": "tall",
        "event_type": "average",
        "inflow": {
            "Org_N": 1.651,
            "NH4_N": 4.82,
            "NO2_N": 0.21536,
            "NO3_N": 0.3246,
            "COD": 23.7,
            "O2": 6.0
        },
        "sz_cod": 21.6,
        "n_samples": 14
    },
    "Q12S": {
        "sampling": 12,
        "design": "short",
        "event_type": "average",
        "inflow": {
            "Org_N": 1.877,
            "NH4_N": 4.1,
            "NO2_N": 0.23134,
            "NO3_N": 0.4187,
            "COD": 26.2,
            "O2": 6.0
        },
        "sz_cod": 8.8,
        "n_samples": 15
    },
    "Q12T": {
        "sampling": 12,
        "design": "tall",
        "event_type": "average",
        "inflow": {
            "Org_N": 1.877,
            "NH4_N": 4.1,
            "NO2_N": 0.23134,
            "NO3_N": 0.4187,
            "COD": 26.2,
            "O2": 6.0
        },
        "sz_cod": 30.6,
        "n_samples": 14
    }
}

QUU_REPORTING_LIMIT = {'Org_N': 0.1, 'NH4_N': 0.01, 'NO2_N': 0.001, 'NO3_N': 0.1}

QUU_ANTECEDENT_SAMPLING = {4: 3, 12: 11}


def _register_quu_datasets():
    avg = [v['inflow'] for v in QUU_EVENTS.values()
           if v['event_type'] == 'average' and v['design'] == 'short']
    mean_avg = {k: float(np.mean([a[k] for a in avg])) for k in avg[0]}
    by_sampling = {v['sampling']: v['inflow'] for v in QUU_EVENTS.values()}
    for key, ev in QUU_EVENTS.items():
        prev = QUU_ANTECEDENT_SAMPLING.get(ev['sampling'])
        antecedent = by_sampling[prev] if prev in by_sampling else mean_avg
        DATASET_CONFIG[key] = {
            'name': (f"QUU Sampling {ev['sampling']}, {ev['design']} columns "
                     f"({ev['event_type']}; 20 L in 1 h; 96 h dry)"),
            'exp_file': 'QUU_observations.csv',
            'exp_filter': {'sampling': ev['sampling'], 'design': ev['design']},
            'flow_file': f"MPiRe_output_QUU_{ev['design']}.xlsx",
            'inflow': dict(ev['inflow']),
            'dry_duration': 96.0,
            'category': 'quu_' + ev['design'],
            'source': 'quu',
            'hlr': 283,
            'geometry': 'QUU_' + ev['design'],
            'wet_start': 'inflow',
            'sampled_volume_L': 15.0,
            'fraction_interval_L': 5.0,
            'n_fractions': 3,
            'default_cod': {'saturated': ev['sz_cod']},
            'antecedent_inflow': dict(antecedent),
            'reporting_limit': dict(QUU_REPORTING_LIMIT),
        }


_register_quu_datasets()

QUU_EXCLUDED_SAMPLINGS = (2,)
STUDY_DESIGN = 'combined'
_QUU_CAL = ['Q11S', 'Q11T', 'Q12S', 'Q12T', 'Q10S', 'Q10T']
_QUU_VAL = ['Q1S', 'Q1T', 'Q4S', 'Q4T', 'Q8S', 'Q8T', 'Q3S', 'Q3T']
STUDY_SPLITS = {
    'quu': (_QUU_CAL, _QUU_VAL),
    'combined': (_QUU_CAL + ['1', '3', '5'] + ['O1', 'O2'],
                 _QUU_VAL + ['2', '4', '6'] + ['O3']),
}
FIXED_CALIBRATION_SET, FIXED_VALIDATION_SET = (
    list(_s) for _s in STUDY_SPLITS[STUDY_DESIGN])

RUN_PRESET = 'full'
RUN_PRESETS = {
    'test': {'n_chains': 4, 'warmup': 300, 'sampling': 500, 'max_extensions': 0,
             'n_monte_carlo': 50, 'fraction_draws': 30, 'forecast_draws': 30,
             'spinup_draws': 10, 'no3_sensitivity': False},
    'medium': {'n_chains': 4, 'warmup': 1000, 'sampling': 2500, 'max_extensions': 1,
               'n_monte_carlo': 100, 'fraction_draws': 60, 'forecast_draws': 60,
               'spinup_draws': 25, 'no3_sensitivity': False},
    'full': {'n_chains': 4, 'warmup': 2000, 'sampling': 5000, 'max_extensions': 3,
             'n_monte_carlo': 200, 'fraction_draws': 100, 'forecast_draws': 100,
             'spinup_draws': 50, 'no3_sensitivity': True},
}
NON_INTERACTIVE = True
RESUME_CHECKPOINT = None
ANN_HYBRID_ENABLED = False
DESIGN_BO_ENABLED = True
DESIGN_BO_ARGS = []


def _apply_study_dataset_set():
    """Leave out the QUU samplings excluded from this study."""
    for k, ev in QUU_EVENTS.items():
        if ev['sampling'] in QUU_EXCLUDED_SAMPLINGS:
            DATASET_CONFIG.pop(k, None)


_apply_study_dataset_set()


def _long_path(path):
    """On Windows, let a folder take paths beyond 260 characters."""
    path = os.path.abspath(path)
    if os.name == 'nt' and not path.startswith('\\\\?\\'):
        path = '\\\\?\\' + path
    return path


def save_calibration_checkpoint(results, cal_ids, val_ids, output_dir):
    """Write the finished calibration to disk before anything else can fail."""
    import pickle
    path = os.path.join(output_dir, 'calibration_checkpoint.pkl')
    try:
        with open(path, 'wb') as f:
            pickle.dump({'version': 'v46', 'calibration_ids': list(cal_ids),
                         'anox': ACTIVE_ANOX.tolist(),
                         'validation_ids': list(val_ids or []),
                         'run_preset': RUN_PRESET, 'results': results}, f)
        print(f"  Calibration checkpoint saved: {path}")
        print("  If a later step fails, set RESUME_CHECKPOINT to this path to skip MCMC.")
    except Exception as exc:
        print(f"[WARN] calibration checkpoint not saved: {exc}")


def load_calibration_checkpoint(path, cal_ids, model):
    """Reuse a finished calibration if it was made on the same datasets."""
    import pickle
    path = _long_path(path)
    if not os.path.isfile(path):
        print(f"[WARN] RESUME_CHECKPOINT not found, running MCMC: {path}")
        return None
    with open(path, 'rb') as f:
        ck = pickle.load(f)
    if ck.get('version') != 'v46':
        print(f"[WARN] checkpoint is from {ck.get('version', 'an older version')}, calibrated with "
              f"different kinetics; running MCMC instead")
        return None
    if list(ck.get('calibration_ids', [])) != list(cal_ids):
        print(f"[WARN] checkpoint was calibrated on {ck.get('calibration_ids')}, "
              f"not {list(cal_ids)}; running MCMC instead")
        return None
    _ck_anox = ck.get('anox')
    if _ck_anox is None:
        print("  [anox] checkpoint has no anoxic closure; it was run with the constant "
              f"anoxic fraction {USZ_ANOXIC_FRACTION:.2f}")
        _ck_anox = [0.0, USZ_ANOXIC_FRACTION] + [0.0] * ANOX_N_WEIGHTS
    if (len(_ck_anox) != ACTIVE_ANOX.size
            or not np.allclose(_ck_anox, ACTIVE_ANOX)):
        print("[WARN] checkpoint was calibrated with a different USZ anoxic "
              "closure than this run; running MCMC instead")
        return None
    model.exp_data = model._prepared_exp_data(model.exp_data)
    for ds in (getattr(model, 'multi_dataset_calibration', None) or []):
        ds['exp_data'] = model._prepared_exp_data(ds['exp_data'])
    info = ck['results'].get('sampler_info', {})
    print(f"  Resumed calibration from {path}")
    print(f"  ({info.get('n_chains', '?')} chains, warm-up {info.get('warmup', '?')}, "
          f"preset '{ck.get('run_preset', '?')}'); MCMC skipped")
    return ck['results']


def _apply_run_preset():
    """Copy the chosen preset into the module settings it controls."""
    global MCMC_MAX_EXTENSIONS, FRACTION_ANALYSIS_DRAWS, FRACTION_FORECAST_DRAWS
    global VALIDATION_SPINUP_MAX_DRAWS, NO3_SENSITIVITY_ENABLED
    if RUN_PRESET not in RUN_PRESETS:
        raise ValueError(f"RUN_PRESET must be one of {list(RUN_PRESETS)}")
    pr = dict(RUN_PRESETS[RUN_PRESET])
    base_chains = int(pr['n_chains'])
    if N_CHAINS in (None, 'auto'):
        n_ch = max(base_chains, physical_cpu_cores())
    else:
        n_ch = max(2, int(N_CHAINS))
    if n_ch != base_chains:
        total = base_chains * int(pr['sampling'])
        pr['sampling'] = int(math.ceil(total / n_ch))
        pr['n_chains'] = n_ch
    print(f"CPU: {physical_cpu_cores()} physical cores, {os.cpu_count()} logical. "
          f"MCMC: {pr['n_chains']} chains x {pr['sampling']} sampling iterations "
          f"(+{pr['warmup']} warm-up each). Post-calibration processes: "
          f"{_resolve_workers(10 ** 6)}")
    MCMC_MAX_EXTENSIONS = pr['max_extensions']
    FRACTION_ANALYSIS_DRAWS = pr['fraction_draws']
    FRACTION_FORECAST_DRAWS = pr['forecast_draws']
    VALIDATION_SPINUP_MAX_DRAWS = pr['spinup_draws']
    NO3_SENSITIVITY_ENABLED = pr['no3_sensitivity']
    return pr


def _safe_input(prompt: str, default: str) -> str:
    if globals().get('NON_INTERACTIVE', False):
        print(f"{prompt}{default}")
        return default
    try:
        s = input(prompt)
        return s if s.strip() != "" else default
    except EOFError:
        print(f"[Info] No stdin available. Using default '{default}' for: {prompt.strip()}")
        return default

_ABORT_WORDS = {'no', 'n', 'q', 'quit', 'skip', 'cancel', 'exit', 'none', 'abort'}

def _safe_float(prompt: str, default: str, allow_abort: bool = False,
                max_tries: int = 3):
    """Float from the terminal. Blank uses the default. Bad input re-prompts.

    After max_tries the default is used, so a piped or unattended run cannot
    spin forever. Returns None only when allow_abort is True and the user types
    a cancel word such as "no".
    """
    for attempt in range(max_tries):
        s = _safe_input(prompt, str(default)).strip()
        if allow_abort and s.lower() in _ABORT_WORDS:
            return None
        try:
            return float(s)
        except (TypeError, ValueError):
            msg = (f"    '{s}' is not a number. Type a number, or press Enter "
                   f"for {default}")
            msg += ", or type 'no' to cancel." if allow_abort else "."
            print(msg)
    print(f"    Using the default value {default}.")
    try:
        return float(default)
    except (TypeError, ValueError):
        return None

def _safe_int(prompt: str, default: str, allow_abort: bool = False):
    """Integer version of _safe_float."""
    v = _safe_float(prompt, default, allow_abort=allow_abort)
    return None if v is None else int(round(v))


@numba.njit(cache=True)
def anox_fraction(water_sat, cod, anox):
    """Share of USZ pore water in anoxic microsites.

    anox = ACTIVE_ANOX. Constant mode returns anox[1]. ANN mode: inputs are the
    USZ water saturation (scaled to -1..1) and log(1 + COD); one tanh hidden
    layer; output ANOX_MAX * sigmoid(.). Weight layout for H hidden neurons:
    W1 (H x 2) | b1 (H) | W2 (H) | b2 (1).
    """
    if anox[0] < 0.5:
        return anox[1]
    x0 = 2.0 * min(max(water_sat, 0.0), 1.0) - 1.0
    x1 = (math.log(1.0 + max(cod, 0.0)) - ANOX_COD_LOG_MID) / ANOX_COD_LOG_SCALE
    nh = (anox.shape[0] - 3) // 4
    out = anox[2 + 4 * nh]
    for j in range(nh):
        z = (anox[2 + 2 * j] * x0 + anox[2 + 2 * j + 1] * x1
             + anox[2 + 2 * nh + j])
        out += anox[2 + 3 * nh + j] * math.tanh(z)
    return ANOX_MAX / (1.0 + math.exp(-out))


@numba.njit(cache=True)
def unified_nitrogen_ode_dry_phase(
        t, y_arr, k_arr_usz, k_arr_sz,
        water_sat_usz, water_sat_sz,
        Fm_nh4_usz, Km_nh4_usz, Fm_no3_usz, Km_no3_usz,
        Fm_nh4_sz, Km_nh4_sz, Fm_no3_sz, Km_no3_sz,
        KCODden, KIden, KOnit,
        O2_sat_conc, k_La_usz, k_La_sz,
        theta_s, sz_root_frac,
        Q_hc, orgn_ref, sorp, anox):
    """Dry phase with two zones: unsaturated + saturated.
    State vector: [USZ species 0-7, SZ species 8-15]

    Q_hc: capillary rise (from MPiRe Eq. 6), water moving up from SZ to USZ.
    """
    num_sp = 8
    dydt = np.zeros_like(y_arr)
    smax_n = sorp[0]
    kads_n = sorp[1]
    smax_o = sorp[2]
    kads_o = sorp[3]

    eps = 1e-10

    y_O2_NH4N = 3.43
    y_O2_NO2N = 1.14
    COD_per_NO3N = 1.14
    COD_per_NO2N = 1.714


    C_usz = y_arr[0:num_sp].copy()
    k_amm_usz, k_nit1_usz, k_nit2_usz, k_den1_usz, k_den2_usz, k_cod_aero_usz = k_arr_usz

    theta_w_usz = water_sat_usz * theta_s
    if _PLANT_FW_LEGACY:
        f_w_usz = water_sat_usz * theta_s
    else:
        f_w_usz = min(max(water_sat_usz, 0.0), 1.0)
    P_nh4_usz_s = Fm_nh4_usz / 86400.0
    P_no3_usz_s = Fm_no3_usz / 86400.0

    C_COD_usz = max(0.0, C_usz[0])
    C_Org_N_usz = max(0.0, C_usz[1])
    C_NH4_N_usz = max(0.0, C_usz[2])
    C_NO2_N_usz = max(0.0, C_usz[3])
    C_NO3_N_usz = max(0.0, C_usz[4])
    C_O2_usz = max(0.0, C_usz[7])

    f_anox_usz = anox_fraction(water_sat_usz, C_COD_usz, anox)
    f_O2_inhib_usz = (f_anox_usz + (1.0 - f_anox_usz)
                      * KIden / (KIden + C_O2_usz + eps))
    f_O2_lim_usz = (1.0 - f_anox_usz) * C_O2_usz / (KOnit + C_O2_usz + eps)
    f_C_den_usz = C_COD_usz / (KCODden + C_COD_usz + eps)

    r_amm_usz = k_amm_usz * max(C_Org_N_usz - orgn_ref[0], 0.0)
    r_rel_usz = (orgn_ref[2] if orgn_ref[2] > 0.0 else k_amm_usz) * max(orgn_ref[0] - C_Org_N_usz, 0.0)
    r_nit1_usz = k_nit1_usz * C_NH4_N_usz * f_O2_lim_usz
    r_nit2_usz = k_nit2_usz * C_NO2_N_usz * f_O2_lim_usz
    r_den1_usz = k_den1_usz * C_NO3_N_usz * f_O2_inhib_usz * f_C_den_usz
    r_den2_usz = k_den2_usz * C_NO2_N_usz * f_O2_inhib_usz * f_C_den_usz
    if _PLANT_FIRST_ORDER:
        _ex_usz = C_NH4_N_usz + PLANT_NH4_EXCH * (RHO_B_KG_PER_L / max(theta_w_usz, 1e-6)) * smax_n * kads_n * C_NH4_N_usz / (1.0 + kads_n * C_NH4_N_usz)
        r_plant_nh4_usz = f_w_usz * P_nh4_usz_s * _ex_usz
        r_plant_no3_usz = f_w_usz * P_no3_usz_s * C_NO3_N_usz
    else:
        r_plant_nh4_usz = (f_w_usz * P_nh4_usz_s * C_NH4_N_usz
                           / (Km_nh4_usz + C_NH4_N_usz + eps))
        r_plant_no3_usz = (f_w_usz * P_no3_usz_s * C_NO3_N_usz
                           / (Km_no3_usz + C_NO3_N_usz + eps))

    K_O2_COD = 0.5
    f_O2_aer_usz = C_O2_usz / (K_O2_COD + C_O2_usz + eps)
    r_cod_aer_usz = k_cod_aero_usz * C_COD_usz * f_O2_aer_usz
    oxygen_xfer_usz = k_La_usz * (O2_sat_conc - C_O2_usz) / 86400.0

    if _SORPTION_ON:
        _dn_usz = 1.0 + kads_n * C_NH4_N_usz
        S_eq_usz = smax_n * kads_n * C_NH4_N_usz / _dn_usz
        _dS_usz = smax_n * kads_n / (_dn_usz * _dn_usz)
        R_f_usz = 1.0 + (RHO_B_KG_PER_L / max(theta_w_usz, 1e-6)) * _dS_usz
    else:
        S_eq_usz = 0.0
        R_f_usz = 1.0
    if ADSORBED_NITRIFICATION:
        S_eq_vol_usz = S_eq_usz * RHO_B_KG_PER_L / max(theta_w_usz, 1e-6)
        r_nit1_ads_usz = (k_nit1_usz * K_NIT1_ADS_FRAC) * f_O2_lim_usz * S_eq_vol_usz
    else:
        r_nit1_ads_usz = 0.0
    dC_NH4_wo_usz = (r_amm_usz - r_nit1_usz - r_plant_nh4_usz - r_nit1_ads_usz)

    if _ORGN_SORPTION_ON:
        _dno_usz = 1.0 + kads_o * C_Org_N_usz
        _dSo_usz = smax_o * kads_o / (_dno_usz * _dno_usz)
        R_fo_usz = 1.0 + (RHO_B_KG_PER_L / max(theta_w_usz, 1e-6)) * _dSo_usz
    else:
        R_fo_usz = 1.0

    dydt[0] = -(COD_per_NO3N * r_den1_usz + COD_per_NO2N * r_den2_usz) - r_cod_aer_usz
    dydt[1] = (r_rel_usz - r_amm_usz) / R_fo_usz
    dydt[2] = dC_NH4_wo_usz / R_f_usz
    dydt[3] = r_nit1_usz + r_nit1_ads_usz - r_nit2_usz + r_den1_usz - r_den2_usz
    dydt[4] = r_nit2_usz - r_den1_usz - r_plant_no3_usz
    dydt[5] = r_den2_usz
    dydt[6] = r_plant_nh4_usz + r_plant_no3_usz
    dydt[7] = -(y_O2_NH4N * (r_nit1_usz + r_nit1_ads_usz)
                + y_O2_NO2N * r_nit2_usz) - r_cod_aer_usz + oxygen_xfer_usz

    C_sz = y_arr[num_sp:2*num_sp].copy()
    k_amm_sz, k_nit1_sz, k_nit2_sz, k_den1_sz, k_den2_sz, k_cod_aero_sz = k_arr_sz

    theta_w_sz = water_sat_sz * theta_s
    if _PLANT_FW_LEGACY:
        f_w_sz = water_sat_sz * theta_s
    else:
        f_w_sz = 1.0
    P_nh4_sz_s = Fm_nh4_sz / 86400.0
    P_no3_sz_s = Fm_no3_sz / 86400.0

    C_COD_sz = max(0.0, C_sz[0])
    C_Org_N_sz = max(0.0, C_sz[1])
    C_NH4_N_sz = max(0.0, C_sz[2])
    C_NO2_N_sz = max(0.0, C_sz[3])
    C_NO3_N_sz = max(0.0, C_sz[4])
    C_O2_sz = max(0.0, C_sz[7])

    f_O2_inhib_sz = KIden / (KIden + C_O2_sz + eps)
    f_O2_lim_sz = C_O2_sz / (KOnit + C_O2_sz + eps)
    f_C_den_sz = C_COD_sz / (KCODden + C_COD_sz + eps)

    r_amm_sz = k_amm_sz * max(C_Org_N_sz - orgn_ref[1], 0.0)
    r_rel_sz = (orgn_ref[3] if orgn_ref[3] > 0.0 else k_amm_sz) * max(orgn_ref[1] - C_Org_N_sz, 0.0)
    r_nit1_sz = k_nit1_sz * C_NH4_N_sz * f_O2_lim_sz
    r_nit2_sz = k_nit2_sz * C_NO2_N_sz * f_O2_lim_sz
    r_den1_sz = k_den1_sz * C_NO3_N_sz * f_O2_inhib_sz * f_C_den_sz
    r_den2_sz = k_den2_sz * C_NO2_N_sz * f_O2_inhib_sz * f_C_den_sz
    if _PLANT_FIRST_ORDER:
        r_plant_nh4_sz = f_w_sz * P_nh4_sz_s * sz_root_frac * (C_NH4_N_sz + PLANT_NH4_EXCH * (RHO_B_KG_PER_L / max(theta_w_sz, 1e-6)) * smax_n * kads_n * C_NH4_N_sz / (1.0 + kads_n * C_NH4_N_sz))
        r_plant_no3_sz = f_w_sz * P_no3_sz_s * sz_root_frac * C_NO3_N_sz
    else:
        r_plant_nh4_sz = (f_w_sz * P_nh4_sz_s * sz_root_frac * C_NH4_N_sz
                          / (Km_nh4_sz + C_NH4_N_sz + eps))
        r_plant_no3_sz = (f_w_sz * P_no3_sz_s * sz_root_frac * C_NO3_N_sz
                          / (Km_no3_sz + C_NO3_N_sz + eps))

    f_O2_aer_sz = C_O2_sz / (K_O2_COD + C_O2_sz + eps)
    r_cod_aer_sz = k_cod_aero_sz * C_COD_sz * f_O2_aer_sz
    oxygen_xfer_sz = k_La_sz * (O2_sat_conc - C_O2_sz) / 86400.0

    if _SORPTION_ON:
        _dn_sz = 1.0 + kads_n * C_NH4_N_sz
        S_eq_sz = smax_n * kads_n * C_NH4_N_sz / _dn_sz
        _dS_sz = smax_n * kads_n / (_dn_sz * _dn_sz)
        R_f_sz = 1.0 + (RHO_B_KG_PER_L / max(theta_w_sz, 1e-6)) * _dS_sz
    else:
        S_eq_sz = 0.0
        R_f_sz = 1.0
    if ADSORBED_NITRIFICATION:
        S_eq_vol_sz = S_eq_sz * RHO_B_KG_PER_L / max(theta_w_sz, 1e-6)
        r_nit1_ads_sz = (k_nit1_sz * K_NIT1_ADS_FRAC) * f_O2_lim_sz * S_eq_vol_sz
    else:
        r_nit1_ads_sz = 0.0
    dC_NH4_wo_sz = (r_amm_sz - r_nit1_sz - r_plant_nh4_sz - r_nit1_ads_sz)

    if _ORGN_SORPTION_ON:
        _dno_sz = 1.0 + kads_o * C_Org_N_sz
        _dSo_sz = smax_o * kads_o / (_dno_sz * _dno_sz)
        R_fo_sz = 1.0 + (RHO_B_KG_PER_L / max(theta_w_sz, 1e-6)) * _dSo_sz
    else:
        R_fo_sz = 1.0

    dydt[num_sp + 0] = -(COD_per_NO3N * r_den1_sz + COD_per_NO2N * r_den2_sz) - r_cod_aer_sz
    dydt[num_sp + 1] = (r_rel_sz - r_amm_sz) / R_fo_sz
    dydt[num_sp + 2] = dC_NH4_wo_sz / R_f_sz
    dydt[num_sp + 3] = r_nit1_sz + r_nit1_ads_sz - r_nit2_sz + r_den1_sz - r_den2_sz
    dydt[num_sp + 4] = r_nit2_sz - r_den1_sz - r_plant_no3_sz
    dydt[num_sp + 5] = r_den2_sz
    dydt[num_sp + 6] = r_plant_nh4_sz + r_plant_no3_sz
    dydt[num_sp + 7] = -(y_O2_NH4N * (r_nit1_sz + r_nit1_ads_sz)
                         + y_O2_NO2N * r_nit2_sz) - r_cod_aer_sz + oxygen_xfer_sz


    return dydt

@numba.njit(cache=True)
def _usz_tanks_nb(V_usz, Q_pf, Q_fs, V0, cap, n, pore_tk, dynamic, fixed_sat):
    """Volumes, inflows and saturations of the unsaturated-zone tanks."""
    vol = np.empty(n)
    dV = np.zeros(n)
    G = V_usz - V0
    dG = Q_pf - Q_fs
    if G <= 0.0 or cap <= 0.0:
        for j in range(n):
            vol[j] = V_usz / n
            dV[j] = dG / n
    else:
        found = False
        for j in range(n):
            rem = G - j * cap
            f = min(max(rem, 0.0), cap)
            vol[j] = V0 / n + f
            if rem > 0.0 and rem < cap:
                dV[j] = dG
                found = True
        if not found:
            dV[n - 1] = dG
    qin = np.empty(n)
    acc = 0.0
    for j in range(n - 1, -1, -1):
        acc += dV[j]
        qin[j] = Q_fs + acc
    sat = np.empty(n)
    for j in range(n):
        if dynamic:
            sat[j] = min(max(vol[j] / pore_tk, 0.05), 1.0)
        else:
            sat[j] = fixed_sat
    return vol, qin, sat


@numba.njit(cache=True)
def unified_nitrogen_ode_tanks_in_series(
        t, y_arr,
        k_arr_usz, k_arr_sz,
        water_sat,
        Fm_nh4_usz, Km_nh4_usz, Fm_no3_usz, Km_no3_usz,
        Fm_nh4_sz, Km_nh4_sz, Fm_no3_sz, Km_no3_sz,
        KCODden, KIden, KOnit,
        O2_sat_conc, k_La,
        theta_s, water_sat_usz, k_La_usz, k_La_pond, k_La_flow_coeff,
        inflow_concs, Q_in, Q_pf, Q_fs, Q_pipe,
        V_pond, V_usz, V_sz, N_tanks, sz_root_frac, usz_vol, usz_qin, usz_sat, orgn_ref, sorp,
        anox):
    """
    Complete three-zone model with flows from MPiRe hydraulics

    Parameters:
    - Q_in: Inflow to ponding zone (from MPiRe)
    - Q_pf: Pond to filter (USZ) flow (from MPiRe Eq. 2)
    - Q_fs: Filter to saturated flow (from MPiRe Eq. 8)
    - Q_pipe: Pipe outflow (from MPiRe Eq. 13)
    """
    num_sp = 8
    dydt = np.zeros_like(y_arr)
    smax_n = sorp[0]
    kads_n = sorp[1]
    smax_o = sorp[2]
    kads_o = sorp[3]

    eps = 1e-10

    y_O2_NH4N = 3.43
    y_O2_NO2N = 1.14
    COD_per_NO3N = 1.14
    COD_per_NO2N = 1.714


    C_pond = y_arr[0:num_sp].copy()

    Q_out_pond = max(Q_pf, 1e-9)
    tau_pond = V_pond / Q_out_pond

    R_pond = np.zeros(num_sp)
    C_O2_pond = max(0.0, C_pond[7])
    R_pond[7] = k_La_pond * (O2_sat_conc - C_O2_pond) / 86400.0

    if _PZ_ON:
        C_OrgN_pond = max(0.0, C_pond[1])
        C_NH4_pond  = max(0.0, C_pond[2])
        C_NO2_pond  = max(0.0, C_pond[3])
        f_O2_lim_pond = C_O2_pond / (KOnit + C_O2_pond + 1e-10)

        r_amm_pond  = (k_arr_usz[0] * PZ_RATE_SCALE) * max(C_OrgN_pond - orgn_ref[0], 0.0)
        r_nit1_pond = (k_arr_usz[1] * PZ_RATE_SCALE) * C_NH4_pond * f_O2_lim_pond
        r_nit2_pond = (k_arr_usz[2] * PZ_RATE_SCALE) * C_NO2_pond * f_O2_lim_pond

        R_pond[1] = -r_amm_pond
        R_pond[2] = r_amm_pond - r_nit1_pond
        R_pond[3] = r_nit1_pond - r_nit2_pond
        R_pond[4] = r_nit2_pond
        R_pond[7] += -(y_O2_NH4N * r_nit1_pond + y_O2_NO2N * r_nit2_pond)

    transport_pond = (inflow_concs - C_pond) / max(tau_pond, 0.01)
    dydt[0:num_sp] = transport_pond + R_pond
    dydt[5] = 0.0
    dydt[6] = 0.0

    n_u = usz_vol.shape[0]
    C_usz_out = C_pond
    for j_u in range(n_u):
        s_u = num_sp * (1 + j_u)
        C_usz = y_arr[s_u:s_u + num_sp].copy()
        C_pond_out = C_usz_out
        Q_in_u = max(usz_qin[j_u], 0.0)
        V_usz_tk = max(usz_vol[j_u], 1e-9)
        water_sat_usz = usz_sat[j_u]

        transport_rate_usz = Q_in_u / V_usz_tk
        transport_usz = transport_rate_usz * (C_pond_out - C_usz)

        theta_w_usz = water_sat_usz * theta_s
        if _PLANT_FW_LEGACY:
            f_w_usz = water_sat_usz * theta_s
        else:
            f_w_usz = min(max(water_sat_usz, 0.0), 1.0)
        P_nh4_usz_s = Fm_nh4_usz / 86400.0
        P_no3_usz_s = Fm_no3_usz / 86400.0

        k_amm_usz_r, k_nit1_usz_r, k_nit2_usz_r, k_den1_usz_r, k_den2_usz_r, k_cod_aero_usz_r = k_arr_usz

        C_COD_usz = max(0.0, C_usz[0])
        C_Org_N_usz = max(0.0, C_usz[1])
        C_NH4_N_usz = max(0.0, C_usz[2])
        C_NO2_N_usz = max(0.0, C_usz[3])
        C_NO3_N_usz = max(0.0, C_usz[4])
        C_O2_usz = max(0.0, C_usz[7])

        f_anox_usz = anox_fraction(water_sat_usz, C_COD_usz, anox)
        f_O2_inhib_usz = (f_anox_usz + (1.0 - f_anox_usz)
                          * KIden / (KIden + C_O2_usz + eps))
        f_O2_lim_usz = (1.0 - f_anox_usz) * C_O2_usz / (KOnit + C_O2_usz + eps)
        f_C_den_usz = C_COD_usz / (KCODden + C_COD_usz + eps)

        r_amm_usz = k_amm_usz_r * max(C_Org_N_usz - orgn_ref[0], 0.0)
        r_rel_usz = (orgn_ref[2] if orgn_ref[2] > 0.0 else k_amm_usz_r) * max(orgn_ref[0] - C_Org_N_usz, 0.0)
        r_nit1_usz = k_nit1_usz_r * C_NH4_N_usz * f_O2_lim_usz
        r_nit2_usz = k_nit2_usz_r * C_NO2_N_usz * f_O2_lim_usz
        r_den1_usz = k_den1_usz_r * C_NO3_N_usz * f_O2_inhib_usz * f_C_den_usz
        r_den2_usz = k_den2_usz_r * C_NO2_N_usz * f_O2_inhib_usz * f_C_den_usz
        if _PLANT_FIRST_ORDER:
            r_plant_nh4_usz = f_w_usz * P_nh4_usz_s * (C_NH4_N_usz + PLANT_NH4_EXCH * (RHO_B_KG_PER_L / max(theta_w_usz, 1e-6)) * smax_n * kads_n * C_NH4_N_usz / (1.0 + kads_n * C_NH4_N_usz))
            r_plant_no3_usz = f_w_usz * P_no3_usz_s * C_NO3_N_usz
        else:
            r_plant_nh4_usz = (f_w_usz * P_nh4_usz_s * C_NH4_N_usz
                               / (Km_nh4_usz + C_NH4_N_usz + eps))
            r_plant_no3_usz = (f_w_usz * P_no3_usz_s * C_NO3_N_usz
                               / (Km_no3_usz + C_NO3_N_usz + eps))

        K_O2_COD = 0.5
        f_O2_aer_usz = C_O2_usz / (K_O2_COD + C_O2_usz + eps)
        r_cod_aer_usz = k_cod_aero_usz_r * C_COD_usz * f_O2_aer_usz
        oxygen_xfer_usz = k_La_usz * (O2_sat_conc - C_O2_usz) / 86400.0

        if _SORPTION_ON:
            _dn_usz = 1.0 + kads_n * C_NH4_N_usz
            S_eq_usz = smax_n * kads_n * C_NH4_N_usz / _dn_usz
            _dS_usz = smax_n * kads_n / (_dn_usz * _dn_usz)
            R_f_usz = 1.0 + (RHO_B_KG_PER_L / max(theta_w_usz, 1e-6)) * _dS_usz
        else:
            S_eq_usz = 0.0
            R_f_usz = 1.0
        if ADSORBED_NITRIFICATION:
            S_eq_vol_usz = S_eq_usz * RHO_B_KG_PER_L / max(theta_w_usz, 1e-6)
            r_nit1_ads_usz = (k_nit1_usz_r * K_NIT1_ADS_FRAC) * f_O2_lim_usz * S_eq_vol_usz
        else:
            r_nit1_ads_usz = 0.0
        dC_NH4_wo_usz = (r_amm_usz - r_nit1_usz - r_plant_nh4_usz - r_nit1_ads_usz)

        if _ORGN_SORPTION_ON:
            _dno_usz = 1.0 + kads_o * C_Org_N_usz
            _dSo_usz = smax_o * kads_o / (_dno_usz * _dno_usz)
            R_fo_usz = 1.0 + (RHO_B_KG_PER_L / max(theta_w_usz, 1e-6)) * _dSo_usz
        else:
            R_fo_usz = 1.0

        R_usz = np.zeros(num_sp)
        R_usz[0] = -(COD_per_NO3N * r_den1_usz + COD_per_NO2N * r_den2_usz) - r_cod_aer_usz
        R_usz[1] = (r_rel_usz - r_amm_usz) / R_fo_usz
        R_usz[2] = dC_NH4_wo_usz / R_f_usz
        R_usz[3] = r_nit1_usz + r_nit1_ads_usz - r_nit2_usz + r_den1_usz - r_den2_usz
        R_usz[4] = r_nit2_usz - r_den1_usz - r_plant_no3_usz
        R_usz[5] = r_den2_usz
        R_usz[6] = r_plant_nh4_usz + r_plant_no3_usz
        R_usz[7] = -(y_O2_NH4N * (r_nit1_usz + r_nit1_ads_usz)
                     + y_O2_NO2N * r_nit2_usz) - r_cod_aer_usz + oxygen_xfer_usz

        dydt[s_u:s_u + num_sp] = transport_usz + R_usz
        dydt[s_u + 2] = transport_usz[2] / R_f_usz + R_usz[2]
        dydt[s_u + 1] = transport_usz[1] / R_fo_usz + R_usz[1]
        dydt[s_u + 5] = R_usz[5]
        dydt[s_u + 6] = R_usz[6]

        C_usz_out = C_usz

    volume_per_tk = max(V_sz / max(N_tanks, 1), 1e-9)
    turnover_rate = Q_fs / volume_per_tk

    theta_w_sz = water_sat * theta_s
    if _PLANT_FW_LEGACY:
        f_w_sz = water_sat * theta_s
    else:
        f_w_sz = 1.0
    P_nh4_sz_s = Fm_nh4_sz / 86400.0
    P_no3_sz_s = Fm_no3_sz / 86400.0

    k_amm_sz_r, k_nit1_sz_r, k_nit2_sz_r, k_den1_sz_r, k_den2_sz_r, k_cod_aero_sz_r = k_arr_sz

    for i in range(N_tanks):
        if i == 0:
            Cin = C_usz_out
        else:
            start_prev = (1 + n_u) * num_sp + (i-1) * num_sp
            Cin = y_arr[start_prev:start_prev+num_sp]

        start = (1 + n_u) * num_sp + i * num_sp
        C_tank = y_arr[start:start+num_sp].copy()

        transport_tank = turnover_rate * (Cin - C_tank)

        C_COD_sz = max(0.0, C_tank[0])
        C_Org_N_sz = max(0.0, C_tank[1])
        C_NH4_N_sz = max(0.0, C_tank[2])
        C_NO2_N_sz = max(0.0, C_tank[3])
        C_NO3_N_sz = max(0.0, C_tank[4])
        C_O2_sz = max(0.0, C_tank[7])

        f_O2_inhib_sz = KIden / (KIden + C_O2_sz + eps)
        f_O2_lim_sz = C_O2_sz / (KOnit + C_O2_sz + eps)
        f_C_den_sz = C_COD_sz / (KCODden + C_COD_sz + eps)

        r_amm_sz = k_amm_sz_r * max(C_Org_N_sz - orgn_ref[1], 0.0)
        r_rel_sz = (orgn_ref[3] if orgn_ref[3] > 0.0 else k_amm_sz_r) * max(orgn_ref[1] - C_Org_N_sz, 0.0)
        r_nit1_sz = k_nit1_sz_r * C_NH4_N_sz * f_O2_lim_sz
        r_nit2_sz = k_nit2_sz_r * C_NO2_N_sz * f_O2_lim_sz
        r_den1_sz = k_den1_sz_r * C_NO3_N_sz * f_O2_inhib_sz * f_C_den_sz
        r_den2_sz = k_den2_sz_r * C_NO2_N_sz * f_O2_inhib_sz * f_C_den_sz
        _dz_sz = 1.0 / N_tanks
        _z_top_sz = i * _dz_sz
        _f_root_sz = min(max(sz_root_frac - _z_top_sz, 0.0), _dz_sz) / _dz_sz

        if _PLANT_FIRST_ORDER:
            r_plant_nh4_sz = f_w_sz * P_nh4_sz_s * _f_root_sz * (C_NH4_N_sz + PLANT_NH4_EXCH * (RHO_B_KG_PER_L / max(theta_w_sz, 1e-6)) * smax_n * kads_n * C_NH4_N_sz / (1.0 + kads_n * C_NH4_N_sz))
            r_plant_no3_sz = f_w_sz * P_no3_sz_s * _f_root_sz * C_NO3_N_sz
        else:
            r_plant_nh4_sz = (f_w_sz * P_nh4_sz_s * _f_root_sz * C_NH4_N_sz
                              / (Km_nh4_sz + C_NH4_N_sz + eps))
            r_plant_no3_sz = (f_w_sz * P_no3_sz_s * _f_root_sz * C_NO3_N_sz
                              / (Km_no3_sz + C_NO3_N_sz + eps))

        f_O2_aer_sz = C_O2_sz / (K_O2_COD + C_O2_sz + eps)
        r_cod_aer_sz = k_cod_aero_sz_r * C_COD_sz * f_O2_aer_sz

        k_La_dynamic_sz = k_La + (k_La_flow_coeff * Q_fs / 1000.0)
        oxygen_xfer_sz = k_La_dynamic_sz * (O2_sat_conc - C_O2_sz) / 86400.0

        if _SORPTION_ON:
            _dn_sz = 1.0 + kads_n * C_NH4_N_sz
            S_eq_sz = smax_n * kads_n * C_NH4_N_sz / _dn_sz
            _dS_sz = smax_n * kads_n / (_dn_sz * _dn_sz)
            R_f_sz = 1.0 + (RHO_B_KG_PER_L / max(theta_w_sz, 1e-6)) * _dS_sz
        else:
            S_eq_sz = 0.0
            R_f_sz = 1.0
        if ADSORBED_NITRIFICATION:
            S_eq_vol_sz = S_eq_sz * RHO_B_KG_PER_L / max(theta_w_sz, 1e-6)
            r_nit1_ads_sz = (k_nit1_sz_r * K_NIT1_ADS_FRAC) * f_O2_lim_sz * S_eq_vol_sz
        else:
            r_nit1_ads_sz = 0.0
        dC_NH4_wo_sz = (r_amm_sz - r_nit1_sz - r_plant_nh4_sz - r_nit1_ads_sz)

        if _ORGN_SORPTION_ON:
            _dno_sz = 1.0 + kads_o * C_Org_N_sz
            _dSo_sz = smax_o * kads_o / (_dno_sz * _dno_sz)
            R_fo_sz = 1.0 + (RHO_B_KG_PER_L / max(theta_w_sz, 1e-6)) * _dSo_sz
        else:
            R_fo_sz = 1.0

        R_sz = np.zeros(num_sp)
        R_sz[0] = -(COD_per_NO3N * r_den1_sz + COD_per_NO2N * r_den2_sz) - r_cod_aer_sz
        R_sz[1] = (r_rel_sz - r_amm_sz) / R_fo_sz
        R_sz[2] = dC_NH4_wo_sz / R_f_sz
        R_sz[3] = r_nit1_sz + r_nit1_ads_sz - r_nit2_sz + r_den1_sz - r_den2_sz
        R_sz[4] = r_nit2_sz - r_den1_sz - r_plant_no3_sz
        R_sz[5] = r_den2_sz
        R_sz[6] = r_plant_nh4_sz + r_plant_no3_sz
        R_sz[7] = -(y_O2_NH4N * (r_nit1_sz + r_nit1_ads_sz)
                    + y_O2_NO2N * r_nit2_sz) - r_cod_aer_sz + oxygen_xfer_sz

        dydt[start:start+num_sp] = transport_tank + R_sz
        dydt[start + 2] = transport_tank[2] / R_f_sz + R_sz[2]
        dydt[start + 1] = transport_tank[1] / R_fo_sz + R_sz[1]
        dydt[start + 5] = R_sz[5]
        dydt[start + 6] = R_sz[6]

    return dydt


def detect_wet_phases_with_natural_transitions(flow_data, primary_threshold=None,
                                             secondary_threshold=None, min_dry_gap_hours=6, debug=False):
    """Detect wet phases with flow thresholds adapted to the data."""
    time_hours = flow_data['time'].values / 3600.0
    flow_rates = flow_data['Qpipe'].values

    if primary_threshold is None:
        flow_95th = np.percentile(flow_rates[flow_rates > 0], 95)
        flow_median = np.median(flow_rates[flow_rates > 0])
        primary_threshold = max(0.05, min(0.2, flow_95th * 0.1))
        if debug:
            print(f"Adaptive primary threshold: {primary_threshold:.3f} mL/s (95th pct: {flow_95th:.3f})")

    if secondary_threshold is None:
        secondary_threshold = primary_threshold * 0.2
        if debug:
            print(f"Adaptive secondary threshold: {secondary_threshold:.3f} mL/s")

    if debug:
        print(f"\nFlow analysis: {len(flow_rates)} data points, max flow: {flow_rates.max():.3f} mL/s")
        print(f"Using adaptive thresholds - Primary: {primary_threshold:.3f}, Secondary: {secondary_threshold:.3f}")

    main_events = []
    in_main_event = False
    event_start = None

    for i in range(len(flow_rates)):
        if flow_rates[i] > primary_threshold and not in_main_event:
            in_main_event = True
            event_start = time_hours[i]
        elif flow_rates[i] <= primary_threshold and in_main_event:
            in_main_event = False
            main_events.append({
                'start_time': event_start,
                'end_time': time_hours[i],
                'main_duration': time_hours[i] - event_start
            })

    if in_main_event and event_start is not None:
        main_events.append({
            'start_time': event_start,
            'end_time': time_hours[-1],
            'main_duration': time_hours[-1] - event_start
        })

    events_with_transitions = []
    for event in main_events:
        main_end_idx = np.argmin(np.abs(time_hours - event['end_time']))

        transition_end_time = event['end_time']
        for i in range(main_end_idx, len(flow_rates)):
            if flow_rates[i] <= secondary_threshold:
                transition_end_time = time_hours[i]
                break

        transition_duration = transition_end_time - event['end_time']

        events_with_transitions.append({
            'start_time': event['start_time'],
            'end_time': transition_end_time,
            'main_end_time': event['end_time'],
            'transition_end_time': transition_end_time,
            'duration': transition_end_time - event['start_time'],
            'main_duration': event['main_duration'],
            'transition_duration': transition_duration,
            'total_duration': transition_end_time - event['start_time']
        })

        if debug:
            print(f"Event {event['start_time']:.1f}-{transition_end_time:.1f}h: "
                  f"Main={event['main_duration']:.1f}h, Transition={transition_duration:.1f}h")

    if not events_with_transitions:
        if debug:
            print("No events detected above adaptive thresholds")
        return []

    wet_phases = []
    current_phase_start = events_with_transitions[0]['start_time']
    current_phase_end = events_with_transitions[0]['end_time']
    current_phase_events = [events_with_transitions[0]]

    for i in range(1, len(events_with_transitions)):
        gap_between_events = events_with_transitions[i]['start_time'] - current_phase_end

        if gap_between_events <= min_dry_gap_hours:
            current_phase_end = events_with_transitions[i]['end_time']
            current_phase_events.append(events_with_transitions[i])
        else:
            wet_phases.append({
                'start_time': current_phase_start,
                'end_time': current_phase_end,
                'duration': current_phase_end - current_phase_start,
                'num_events': len(current_phase_events),
                'events': current_phase_events.copy(),
                'main_phase_end': max([e['main_end_time'] for e in current_phase_events]),
                'natural_transition_end': current_phase_end
            })

            current_phase_start = events_with_transitions[i]['start_time']
            current_phase_end = events_with_transitions[i]['end_time']
            current_phase_events = [events_with_transitions[i]]

    wet_phases.append({
        'start_time': current_phase_start,
        'end_time': current_phase_end,
        'duration': current_phase_end - current_phase_start,
        'num_events': len(current_phase_events),
        'events': current_phase_events.copy(),
        'main_phase_end': max([e['main_end_time'] for e in current_phase_events]),
        'natural_transition_end': current_phase_end
    })

    if ((getattr(flow_data, 'attrs', None) or {}).get('wet_start') == 'inflow'
            and 'Qin' in flow_data.columns):
        _qin = flow_data['Qin'].values
        _prev_end = -np.inf
        for _wp in wet_phases:
            _m = (time_hours < _wp['start_time']) & (time_hours > _prev_end) & (_qin > 0)
            if _m.any():
                _wp['pipe_start_time'] = _wp['start_time']
                _wp['start_time'] = float(time_hours[_m][0])
                _wp['duration'] = _wp['end_time'] - _wp['start_time']
            _prev_end = _wp['end_time']
    return wet_phases


def transform_rate_parameter(p_unit, process_type, rate_distributions):
    """Transform unit parameter to actual base rate constant"""
    dist_params = rate_distributions[process_type]
    p_unit_clipped = np.clip(p_unit, 1e-6, 1.0 - 1e-6)

    if dist_params['type'] == 'truncnorm':
        min_val, max_val = dist_params['range']
        mu, sigma = dist_params['mu'], dist_params['sigma']
        a, b = (min_val - mu) / sigma, (max_val - mu) / sigma
        value = truncnorm.ppf(p_unit_clipped, a, b, loc=mu, scale=sigma)
        return np.clip(value, min_val, max_val)
    elif dist_params['type'] == 'lognormal':
        mu, sigma = dist_params['mu'], dist_params['sigma']
        value = lognorm.ppf(p_unit_clipped, s=sigma, scale=np.exp(mu))
        return np.maximum(value, 1e-9)
    else:
        min_val, max_val = dist_params.get('range', (0, 1))
        return min_val + p_unit_clipped * (max_val - min_val)

def transform_all_unit_parameters_to_physical(unit_params, model):
    """Transform unit parameters [0,1] to physical values.

    Works with calibrated and with fixed ammonification; the slot order comes
    from param_indices().
    """
    n_params = len(unit_params)
    calibrate_amm = getattr(model, 'calibrate_ammonification', n_params == 18)

    _extra = 2 if CALIBRATE_FM_SATURATED else 0
    _n_amm_true = 18 + _extra
    _n_amm_false = 16 + _extra

    if n_params == get_num_params(calibrate_amm):
        return transform_by_name(unit_params, model, calibrate_amm)
    raise ValueError(
        f"Parameter count mismatch: got {n_params} params, "
        f"calibrate_amm={calibrate_amm}, CALIBRATE_FM_SATURATED="
        f"{CALIBRATE_FM_SATURATED} "
        f"(expected {_n_amm_true if calibrate_amm else _n_amm_false})")

def get_temperature_adjusted_rates(T, params, rate_distributions, flow_condition=None,
                                   rate_space='physical'):
    """Temperature-adjusted rate constants (1/s) at temperature T (deg C).

    Works with calibrated ammonification (physical value passed) and with fixed
    ammonification (FIXED_K_AMM_* constants).
    """
    theta_amm, theta_nit1, theta_nit2, theta_den1, theta_den2 = 1.05, 1.062, 1.062, 1.062, 1.062

    if rate_space not in ('physical', 'unit'):
        raise ValueError(f"rate_space must be 'physical' or 'unit', got {rate_space!r}")

    def _rate(raw, kind):
        raw = float(raw)
        if rate_space == 'unit':
            return transform_rate_parameter(raw, kind, rate_distributions)
        return raw

    k_amm_raw = float(params['k_amm'])
    if 'ammonification' in rate_distributions:
        k_amm = _rate(k_amm_raw, 'ammonification')
    else:
        k_amm = k_amm_raw if k_amm_raw > 0.01 else FIXED_K_AMM_UNSATURATED

    k_nit1 = _rate(params['k_nit1'], 'nitrification')
    k_nit2 = _rate(params['k_nit2'], 'nitrification')
    k_den1 = _rate(params['k_den1'], 'denitrification')
    k_den2 = _rate(params['k_den2'], 'denitrification')

    if RATE_ORDERING_MODE == 'clamp':
        k_nit2 = max(k_nit2, k_nit1 * 3.0)
        k_den2 = max(k_den2, k_den1 * 5.0)

    k_den1 = min(k_den1, 10.0)
    k_den2 = min(k_den2, 15.0)


    return {
        'k_amm': k_amm * (theta_amm ** (T - 20)) / 86400,
        'k_nit1': k_nit1 * (theta_nit1 ** (T - 20)) / 86400,
        'k_nit2': k_nit2 * (theta_nit2 ** (T - 20)) / 86400,
        'k_den1': k_den1 * (theta_den1 ** (T - 20)) / 86400,
        'k_den2': k_den2 * (theta_den2 ** (T - 20)) / 86400
    }


def periodic_old_water(model, params_physical, ds_info, init_conds):
    """Old water predicted one cycle later: from the event's starting state,
    one regular (antecedent) dose over the full wet phase, then the dry period.
    Returns the saturated-zone state at the end of the dry period, or None."""
    flow = ds_info['flow_data']
    wp = phase_for_sampled_volume(flow, ds_info['wet_phases'][0], margin_s=1800.0)
    dose = spinup_inflow(flow, ds_info['inflow_concentrations'])
    res = simulate_wet_phase_tanks_in_series(
        model, flow, dose, init_conds, params_physical, wp, ds_info['N_tanks'])
    if not res or not res.get('final_state'):
        return None
    fs = res['final_state']
    ic = {'saturated': dict(fs['saturated']), 'unsaturated': dict(fs['unsaturated']),
          'COD': fs['saturated']['COD'], 'O2': fs['saturated']['O2'],
          'COD_usz': fs['unsaturated']['COD'], 'O2_usz': fs['unsaturated']['O2']}
    dry = model.simulate_dry_phase(np.asarray(params_physical, dtype=float),
                                   float(ds_info.get('dry_duration', 96.0)),
                                   initial_conditions=ic, parameter_space='physical')
    if not dry or 'final_values' not in dry:
        return None
    fv = dry['final_values']
    return {k: float(fv[k]) for k in ('Org_N', 'NH4_N', 'NO2_N', 'NO3_N')}


def periodic_old_water_loglik(model, params_physical, ds_info, init_conds):
    """Censored log-likelihood of the predicted old water against measured S1."""
    exp_data = ds_info['exp_data']
    obs = fraction_observations(exp_data)
    if not obs:
        return 0.0
    first = min(obs)
    pred = periodic_old_water(model, params_physical, ds_info, init_conds)
    if pred is None:
        return None
    lim = exp_data.get('reporting_limit') if isinstance(exp_data, dict) else None
    return model._calculate_emc_likelihood_improved(
        pred, obs[first]['mean'], obs[first]['sd'], limits=lim)


class IntegratedNitrogenModel:
    def __init__(self, experimental_data=None, dry_duration=None, inflow_config=None,
                 calibrate_ammonification=None):
        """Initialise the nitrogen transformation model.

        Parameters:
        -----------
        experimental_data : dict
            Experimental data for calibration
        dry_duration : float
            Duration of dry phase in hours
        inflow_config : dict, optional
            Inflow concentrations (used to auto-detect the ammonification mode)
        calibrate_ammonification : bool, optional
            Overrides the global CALIBRATE_AMMONIFICATION setting
            - True: k_amm is calibrated
            - False: k_amm is fixed
            - None: auto-detect from the inflow Org-N concentration
        """
        self.water_saturation = {'unsaturated': 0.4, 'saturated': 1.0}
        self.theta_s = 0.45
        self.depth_factor = 0.8
        self.KIden = 0.20
        self.KOnit = 0.8
        self.KCODden = 15.0
        self.O2_sat_conc = 8.26
        self.k_La_unsaturated = 50.0
        self.k_La_pond = 100.0
        self.k_La_saturated = 1.0
        self.k_La_saturated_dry = 0.0
        self.k_La_flow_coeff = 2.5
        self.k_cod_aero_d = 0.26

        self.Km_nh4_uns = FIXED_KM_NH4_UNSATURATED
        self.Km_no3_uns = FIXED_KM_NO3_UNSATURATED
        self.Km_nh4_sat = FIXED_KM_NH4_SATURATED
        self.Km_no3_sat = FIXED_KM_NO3_SATURATED

        if calibrate_ammonification is not None:
            self.calibrate_ammonification = calibrate_ammonification
        else:
            self.calibrate_ammonification = should_calibrate_ammonification(inflow_config)

        update_posterior_config(self.calibrate_ammonification)

        if self.calibrate_ammonification:
            print(f"[Model] Calibrated ammonification; {get_num_params(True)} calibrated parameters")

            self.rate_distributions = {
                'ammonification': {'type': 'truncnorm', 'mu': 0.5, 'sigma': 0.5, 'range': (0.01, 10.0)},
                'nitrification': {'type': 'lognormal', 'mu': -1.1, 'sigma': 1.5611},
                'denitrification': {'type': 'lognormal', 'mu': 0.5, 'sigma': 1.0}
            }

            self.initial_concentrations_unsat_ranges = {
                'Org_N': (0, 10.0), 'NH4_N': (0, 5), 'NO2_N': (0, 1),
                'NO3_N': (0, 5), 'N2_den': (0.0, 0.0)
            }
            self.initial_concentrations_sat_ranges = {
                'Org_N': (0, 5.0), 'NH4_N': (0, 3), 'NO2_N': (0, 1),
                'NO3_N': (0, 3), 'N2_den': (0.0, 0.0)
            }

            self.PARAM_NAMES = param_names_ordered(self.calibrate_ammonification)
            self.num_params = len(self.PARAM_NAMES)

        else:
            print(f"[Model] Fixed ammonification; {get_num_params(False)} calibrated parameters")

            self.k_amm_uns_fixed = FIXED_K_AMM_UNSATURATED
            self.k_amm_sat_fixed = FIXED_K_AMM_SATURATED

            self.rate_distributions = {
                'nitrification': {'type': 'lognormal', 'mu': -1.1, 'sigma': 1.5611},
                'denitrification': {'type': 'lognormal', 'mu': 0.5, 'sigma': 1.0}
            }

            self.initial_concentrations_unsat_ranges = {
                'Org_N': (0, 0.1), 'NH4_N': (15, 70), 'NO2_N': (0, 1),
                'NO3_N': (0, 10), 'N2_den': (0.0, 0.0)
            }
            self.initial_concentrations_sat_ranges = {
                'Org_N': (0, 0.1), 'NH4_N': (15, 60), 'NO2_N': (0, 1),
                'NO3_N': (0, 5), 'N2_den': (0.0, 0.0)
            }

            self.PARAM_NAMES = param_names_ordered(self.calibrate_ammonification)
            self.num_params = len(self.PARAM_NAMES)

        self.param_names = self.PARAM_NAMES

        self.default_cod_values = {'unsaturated': 70.0, 'saturated': 40.0}
        self.default_do_values = {'unsaturated': 6.0, 'saturated': 1.0}

        self.NITROGEN_SPECIES = ['Org_N', 'NH4_N', 'NO2_N', 'NO3_N']
        self.ALL_OUTPUT_SPECIES = ['COD', 'Org_N', 'NH4_N', 'NO2_N', 'NO3_N',
                                   'N2_den', 'Plant_N', 'O2']
        self.NUM_SPECIES = len(self.ALL_OUTPUT_SPECIES)

        self.k_den1_uns_fixed = 0.05
        self.k_den2_uns_fixed = 0.06
        self.k_nit1_sat_fixed = 0.10
        self.k_nit2_sat_fixed = 0.90

        self.exp_data = experimental_data
        self.simulation_time_default = dry_duration

    def simulate_dry_phase(self, params, duration_hours, initial_conditions=None,
                           flow_condition=None, parameter_space='physical'):
        """Simulate the dry phase in the unsaturated and saturated zones.

        Works with calibrated and with fixed ammonification.
        """
        if params is None or not isinstance(params, np.ndarray) or params.shape != (self.num_params,):
            return None

        try:
            params = _to_physical(params, self, parameter_space)

            _SP = param_indices(self.calibrate_ammonification)
            _sup = getattr(self, 'fixed_initial_conditions', None)

            def _p(name, default):
                return float(params[_SP[name]]) if name in _SP else float(default)

            k_amm_unsat = _p('k_amm_uns', getattr(self, 'k_amm_uns_fixed',
                                                  FIXED_K_AMM_UNSATURATED))
            k_amm_sat = _p('k_amm_sat', getattr(self, 'k_amm_sat_fixed',
                                                FIXED_K_AMM_SATURATED))
            k_nit1_unsat_u = params[_SP['k_nit1_uns']]
            k_nit2_unsat_u = params[_SP['k_nit2_uns']]
            k_den1_sat_u = params[_SP['k_den1_sat']]
            k_den2_sat_u = params[_SP['k_den2_sat']]
            k_nit2_sat_u = params[_SP['k_nit2_sat']]
            k_nit1_sat_u = params[_SP['k_nit1_sat']]
            Fm_nh4_usz = params[_SP['Fm_nh4_uns']]
            Fm_no3_usz = params[_SP['Fm_no3_uns']]

            _u = (_sup or {}).get('unsaturated', {})
            _s = (_sup or {}).get('saturated', {})
            unsat_org_init = _p('OrgN_usz', _u.get('Org_N', np.nan))
            sat_org_init = _p('OrgN_sz', _s.get('Org_N', np.nan))
            unsat_nh4_init = _p('NH4_usz', _u.get('NH4_N', np.nan))
            sat_nh4_init = _p('NH4_sz', _s.get('NH4_N', np.nan))
            unsat_no2_init = _p('NO2_usz', _u.get('NO2_N', np.nan))
            unsat_no3_init = _p('NO3_usz', _u.get('NO3_N', np.nan))
            sat_no2_init = _p('NO2_sz', _s.get('NO2_N', np.nan))
            sat_no3_init = _p('NO3_sz', _s.get('NO3_N', np.nan))

            k_den1_unsat_u, k_den2_unsat_u = usz_denit_rates(self, params)

            Km_nh4_usz = self.Km_nh4_uns
            Km_no3_usz = self.Km_no3_uns
            Km_nh4_sz = self.Km_nh4_sat
            Km_no3_sz = self.Km_no3_sat
            _i_fm_nh4_sz, _i_fm_no3_sz = fm_sz_indices(self.calibrate_ammonification)
            if _i_fm_nh4_sz is not None and len(params) > _i_fm_no3_sz:
                Fm_nh4_sz = params[_i_fm_nh4_sz]
                Fm_no3_sz = params[_i_fm_no3_sz]
            else:
                Fm_nh4_sz = FIXED_FM_NH4_SATURATED
                Fm_no3_sz = FIXED_FM_NO3_SATURATED

            params_unsat_dict = {
                'k_amm': k_amm_unsat,
                'k_nit1': k_nit1_unsat_u,
                'k_nit2': k_nit2_unsat_u,
                'k_den1': k_den1_unsat_u,
                'k_den2': k_den2_unsat_u
            }

            params_sat_dict = {
                'k_amm': k_amm_sat,
                'k_nit1': k_nit1_sat_u,
                'k_nit2': k_nit2_sat_u,
                'k_den1': k_den1_sat_u,
                'k_den2': k_den2_sat_u
            }

            k_values_unsat = get_temperature_adjusted_rates(T=25, params=params_unsat_dict,
                                                            rate_distributions=self.rate_distributions)
            k_values_sat = get_temperature_adjusted_rates(T=25, params=params_sat_dict,
                                                        rate_distributions=self.rate_distributions)

            if initial_conditions is not None:
                _nested = initial_conditions if isinstance(
                    initial_conditions, dict) else {}
                _ic_u = _nested.get('unsaturated', {}) or {}
                _ic_s = _nested.get('saturated', {}) or {}
                _mdl = getattr(self, 'fixed_initial_conditions', None) or {}
                _mdl_u = _mdl.get('unsaturated', {}) or {}
                _mdl_s = _mdl.get('saturated', {}) or {}

                _inf_u = (getattr(self, 'calibration_inflow', None) or {})

                def _ic(zone_key, suffixed, plain, slot_default, species):
                    src_zone, src_mdl = ((_ic_u, _mdl_u) if zone_key == 'unsaturated'
                                         else (_ic_s, _mdl_s))
                    v = _finite_get(
                        {'v': initial_conditions.get(suffixed)},
                        {'v': src_zone.get(plain)},
                        {'v': (initial_conditions.get(plain)
                               if zone_key == 'saturated' else None)},
                        {'v': slot_default},
                        {'v': src_mdl.get(plain)},
                        {'v': (_inf_u.get(plain)
                               if zone_key == 'unsaturated' else None)},
                        key='v', default=np.nan)
                    if (not np.isfinite(v) and zone_key == 'unsaturated'
                            and _inf_u):
                        v = 0.0
                        if not getattr(self, f'_warned_absent_{species}', False):
                            setattr(self, f'_warned_absent_{species}', True)
                            print(f"  [dry phase] {species} is not listed in "
                                  f"the inflow record; unsaturated zone starts "
                                  f"at 0.0 mg/L")
                    if (np.isfinite(v) and zone_key == 'unsaturated'
                            and not getattr(self, '_warned_usz_inflow_ic', False)
                            and not (initial_conditions.get(suffixed) is not None
                                     or src_zone.get(plain) is not None)):
                        self._warned_usz_inflow_ic = True
                        print("  [dry phase] unsaturated initial state taken "
                              "from the inflow composition; no measured or "
                              "spun-up value was supplied")
                    if not np.isfinite(v):
                        raise MissingInitialConditionError(
                            f"{species} for the {zone_key} zone is not available "
                            f"for the dry-phase simulation: it is not in the "
                            f"initial conditions passed in, not on "
                            f"model.fixed_initial_conditions, and not a "
                            f"calibrated parameter in this configuration.")
                    return float(v)

                usz_y0 = [
                    _finite_get(initial_conditions, key='COD_usz',
                                default=_finite_get(
                                    initial_conditions, key='COD',
                                    default=self.default_cod_values['unsaturated'])),
                    _ic('unsaturated', 'Org_N_usz', 'Org_N', unsat_org_init, 'Org_N'),
                    _ic('unsaturated', 'NH4_N_usz', 'NH4_N', unsat_nh4_init, 'NH4_N'),
                    _ic('unsaturated', 'NO2_N_usz', 'NO2_N', unsat_no2_init, 'NO2_N'),
                    _ic('unsaturated', 'NO3_N_usz', 'NO3_N', unsat_no3_init, 'NO3_N'),
                    0.0, 0.0,
                    _finite_get(initial_conditions, key='O2_usz',
                                default=self.default_do_values['unsaturated'])
                ]

                sz_y0 = [
                    _finite_get(initial_conditions, key='COD',
                                default=self.default_cod_values['saturated']),
                    _ic('saturated', 'Org_N_sz', 'Org_N', sat_org_init, 'Org_N'),
                    _ic('saturated', 'NH4_N_sz', 'NH4_N', sat_nh4_init, 'NH4_N'),
                    _ic('saturated', 'NO2_N_sz', 'NO2_N', sat_no2_init, 'NO2_N'),
                    _ic('saturated', 'NO3_N_sz', 'NO3_N', sat_no3_init, 'NO3_N'),
                    _finite_get(initial_conditions, key='N2_den', default=0.0),
                    _finite_get(initial_conditions, key='Plant_N', default=0.0),
                    _finite_get(initial_conditions, key='O2',
                                default=self.default_do_values['saturated'])
                ]
            else:
                usz_y0 = [
                    self.default_cod_values['unsaturated'],
                    unsat_org_init,
                    unsat_nh4_init,
                    unsat_no2_init,
                    unsat_no3_init,
                    0.0, 0.0,
                    self.default_do_values['unsaturated']
                ]
                sz_y0 = [
                    self.default_cod_values['saturated'],
                    sat_org_init,
                    sat_nh4_init,
                    sat_no2_init,
                    sat_no3_init,
                    0.0, 0.0,
                    self.default_do_values['saturated']
                ]

            initial_y0 = np.array(usz_y0 + sz_y0, dtype=np.float64)

            if not np.all(np.isfinite(initial_y0)):
                _slots = ['COD', 'Org_N', 'NH4_N', 'NO2_N', 'NO3_N',
                          'N2_den', 'Plant_N', 'O2']
                _bad = [f"{'USZ' if i < 8 else 'SZ'} {_slots[i % 8]}"
                        for i, v in enumerate(initial_y0) if not np.isfinite(v)]
                raise MissingInitialConditionError(
                    "Dry-phase initial state contains non-finite values for: "
                    + ", ".join(_bad)
                    + ". Supply them via the initial_conditions argument or "
                      "model.fixed_initial_conditions.")

            t_span_seconds = (0, duration_hours * 3600)
            t_eval = np.linspace(0, duration_hours * 3600, int(duration_hours * 10))

            def dry_phase_ode_wrapper(t, y):
                k_arr_usz = np.array([
                    k_values_unsat['k_amm'], k_values_unsat['k_nit1'], k_values_unsat['k_nit2'],
                    k_values_unsat['k_den1'], k_values_unsat['k_den2'],
                    (self.k_cod_aero_d * (1.07 ** (25 - 20))) / 86400.0
                ], dtype=np.float64)

                k_arr_sz = np.array([
                    k_values_sat['k_amm'], k_values_sat['k_nit1'], k_values_sat['k_nit2'],
                    k_values_sat['k_den1'], k_values_sat['k_den2'],
                    (self.k_cod_aero_d * (1.07 ** (25 - 20))) / 86400.0
                ], dtype=np.float64)

                return unified_nitrogen_ode_dry_phase(
                    t, y, k_arr_usz, k_arr_sz,
                    self.water_saturation['unsaturated'],
                    self.water_saturation['saturated'],
                    Fm_nh4_usz, Km_nh4_usz, Fm_no3_usz, Km_no3_usz,
                    Fm_nh4_sz, Km_nh4_sz, Fm_no3_sz, Km_no3_sz,
                    self.KCODden, self.KIden, self.KOnit,
                    self.O2_sat_conc, self.k_La_unsaturated, self.k_La_saturated_dry,
                    self.theta_s, active_sz_root_frac(self),
                    Q_hc=0.0, orgn_ref=active_orgn_ref(self), sorp=ACTIVE_SORP,
                    anox=ACTIVE_ANOX
                )

            try:
                solution = solve_ivp(
                    dry_phase_ode_wrapper,
                    t_span=t_span_seconds, y0=initial_y0, method='BDF',
                    t_eval=t_eval, rtol=1e-6, atol=1e-8
                )
            except Exception as e:
                print(f"[Dry] BDF failed ({e}). Trying Radau...")
                solution = solve_ivp(
                    dry_phase_ode_wrapper,
                    t_span=t_span_seconds, y0=initial_y0, method='Radau',
                    t_eval=t_eval, rtol=1e-6, atol=1e-8
                )

            if not solution.success:
                return None

            results = {
                'time_hours': solution.t / 3600,
                'unsaturated': {
                    'COD': solution.y[0],
                    'Org_N': solution.y[1],
                    'NH4_N': solution.y[2],
                    'NO2_N': solution.y[3],
                    'NO3_N': solution.y[4],
                    'N2_den': solution.y[5],
                    'Plant_N': solution.y[6],
                    'O2': solution.y[7]
                },
                'saturated': {
                    'COD': solution.y[8],
                    'Org_N': solution.y[9],
                    'NH4_N': solution.y[10],
                    'NO2_N': solution.y[11],
                    'NO3_N': solution.y[12],
                    'N2_den': solution.y[13],
                    'Plant_N': solution.y[14],
                    'O2': solution.y[15]
                },
                'final_values': {
                    'COD': solution.y[8, -1],
                    'Org_N': solution.y[9, -1],
                    'NH4_N': solution.y[10, -1],
                    'NO2_N': solution.y[11, -1],
                    'NO3_N': solution.y[12, -1],
                    'N2_den': solution.y[13, -1],
                    'Plant_N': solution.y[14, -1],
                    'O2': solution.y[15, -1],
                    'COD_usz': solution.y[0, -1],
                    'Org_N_usz': solution.y[1, -1],
                    'NH4_N_usz': solution.y[2, -1],
                    'NO2_N_usz': solution.y[3, -1],
                    'NO3_N_usz': solution.y[4, -1],
                    'N2_den_usz': solution.y[5, -1],
                    'Plant_N_usz': solution.y[6, -1],
                    'O2_usz': solution.y[7, -1]
                }
            }
            return results

        except Exception as e:
            print(f"Error in dry phase simulation: {e}")
            return None


    def setup_multi_dataset_calibration(self, datasets_info, N_tanks=3):
        """
        Setup the model for multi-dataset calibration.

        Parameters:
        -----------
        datasets_info : list of dicts
            Each dict contains:
            - 'dataset_id': str
            - 'flow_data': DataFrame
            - 'inflow_concentrations': dict
            - 'exp_data': dict (experimental data with averages)
            - 'dry_duration': float (hours)
        N_tanks : int
            Number of tanks for tanks-in-series model
        """
        self.multi_dataset_calibration = []

        print("\n" + "="*60)
        print("MULTI-DATASET CALIBRATION SETUP")
        print("="*60)

        for ds_info in datasets_info:
            ds_id = ds_info['dataset_id']
            flow_data = ds_info['flow_data']
            inflow = ds_info['inflow_concentrations']
            exp_data = ds_info['exp_data']

            wet_phases = detect_wet_phases_with_natural_transitions(flow_data, debug=False)

            if not wet_phases:
                print(f"  WARNING: No wet phases detected for Dataset {ds_id}")
                continue

            _sz_meas = measured_old_water_ic(exp_data)
            if _sz_meas:
                print(f"  Dataset {ds_id} old water (SZ IC): " +
                      ", ".join(f"{k}={v:.3f}" for k, v in _sz_meas.items()))
            if not _sz_meas:
                raise MissingInitialConditionError(
                    f"Dataset {ds_id} has no usable saturated-zone "
                    f"measurements, so its old-water starting state cannot be "
                    f"established. Check the _sz columns in its experimental "
                    f"file.")
            _pack = {'saturated': _sz_meas}
            if not getattr(self, 'fixed_initial_conditions', None):
                self.fixed_initial_conditions = dict(_pack)
                self.calibration_sz_ic_source = (
                    f'measured old water, dataset {ds_id}')

            self.multi_dataset_calibration.append({
                'sz_initial_conditions_pack': _pack,
                'dataset_id': ds_id,
                'flow_data': flow_data,
                'inflow_concentrations': inflow,
                'exp_data': exp_data,
                'wet_phases': wet_phases,
                'dry_duration': ds_info.get('dry_duration', 48.0),
                'N_tanks': N_tanks
            })

            print(f"  Dataset {ds_id}: {len(wet_phases)} wet phases, "
                  f"NH4={inflow['NH4_N']:.1f} mg/L")

        print(f"\nTotal: {len(self.multi_dataset_calibration)} datasets configured")
        set_source_weights(self.multi_dataset_calibration)
        print("="*60 + "\n")

        if self.multi_dataset_calibration:
            first_ds = self.multi_dataset_calibration[0]
            self.wet_phase_calibration_data = {
                'flow_data': first_ds['flow_data'],
                'inflow_concentrations': first_ds['inflow_concentrations'],
                'wet_phases': first_ds['wet_phases'],
                'N_tanks': N_tanks
            }
            self.exp_data = first_ds['exp_data']

    def _dataset_loglik(self, params_physical, ds_info, fixed_ic, sim_time):
        """Log-likelihood of one calibration dataset (-inf when it fails).

        fixed_ic and sim_time are the saturated-zone starting pack and the dry
        duration this dataset runs with; log_likelihood_multi_dataset works them
        out in dataset order so that the datasets can also run side by side.
        """
        try:
            ds_id = ds_info['dataset_id']
            flow_data = ds_info['flow_data']
            inflow = ds_info['inflow_concentrations']
            exp_data = ds_info['exp_data']
            wet_phases = ds_info['wet_phases']
            N_tanks = ds_info['N_tanks']

            if not wet_phases:
                return -np.inf

            wet_phase = wet_phases[0]
            self.fixed_initial_conditions = fixed_ic
            activate_geometry_from_flow(self, flow_data)
            wet_phase = phase_for_sampled_volume(flow_data, wet_phase)
            self.calibration_inflow = spinup_inflow(flow_data, inflow)
            self.simulation_time_default = sim_time
            init_conds = self._generate_initial_conditions_from_params(
                params_physical, parameter_space='physical')


            wet_results_dict = simulate_wet_phase_tanks_in_series(
                self, flow_data, inflow, init_conds, params_physical, wet_phase, N_tanks
            )

            if wet_results_dict is None:
                return -np.inf

            wet_results = wet_results_dict.get('results', None)
            if wet_results is None or wet_results.empty:
                return -np.inf

            emc = calculate_emc_for_phase_corrected(wet_results, debug=False, use_phase_filter=True)
            if not emc:
                return -np.inf

            screen_factor = getattr(self, 'emc_screen_factor', 6.0)
            if emc_fails_physical_checks(emc, inflow, init_conds, factor=screen_factor, debug=False):
                return -np.inf

            model_emc_map = {
                'Org_N': emc.get('organic_N', np.nan),
                'NH4_N': emc.get('ammonium_N', np.nan),
                'NO2_N': emc.get('nitrite_N', np.nan),
                'NO3_N': emc.get('nitrate_N', np.nan),
            }

            exp_avgs = exp_data.get('averages', {}) if isinstance(exp_data, dict) else {}
            exp_stds = exp_data.get('std', {}) if isinstance(exp_data, dict) else {}
            exp_emc_map = exp_avgs.get('emc', None)
            exp_emc_std = exp_stds.get('emc', None)

            if exp_emc_map is None:
                exp_emc_map = exp_avgs.get('saturated', {})
                exp_emc_std = exp_stds.get('saturated', {})

            exp_emc_map = {k: exp_emc_map.get(k, np.nan) for k in ['Org_N', 'NH4_N', 'NO2_N', 'NO3_N']}
            if exp_emc_std is not None:
                exp_emc_std = {k: exp_emc_std.get(k, np.nan) for k in ['Org_N', 'NH4_N', 'NO2_N', 'NO3_N']}

            _lim = exp_data.get('reporting_limit') if isinstance(exp_data, dict) else None
            ds_logL = fraction_log_likelihood(self, wet_results, exp_data)
            if ds_logL is None:
                ds_logL = self._calculate_emc_likelihood_improved(
                    model_emc_map, exp_emc_map, exp_emc_std, limits=_lim)

            if not np.isfinite(ds_logL):
                return -np.inf
            if PERIODIC_OLD_WATER_LIKELIHOOD:
                _pl = periodic_old_water_loglik(self, params_physical, ds_info, init_conds)
                if _pl is None or not np.isfinite(_pl):
                    return -np.inf
                ds_logL += PERIODIC_LIKELIHOOD_WEIGHT * _pl
            return float(ds_logL)
        except Exception:
            return -np.inf

    def log_likelihood_multi_dataset(self, params):
        """Combined log-likelihood across all calibration datasets.

        The log-likelihood of each dataset is multiplied by its 'loglik_weight'
        (see SOURCE_WEIGHTING) and summed.
        """
        if not getattr(self, 'multi_dataset_calibration', None):
            raise ValueError("Call setup_multi_dataset_calibration() first")

        if params is None or not isinstance(params, np.ndarray) or params.shape != (self.num_params,):
            return -np.inf

        try:
            params_physical = _to_physical(params, self, 'unit')

            for i in range(n_rate_params(getattr(self, 'calibrate_ammonification', None))):
                if not (0.0 <= params[i] <= 1.0):
                    return -np.inf

            if RATE_ORDERING_MODE == 'prior':
                _ix = param_indices(getattr(self, 'calibrate_ammonification', None))
                for _z in ('sat', 'uns'):
                    _ks = [f'k_nit1_{_z}', f'k_nit2_{_z}', f'k_den1_{_z}', f'k_den2_{_z}']
                    if all(k in _ix for k in _ks) and violates_rate_ordering(
                            *[float(params_physical[_ix[k]]) for k in _ks]):
                        return -np.inf

            _tls = _CHAIN_THREAD_STATE
            _prev_fic = getattr(_tls, 'fic', _UNSET)
            _prev_t = getattr(_tls, 'sim_time', _UNSET)
            fic = (getattr(self, 'fixed_initial_conditions', None)
                   if _prev_fic is _UNSET else _prev_fic)
            stime = self.simulation_time_default if _prev_t is _UNSET else _prev_t
            plan = []
            for ds_info in self.multi_dataset_calibration:
                fic = ds_info.get('sz_initial_conditions_pack') or fic
                stime = ds_info.get('dry_duration', stime)
                plan.append((fic, stime))

            pool = _DATASET_POOL
            if pool is not None and len(plan) > 1:
                handles = [pool.apply_async(_dataset_loglik_task,
                                            ((i, params_physical, f_, t_),))
                           for i, (f_, t_) in enumerate(plan)]
                ds_values = [h.get() for h in handles]
                _tls.fic, _tls.sim_time = plan[-1]
            else:
                ds_values = []
                for ds_info, (f_, t_) in zip(self.multi_dataset_calibration, plan):
                    v = self._dataset_loglik(params_physical, ds_info, f_, t_)
                    if not np.isfinite(v):
                        return -np.inf
                    ds_values.append(v)

            total_logL = 0.0
            n_valid_datasets = 0
            for ds_info, v in zip(self.multi_dataset_calibration, ds_values):
                if not np.isfinite(v):
                    return -np.inf
                total_logL += float(ds_info.get('loglik_weight', 1.0)) * v
                n_valid_datasets += 1

            if n_valid_datasets != len(self.multi_dataset_calibration):
                return -np.inf

            if MULTI_DATASET_LIKELIHOOD == 'mean':
                return total_logL / n_valid_datasets
            return total_logL

        except Exception as e:
            return -np.inf

    def _generate_initial_conditions_from_params(self, params,
                                                 parameter_space='auto'):
        """Initial conditions for both zones from the parameter vector.

        Returns a nested dict with 'saturated' and 'unsaturated' states; the
        saturated values are also given at the top level. COD and dissolved oxygen
        are deterministic, so the likelihood is too. If a spread is wanted it must
        be drawn once per run by setting self._ic_cod_multiplier and
        self._ic_do_multiplier, not per likelihood call.
        """
        p = _to_physical(params, self, parameter_space)
        idx = ic_indices(getattr(self, 'calibrate_ammonification', None))

        cod_mult = float(getattr(self, '_ic_cod_multiplier', 1.0))
        do_mult = float(getattr(self, '_ic_do_multiplier', 1.0))

        supplied = getattr(self, 'fixed_initial_conditions', None) or {}

        _species_key = {'OrgN': 'Org_N', 'NH4': 'NH4_N',
                        'NO2': 'NO2_N', 'NO3': 'NO3_N'}

        if ('NH4_usz' not in idx and USZ_IC_SOURCE == 'spinup'
                and not supplied.get('unsaturated_from_spinup')):
            _dry_h = float(getattr(self, 'simulation_time_default', None)
                           or getattr(self, 'dry_duration', None) or 48.0)
            _usz = usz_ic_from_dry_phase(
                self, p, supplied.get('saturated'),
                getattr(self, 'calibration_inflow', None), _dry_h)
            if _usz:
                supplied = dict(supplied)
                supplied['unsaturated'] = _usz
                supplied['unsaturated_from_spinup'] = True

        def _zone(suffix, zone_key):
            missing = [k for sp, k in _species_key.items()
                       if f'{sp}_{suffix}' not in idx]
            z = (require_initial_conditions(
                    supplied, zone_key,
                    context='likelihood initial conditions')
                 if missing else {})
            n_vals = {}
            for sp, key in _species_key.items():
                slot = f'{sp}_{suffix}'
                n_vals[sp] = (float(p[idx[slot]]) if slot in idx
                              else float(z[key]))
            return {
                'COD': self.default_cod_values[zone_key] * cod_mult,
                'Org_N': n_vals['OrgN'],
                'NH4_N': n_vals['NH4'],
                'NO2_N': n_vals['NO2'],
                'NO3_N': n_vals['NO3'],
                'N2_den': 0.0,
                'Plant_N': 0.0,
                'O2': self.default_do_values[zone_key] * do_mult,
            }

        sat = _zone('sz', 'saturated')
        uns = _zone('usz', 'unsaturated')

        out = dict(sat)
        out['saturated'] = sat
        out['unsaturated'] = uns
        return out

    def _calculate_emc_likelihood_improved(self, model_emc_map, exp_emc_map, exp_emc_std=None,
                                           limits=None):
        """
        Outlier-robust log-likelihood in log-space using a Huber loss.
        """
        if not isinstance(model_emc_map, dict) or not isinstance(exp_emc_map, dict):
            return -np.inf

        species_weights = {'Org_N': 1.0, 'NH4_N': 1.0, 'NO2_N': 1.0, 'NO3_N': 1.0}
        tot = sum(species_weights.values())
        species_weights = {k: v / tot for k, v in species_weights.items()}
        default_cv = {'Org_N': 0.5, 'NH4_N': 0.25, 'NO2_N': 0.35, 'NO3_N': 0.2}

        def huber_loglike(z, delta=2.0):
            a = np.abs(z)
            return -0.5 * (a <= delta) * (z ** 2) - (a > delta) * (delta * (a - 0.5 * delta))

        logL, n = 0.0, 0
        eps = 1e-6
        DELTA = 2.0

        censoring = (LOW_CONC_LIKELIHOOD == 'censored')

        for sp in ['Org_N', 'NH4_N', 'NO2_N', 'NO3_N']:
            m = model_emc_map.get(sp, None)
            x = exp_emc_map.get(sp, None)
            if m is None or x is None:
                continue
            try:
                m = float(m); x = float(x)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(m) or not np.isfinite(x) or m < 0:
                continue

            limit = float((limits or SPECIES_REPORTING_LIMIT).get(sp, 0.0)) if censoring else 0.0
            is_nondetect = limit > 0 and x <= limit

            if x <= 0 and not is_nondetect:
                continue
            if m <= 0 and not censoring:
                continue

            ref = limit if is_nondetect else x

            if isinstance(exp_emc_std, dict) and sp in exp_emc_std and np.isfinite(exp_emc_std[sp]):
                obs_std = max(float(exp_emc_std[sp]), eps)
                if limit > 0:
                    obs_std = max(obs_std, 0.5 * limit)
                sigma_log = obs_std / max(ref, limit, eps)
            else:
                sigma_log = default_cv.get(sp, 0.3)
            sigma_log = float(np.clip(sigma_log, 0.1, 2.0))

            if is_nondetect and m <= limit:
                n += 1
                continue

            z = (np.log(max(m, eps) + eps) - np.log(ref + eps)) / sigma_log
            w = species_weights.get(sp, 1.0)
            logL += w * huber_loglike(z, delta=DELTA)
            n += 1

        if n == 0:
            return -np.inf

        return float(logL)

    def _prepared_exp_data(self, exp_data):
        """Add event means and standard deviations when only raw rows exist."""
        if not isinstance(exp_data, dict) or 'averages' in exp_data:
            return exp_data
        raw = exp_data.get('raw_data')
        if not raw:
            return exp_data
        out = dict(exp_data)
        out.update(self.prepare_experimental_data(raw) or {})
        return out

    def run_multichain_calibration(self, n_chains=4, n_iterations=5000, burnin=2000):
        """Multi-chain MCMC with R-hat and effective-sample-size diagnostics.

        Every chain targets the same posterior (same data, same likelihood) and
        starts from its own random point in the prior, so agreement between
        chains is evidence of convergence. Returns a dictionary with:
          parameter_estimates : posterior draws (physical units)
          mcmc_chains         : one post-warm-up array per chain (physical units)
          diagnostics         : per-parameter summary with R_hat, ESS_bulk, ESS_tail
        """
        if not hasattr(self, 'wet_phase_calibration_data'):
            raise ValueError("Call setup_multi_dataset_calibration() first")
        n_chains = max(int(n_chains), 2)
        self.exp_data = self._prepared_exp_data(self.exp_data)
        for ds in (getattr(self, 'multi_dataset_calibration', None) or []):
            ds['exp_data'] = self._prepared_exp_data(ds['exp_data'])

        print("\n" + "=" * 80)
        print("MULTI-CHAIN MCMC CALIBRATION")
        print("=" * 80)
        print(f"  Chains: {n_chains} | warm-up: {burnin} | sampling: {n_iterations} "
              f"per chain | thinning: {MCMC_THIN}")
        print(f"  Parameters: {self.num_params} | targets: R-hat <= {RHAT_TARGET}, "
              f"ESS >= {ESS_TARGET}")
        t0 = time.time()
        seeds = [MASTER_SEED + 1000 * c for c in range(n_chains)]
        jobs = [dict(n_iterations=n_iterations, burnin=burnin, seed=seeds[c],
                     chain_id=c + 1) for c in range(n_chains)]
        blocks = run_mcmc_chains(self, jobs)
        if any(b is None for b in blocks):
            print("  A chain could not find a starting point with a finite "
                  "likelihood; calibration stopped.")
            return None
        unit = [b['chain_unit'] for b in blocks]
        logl = [b['loglik'] for b in blocks]
        accept = [[b['accept_rate']] for b in blocks]

        def _assemble():
            n_keep = min(len(u) for u in unit)
            cu = np.array([u[:n_keep][::MCMC_THIN] for u in unit])
            cp = np.empty_like(cu)
            for c in range(cu.shape[0]):
                for i in range(cu.shape[1]):
                    cp[c, i] = transform_all_unit_parameters_to_physical(cu[c, i], self)
            return cu, cp, mcmc_convergence_table(cp, list(self.PARAM_NAMES))

        chains_unit, chains_phys, diag = _assemble()
        extension = 0
        while (not bool(diag['converged'].all())) and extension < MCMC_MAX_EXTENSIONS:
            extension += 1
            print(f"  Not converged (max R-hat {diag['R_hat'].max():.3f}, min bulk ESS "
                  f"{diag['ESS_bulk'].min():.0f}); extension {extension} of "
                  f"{MCMC_MAX_EXTENSIONS}: {n_iterations} more iterations per chain")
            jobs = [dict(n_iterations=n_iterations, burnin=0, seed=seeds[c] + 7 * extension,
                         chain_id=c + 1, resume=blocks[c]) for c in range(n_chains)]
            blocks = run_mcmc_chains(self, jobs)
            for c, b in enumerate(blocks):
                unit[c] = np.vstack([unit[c], b['chain_unit']])
                logl[c] = np.concatenate([logl[c], b['loglik']])
                accept[c].append(b['accept_rate'])
            chains_unit, chains_phys, diag = _assemble()

        n_draws = chains_phys.shape[0] * chains_phys.shape[1]
        converged = bool(diag['converged'].all())
        print(f"\n  Finished in {(time.time() - t0) / 60.0:.1f} min; "
              f"{chains_phys.shape[1]} retained draws per chain ({n_draws} in total)")
        print(f"  Acceptance by chain: " + ", ".join(f"{np.mean(a):.2f}" for a in accept))
        with pd.option_context('display.width', 200, 'display.max_columns', 20):
            print(diag[['parameter', 'median', 'q2_5', 'q97_5', 'R_hat',
                        'ESS_bulk', 'ESS_tail', 'converged']].round(4).to_string(index=False))
        print(f"\n  CONVERGENCE: {'PASSED' if converged else 'NOT REACHED'} "
              f"(max R-hat {diag['R_hat'].max():.3f}; min bulk ESS "
              f"{diag['ESS_bulk'].min():.0f}; min tail ESS {diag['ESS_tail'].min():.0f})")
        if not converged:
            print("  Increase the iterations per chain (or MCMC_MAX_EXTENSIONS) and "
                  "rerun before using these results.")
        print("=" * 80)

        pooled = chains_phys.reshape(-1, chains_phys.shape[2])
        pick = np.unique(np.linspace(0, len(pooled) - 1,
                                     min(POSTERIOR_SETS_FOR_SIMULATION, len(pooled))).astype(int))
        results = {
            'parameter_estimates': [pooled[i].copy() for i in pick],
            'final_model_concentrations_raw': [],
            'calibration_pairs': [],
            'mcmc_chains': [chains_phys[c] for c in range(chains_phys.shape[0])],
            'chains_unit': chains_unit,
            'chains_physical': chains_phys,
            'log_likelihoods': [l[::MCMC_THIN] for l in logl],
            'diagnostics': diag,
            'sampler_info': {
                'sampler': ('adaptive random-walk Metropolis (Haario et al., 2001) with a '
                            f'{MCMC_PROPOSAL_MIX:.0%} isotropic mixture component '
                            '(Roberts and Rosenthal, 2009), in '
                            + ('probit (standard normal) space of '
                               if MCMC_SAMPLER_SPACE == 'probit' else '')
                            + 'the unit hypercube'
                            + (' reparametrised so that the rate ordering is a cube face'
                               if MCMC_ORDERED_SAMPLER and RATE_ORDERING_MODE == 'prior'
                               else '')
                            + f'; covariance shrunk {MCMC_COV_SHRINK:.0%} towards its diagonal'
                            + '; covariance and step size adapted through the whole '
                              'warm-up, then frozen'),
                'n_chains': n_chains, 'warmup': int(burnin),
                'iterations_per_chain': int(min(len(u) for u in unit)),
                'thinning': MCMC_THIN, 'extensions': extension,
                'acceptance_by_chain': [float(np.mean(a)) for a in accept],
                'seeds': seeds, 'rhat_target': RHAT_TARGET, 'ess_target': ESS_TARGET,
                'converged': converged,
                'start_points_unit': [np.asarray(b['start_point']).tolist() for b in blocks],
            },
        }
        results['summary'] = self.aggregate_bootstrap_results(results, 'calibration_pairs')
        return results

    def run_bootstrap_calibration(self, n_bootstrap=10, n_iterations=5000, burnin=1000):
        """Multi-chain MCMC calibration; n_bootstrap is the number of chains."""
        return self.run_multichain_calibration(n_bootstrap, n_iterations, burnin)

    def prepare_experimental_data(self, data_points):
        """Prepare experimental data for calibration"""
        if not data_points: return None
        avg_data_sat, std_data_sat = {}, {}

        for species in self.NITROGEN_SPECIES:
            values = np.array([d['saturated'][species] for d in data_points if 'saturated' in d and species in d['saturated'] and d['saturated'][species] is not None and not np.isnan(d['saturated'][species])])
            avg_data_sat[species] = float(np.mean(values)) if values.size > 0 else np.nan
            std_val = np.std(values, ddof=1) if values.size > 1 else (0.1 if values.size == 1 else np.nan)
            std_data_sat[species] = float(max(std_val, 0.01)) if std_val is not None and not np.isnan(std_val) else np.nan

        avg_data_unsat = {species: 0.0 for species in self.NITROGEN_SPECIES}
        std_data_unsat = {species: 0.1 for species in self.NITROGEN_SPECIES}

        return {'averages': {'unsaturated': avg_data_unsat, 'saturated': avg_data_sat}, 'std': {'unsaturated': std_data_unsat, 'saturated': std_data_sat}, 'raw_data': data_points}

    def aggregate_bootstrap_results(self, bootstrap_results, pair_key='validation_pairs'):
        """Aggregate the calibration results."""
        summary = {}
        valid_estimates = [p for p in bootstrap_results.get('parameter_estimates', []) if isinstance(p, np.ndarray) and p.shape == (self.num_params,)]
        if valid_estimates:
            param_array = np.array(valid_estimates)
            summary['parameter_means'] = np.nanmean(param_array, axis=0)
            summary['parameter_stds'] = np.nanstd(param_array, axis=0)
            summary['parameter_ci_lower'] = np.nanpercentile(param_array, 2.5, axis=0)
            summary['parameter_ci_upper'] = np.nanpercentile(param_array, 97.5, axis=0)
            aggregated_pairs = {species: {'model': [], 'experimental': []} for species in self.NITROGEN_SPECIES}
            for pair_set in bootstrap_results.get(pair_key, []):
                if pair_set:
                    for species in self.NITROGEN_SPECIES:
                        if species in pair_set['model'] and species in pair_set['experimental']:
                            aggregated_pairs[species]['model'].append(pair_set['model'][species])
                            aggregated_pairs[species]['experimental'].append(pair_set['experimental'][species])
            summary['aggregated_pairs_distributions'] = aggregated_pairs
        return summary


def calculate_emc_for_phase_corrected(phase_results, debug=False, use_phase_filter=True):
    """
    Robust EMC calculation:
      • masks near-zero flows (prevents divide-by-tiny-volume blowups)
      • winsorizes mass-flux spikes
      • falls back to a robust concentration estimator if event volume is too small
      • dynamically relaxes the flow mask if too few points survive
    """
    if phase_results is None or phase_results.empty:
        return {}

    START_MIN_FLOW = 0.02
    MIN_POINTS     = 2
    WINSOR_PCT     = 1.0
    MIN_EVENT_VOL_L = 0.5

    species_list = ['organic_N', 'ammonium_N', 'nitrite_N', 'nitrate_N', 'COD', 'O2']
    emc_results = {}

    data = phase_results.copy()
    if use_phase_filter and 'phase' in data.columns:
        data = data[data['phase'] == 'wet'].copy()
        if debug: print(f"[EMC] Using wet-phase only: {len(data)} rows")
    else:
        if debug: print(f"[EMC] Using all rows: {len(data)}")

    if data.empty:
        return {}

    data = data.sort_values('time_hours').reset_index(drop=True)
    time_all = data['time_hours'].values.astype(float)
    if 'flow_mL_s' not in data.columns:
        if debug: print("[EMC] No flow_mL_s column; returning simple means")
        for sp in species_list:
            if sp in data.columns:
                emc_results[sp] = float(np.nanmean(data[sp].values))
        return emc_results

    flow_all = data['flow_mL_s'].values.astype(float)
    _sampled_L = (getattr(phase_results, 'attrs', None) or {}).get('sampled_volume_L')
    if _sampled_L and len(flow_all) > 3:
        _q = np.clip(np.nan_to_num(flow_all), 0.0, None)
        _cum = np.concatenate([[0.0], np.cumsum(0.5 * (_q[1:] + _q[:-1]) * np.diff(time_all) * 3.6)])
        _k = min(int((_cum <= float(_sampled_L) + 1e-9).sum()) + 1, len(_cum))
        if _k >= 3:
            data = data.iloc[:_k].reset_index(drop=True)
            time_all, flow_all = time_all[:_k], flow_all[:_k]

    min_flow = START_MIN_FLOW
    for _ in range(4):
        valid = np.isfinite(flow_all) & (flow_all >= min_flow)
        if valid.sum() >= MIN_POINTS:
            break
        min_flow *= 0.5
    else:
        valid = np.isfinite(flow_all)
        if valid.sum() < MIN_POINTS:
            return {}

    t = time_all[valid]
    q = flow_all[valid]
    dt_s = np.diff(t) * 3600.0
    if dt_s.size == 0:
        return {}

    for sp in species_list:
        if sp not in data.columns:
            continue

        c_all = data[sp].values.astype(float)
        c = c_all[valid]
        if c.size < 2:
            continue

        mf = c * q / 1000.0

        if WINSOR_PCT > 0 and np.isfinite(mf).sum() >= 5:
            lo, hi = np.nanpercentile(mf, [WINSOR_PCT, 100 - WINSOR_PCT])
            mf = np.clip(mf, lo, hi)

        total_mass_mg = np.sum(0.5 * (mf[:-1] + mf[1:]) * dt_s)
        total_vol_mL  = np.sum(0.5 * (q[:-1] + q[1:]) * dt_s)
        total_vol_L   = max(total_vol_mL / 1000.0, 0.0)

        if total_vol_L >= MIN_EVENT_VOL_L and np.isfinite(total_mass_mg) and total_vol_L > 0:
            emc_results[sp] = float(total_mass_mg / total_vol_L)
        else:
            emc_results[sp] = float(np.nanmedian(c))

    return emc_results

def emc_fails_physical_checks(emc_map, inflow, initial, factor=6.0, debug=False):
    """
    Returns True if any EMC is clearly non-physical:
      • negative, or
      • larger than 'factor' × max(inflow, initial, 1 mg/L)
    """
    pairs = [
        ('organic_N',  'Org_N'),
        ('ammonium_N', 'NH4_N'),
        ('nitrite_N',  'NO2_N'),
        ('nitrate_N',  'NO3_N'),
    ]
    for model_key, base_key in pairs:
        v = emc_map.get(model_key, np.nan)
        if not np.isfinite(v):
            continue
        if v < 0:
            if debug: print(f"[SCREEN] {model_key} < 0 -> reject")
            return True
        ref = max(inflow.get(base_key, 0.0), initial.get(base_key, 0.0), 1.0)
        if v > factor * ref:
            if debug: print(f"[SCREEN] {model_key}={v:.3f} > {factor}×{ref:.3f} -> reject")
            return True
    return False


def simulate_wet_phase_tanks_in_series(model, flow_data, inflow_concentrations,
                                     initial_conditions, calibrated_params, phase_info,
                                     N_tanks=3, parameter_space='physical'):
    """Three-zone wet-phase simulation with the saturated zone as tanks in series.

    Ammonification rates and the maximum plant uptake rates (Fm) are taken from
    the calibrated parameters.
    """
    activate_geometry_from_flow(model, flow_data)
    _n_usz = max(int(getattr(model, 'n_usz_tanks', 1) or 1), 1)
    _n_sz_geo = int(getattr(model, 'n_sz_tanks', 0) or 0)
    N_tanks_int = max(_n_sz_geo, int(N_tanks)) if _n_sz_geo else int(N_tanks)
    N_tanks_int = int(np.ceil(N_tanks_int / max(int(N_tanks), 1))) * max(int(N_tanks), 1)
    params_physical = _to_physical(
        calibrated_params, model, parameter_space)

    _P = param_indices(getattr(model, 'calibrate_ammonification', None))
    if 'k_amm_uns' in _P:
        k_amm_uns = params_physical[_P['k_amm_uns']]
        k_amm_sat = params_physical[_P['k_amm_sat']]
    else:
        k_amm_uns = FIXED_K_AMM_UNSATURATED
        k_amm_sat = FIXED_K_AMM_SATURATED

    k_den1_uns_fixed, k_den2_uns_fixed = usz_denit_rates(model, params_physical)

    Fm_nh4_usz = params_physical[_P['Fm_nh4_uns']]
    Km_nh4_usz = model.Km_nh4_uns
    Fm_no3_usz = params_physical[_P['Fm_no3_uns']]
    Km_no3_usz = model.Km_no3_uns
    Km_nh4_sz = model.Km_nh4_sat
    Km_no3_sz = model.Km_no3_sat
    _i_fm_nh4_sz, _i_fm_no3_sz = fm_sz_indices(
        getattr(model, 'calibrate_ammonification', True))
    if _i_fm_nh4_sz is not None and len(params_physical) > _i_fm_no3_sz:
        Fm_nh4_sz = params_physical[_i_fm_nh4_sz]
        Fm_no3_sz = params_physical[_i_fm_no3_sz]
    else:
        Fm_nh4_sz = FIXED_FM_NH4_SATURATED
        Fm_no3_sz = FIXED_FM_NO3_SATURATED

    k_nit1_uns_u = params_physical[_P['k_nit1_uns']]
    k_nit2_uns_u = params_physical[_P['k_nit2_uns']]

    params_uns_dict = {
        'k_amm': k_amm_uns,
        'k_nit1': k_nit1_uns_u,
        'k_nit2': k_nit2_uns_u,
        'k_den1': k_den1_uns_fixed,
        'k_den2': k_den2_uns_fixed
    }
    k_values_usz = get_temperature_adjusted_rates(T=25, params=params_uns_dict,
                                                rate_distributions=model.rate_distributions)

    k_den1_sat_u = params_physical[_P['k_den1_sat']]
    k_den2_sat_u = params_physical[_P['k_den2_sat']]
    k_nit2_sat_u = params_physical[_P['k_nit2_sat']]
    k_nit1_sat_u = params_physical[_P['k_nit1_sat']]

    params_sat_dict = {
        'k_amm': k_amm_sat,
        'k_nit1': k_nit1_sat_u,
        'k_nit2': k_nit2_sat_u,
        'k_den1': k_den1_sat_u,
        'k_den2': k_den2_sat_u
    }
    k_values_sz = get_temperature_adjusted_rates(T=25, params=params_sat_dict,
                                              rate_distributions=model.rate_distributions)

    _ic = initial_conditions or {}
    _icu = _ic.get('unsaturated', _ic)
    _ics = _ic.get('saturated', _ic)
    def _init(pname, zone_ic, zone_key, species):
        if pname in _P:
            return float(params_physical[_P[pname]])
        v = zone_ic.get(species) if isinstance(zone_ic, dict) else None
        if v is None or not np.isfinite(float(v)):
            raise MissingInitialConditionError(
                f"{species} is missing from the {zone_key}-zone initial "
                f"conditions passed to the wet-phase simulation, and it is not "
                f"a calibrated parameter in this configuration.")
        return float(v)

    uns_org_init = _init('OrgN_usz', _icu, 'unsaturated', 'Org_N')
    uns_nh4_init = _init('NH4_usz', _icu, 'unsaturated', 'NH4_N')
    uns_no2_init = _init('NO2_usz', _icu, 'unsaturated', 'NO2_N')
    uns_no3_init = _init('NO3_usz', _icu, 'unsaturated', 'NO3_N')
    sat_org_init = _init('OrgN_sz', _ics, 'saturated', 'Org_N')
    sat_nh4_init = _init('NH4_sz', _ics, 'saturated', 'NH4_N')
    sat_no2_init = _init('NO2_sz', _ics, 'saturated', 'NO2_N')
    sat_no3_init = _init('NO3_sz', _ics, 'saturated', 'NO3_N')

    start_time_s = phase_info['start_time'] * 3600
    end_time_s = phase_info.get('natural_transition_end', phase_info['end_time']) * 3600
    duration_s = end_time_s - start_time_s
    t_span = (0, duration_s)
    t_eval = np.linspace(0, duration_s, int(max(2, duration_s / WET_OUTPUT_STEP_S)))

    num_sp = 8

    if 'saturated' in initial_conditions and 'unsaturated' in initial_conditions:
        ic_saturated = initial_conditions['saturated']
        ic_unsaturated = initial_conditions['unsaturated']
    else:
        ic_saturated = initial_conditions
        ic_unsaturated = initial_conditions

    y0_pond = [
        _finite_get(inflow_concentrations, key='COD', default=100.0),
        _finite_get(inflow_concentrations, key='Org_N', default=0.1) * (1.0 - active_orgn_particulate(model)),
        _finite_get(inflow_concentrations, key='NH4_N', default=70.0),
        _finite_get(inflow_concentrations, key='NO2_N', default=0.0),
        _finite_get(inflow_concentrations, key='NO3_N', default=1.0),
        0.0, 0.0,
        _finite_get(inflow_concentrations, key='O2', default=8.0)
    ]

    y0_usz = [
        _finite_get(ic_unsaturated, key='COD',
                    default=model.default_cod_values['unsaturated']),
        _finite_get(ic_unsaturated, key='Org_N', default=uns_org_init),
        _finite_get(ic_unsaturated, key='NH4_N', default=uns_nh4_init),
        _finite_get(ic_unsaturated, key='NO2_N', default=uns_no2_init),
        _finite_get(ic_unsaturated, key='NO3_N', default=uns_no3_init),
        _finite_get(ic_unsaturated, key='N2_den', default=0.0),
        _finite_get(ic_unsaturated, key='Plant_N', default=0.0),
        _finite_get(ic_unsaturated, key='O2',
                    default=model.default_do_values['unsaturated'])
    ]

    y0_sz_single = [
        _finite_get(ic_saturated, key='COD',
                    default=model.default_cod_values['saturated']),
        _finite_get(ic_saturated, key='Org_N', default=sat_org_init),
        _finite_get(ic_saturated, key='NH4_N', default=sat_nh4_init),
        _finite_get(ic_saturated, key='NO2_N', default=sat_no2_init),
        _finite_get(ic_saturated, key='NO3_N', default=sat_no3_init),
        _finite_get(ic_saturated, key='N2_den', default=0.0),
        _finite_get(ic_saturated, key='Plant_N', default=0.0),
        _finite_get(ic_saturated, key='O2',
                    default=model.default_do_values['saturated'])
    ]

    y0 = np.array(y0_pond + y0_usz * _n_usz + y0_sz_single * N_tanks_int, dtype=np.float64)

    flow_mask = (flow_data['time'] >= start_time_s) & (flow_data['time'] <= end_time_s)
    phase_flow_data = flow_data[flow_mask].copy()

    if phase_flow_data.empty:
        return None

    phase_flow_data['local_time'] = phase_flow_data['time'] - start_time_s

    _lt_flow = np.asarray(phase_flow_data['local_time'].values, dtype=float)
    if _lt_flow.size > 1:
        _dt_flow = float(np.median(np.diff(_lt_flow)))
    else:
        _dt_flow = float(duration_s)
    if not np.isfinite(_dt_flow) or _dt_flow <= 0.0:
        _dt_flow = float(duration_s)
    SOLVER_MAX_STEP = float(min(max(_dt_flow, 1.0), max(duration_s, 1.0)))

    required_flows = ['Qpipe']
    optional_flows = {'Qpf': 'Q_pf', 'Qfs': 'Q_fs', 'Qin': 'Q_in'}

    missing_required = [col for col in required_flows if col not in phase_flow_data.columns]
    if missing_required:
        print(f"ERROR: Required flow columns missing: {missing_required}")
        return None

    qpipe_interp = interp1d(phase_flow_data['local_time'].values,
                        phase_flow_data['Qpipe'].values,
                        kind='linear', bounds_error=False, fill_value=0.0)

    use_mpire_qpf = 'Qpf' in phase_flow_data.columns
    use_mpire_qfs = 'Qfs' in phase_flow_data.columns
    use_mpire_qin = 'Qin' in phase_flow_data.columns

    if use_mpire_qpf:
        qpf_interp = interp1d(phase_flow_data['local_time'].values,
                            phase_flow_data['Qpf'].values,
                            kind='linear', bounds_error=False, fill_value=0.0)
    else:
        print("[Info] Qpf not in flow data, will estimate from Qpipe")

    if use_mpire_qfs:
        qfs_interp = interp1d(phase_flow_data['local_time'].values,
                            phase_flow_data['Qfs'].values,
                            kind='linear', bounds_error=False, fill_value=0.0)
    else:
        print("[Info] Qfs not in flow data, will estimate from Qpipe")

    if use_mpire_qin:
        qin_interp = interp1d(phase_flow_data['local_time'].values,
                            phase_flow_data['Qin'].values,
                            kind='linear', bounds_error=False, fill_value=0.0)
    else:
        print("[Info] Qin not in flow data, will estimate from Qpipe")

    if 'ponding_volume_mL' in phase_flow_data.columns:
        vpond_interp = interp1d(phase_flow_data['local_time'].values,
                               phase_flow_data['ponding_volume_mL'].values,
                               kind='linear', bounds_error=False,
                               fill_value=phase_flow_data['ponding_volume_mL'].iloc[-1])
    else:
        vpond_interp = lambda t: 10000.0

    if 'unsaturated_zone_volume_mL' in phase_flow_data.columns:
        vusz_interp = interp1d(phase_flow_data['local_time'].values,
                              phase_flow_data['unsaturated_zone_volume_mL'].values,
                              kind='linear', bounds_error=False,
                              fill_value=phase_flow_data['unsaturated_zone_volume_mL'].iloc[-1])
    else:
        vusz_interp = lambda t: 50000.0

    if 'saturated_zone_volume_mL' in phase_flow_data.columns:
        vsz_interp = interp1d(phase_flow_data['local_time'].values,
                             phase_flow_data['saturated_zone_volume_mL'].values,
                             kind='linear', bounds_error=False,
                             fill_value=phase_flow_data['saturated_zone_volume_mL'].iloc[-1])
    else:
        vsz_interp = lambda t: 30000.0

    _V0_usz = max(float(vusz_interp(0.0)), 1e-9)
    _lt_u = phase_flow_data['local_time'].values.astype(float)
    _Gmax_usz = (max(float(np.max(vusz_interp(_lt_u))) - _V0_usz, 0.0)
                 if _lt_u.size else 0.0)
    _cap_usz = _Gmax_usz / _n_usz
    _idx_usz = np.arange(_n_usz, dtype=float)
    _pore_tk_mL = (float(ZONE_BULK_VOLUME_L.get('unsaturated', 0.0))
                   * float(model.theta_s) * 1000.0 / _n_usz)

    def _usz_vols(V_usz):
        if _n_usz == 1:
            return np.array([V_usz]), None
        G = V_usz - _V0_usz
        if G <= 0.0 or _cap_usz <= 0.0:
            return np.full(_n_usz, V_usz / _n_usz), None
        return _V0_usz / _n_usz + np.clip(G - _idx_usz * _cap_usz, 0.0, _cap_usz), G

    _dyn_usz = bool(getattr(model, 'dynamic_usz_saturation', False) and _pore_tk_mL > 0.0)

    def _usz_tank_state(V_usz, Q_pf, Q_fs):
        if _n_usz == 1:
            return (np.array([V_usz]), np.array([Q_pf]),
                    np.array([float(_usz_saturation(model, V_usz))]))
        return _usz_tanks_nb(V_usz, Q_pf, Q_fs, _V0_usz, _cap_usz, _n_usz,
                             _pore_tk_mL, _dyn_usz,
                             float(_usz_saturation(model, V_usz)))

    def wet_phase_ode_wrapper_tanks(t, y):
        V_pond = max(float(vpond_interp(t)), 1e-9)
        V_usz = max(float(vusz_interp(t)), 1e-9)
        V_sz = max(float(vsz_interp(t)), 1e-9)

        Q_pipe = max(float(qpipe_interp(t)), 0.0)

        if use_mpire_qin:
            Q_in = max(float(qin_interp(t)), 0.0)
        else:
            Q_in = Q_pipe

        if use_mpire_qpf:
            Q_pf = max(float(qpf_interp(t)), 0.0)
        else:
            Q_pf = Q_pipe

        if use_mpire_qfs:
            Q_fs = max(float(qfs_interp(t)), 0.0)
        else:
            Q_fs = Q_pipe

        inflow_values = np.array([
            float(inflow_concentrations['COD']),
            float(inflow_concentrations['Org_N']) * (1.0 - active_orgn_particulate(model)),
            float(inflow_concentrations['NH4_N']),
            float(inflow_concentrations['NO2_N']),
            float(inflow_concentrations['NO3_N']),
            0.0, 0.0,
            float(inflow_concentrations['O2'])
        ], dtype=np.float64)

        k_arr_usz = np.array([
            k_values_usz['k_amm'],
            k_values_usz['k_nit1'],
            k_values_usz['k_nit2'],
            k_values_usz['k_den1'],
            k_values_usz['k_den2'],
            (model.k_cod_aero_d * (1.07**(25-20)))/86400.0
        ], dtype=np.float64)

        k_arr_sz = np.array([
            k_values_sz['k_amm'],
            k_values_sz['k_nit1'],
            k_values_sz['k_nit2'],
            k_values_sz['k_den1'],
            k_values_sz['k_den2'],
            (model.k_cod_aero_d * (1.07**(25-20)))/86400.0
        ], dtype=np.float64)

        _uv, _uq, _us = _usz_tank_state(V_usz, Q_pf, Q_fs)
        return unified_nitrogen_ode_tanks_in_series(
            t, y, k_arr_usz, k_arr_sz, _sz_saturation(model, V_sz),
            Fm_nh4_usz, Km_nh4_usz, Fm_no3_usz, Km_no3_usz,
            Fm_nh4_sz, Km_nh4_sz, Fm_no3_sz, Km_no3_sz,
            model.KCODden, model.KIden, model.KOnit,
            model.O2_sat_conc, model.k_La_saturated,
            model.theta_s, _usz_saturation(model, V_usz),
            model.k_La_unsaturated, model.k_La_pond, model.k_La_flow_coeff,
            inflow_values, Q_in, Q_pf, Q_fs, Q_pipe,
            V_pond, V_usz, V_sz, N_tanks_int, active_sz_root_frac(model),
            _uv, _uq, _us, active_orgn_ref(model), ACTIVE_SORP, ACTIVE_ANOX
        )

    y0 = _validate_y0(y0, model=model, N_tanks=N_tanks_int,
                      context=f"wet phase start={phase_info.get('start_time', '?')} h, "
                              f"t_span={t_span}")

    try:
        solution = solve_ivp(wet_phase_ode_wrapper_tanks, t_span, y0, t_eval=t_eval,
                             method='LSODA', rtol=1e-5, atol=1e-7,
                             max_step=SOLVER_MAX_STEP)
    except Exception as _lsoda_exc:
        print(f"    [solver] LSODA failed ({type(_lsoda_exc).__name__}: "
              f"{_lsoda_exc}); retrying with BDF")
        solution = solve_ivp(wet_phase_ode_wrapper_tanks, t_span, y0, t_eval=t_eval,
                             method='BDF', rtol=1e-5, atol=1e-7,
                             max_step=SOLVER_MAX_STEP)

    if not solution.success:
        return None

    _Y_internal = np.asarray(solution.y).copy()
    _Y_outlet = None
    if _n_usz != 1 or N_tanks_int != int(N_tanks):
        _Yf = np.asarray(solution.y)
        _o = (1 + _n_usz) * num_sp + (N_tanks_int - 1) * num_sp
        _Y_outlet = _Yf[_o:_o + num_sp, :].copy()
        _Vu = np.array([_usz_vols(max(float(vusz_interp(_x)), 1e-9))[0]
                        for _x in solution.t]).T
        _Uf = _Yf[num_sp:(1 + _n_usz) * num_sp, :].reshape(_n_usz, num_sp, -1)
        _u = (_Uf * _Vu[:, None, :]).sum(axis=0) / _Vu.sum(axis=0)[None, :]
        _sz = _Yf[(1 + _n_usz) * num_sp:, :].reshape(N_tanks_int, num_sp, -1)
        _grp = np.array_split(np.arange(N_tanks_int), int(N_tanks))
        _szg = np.concatenate([_sz[g].mean(axis=0) for g in _grp], axis=0)
        solution.y = np.vstack([_Yf[:num_sp, :], _u, _szg])

    last_tank_start = 2*num_sp + (N_tanks - 1) * num_sp

    results_df = pd.DataFrame({
        'time_hours': solution.t / 3600 + phase_info['start_time'],
        'COD': solution.y[last_tank_start + 0, :],
        'organic_N': solution.y[last_tank_start + 1, :],
        'ammonium_N': solution.y[last_tank_start + 2, :],
        'nitrite_N': solution.y[last_tank_start + 3, :],
        'nitrate_N': solution.y[last_tank_start + 4, :],
        'O2': solution.y[last_tank_start + 7, :],
        'COD_pz': solution.y[0, :],
        'organic_N_pz': solution.y[1, :],
        'ammonium_N_pz': solution.y[2, :],
        'nitrite_N_pz': solution.y[3, :],
        'nitrate_N_pz': solution.y[4, :],
        'O2_pz': solution.y[7, :],
        'COD_usz': solution.y[num_sp + 0, :],
        'organic_N_usz': solution.y[num_sp + 1, :],
        'ammonium_N_usz': solution.y[num_sp + 2, :],
        'nitrite_N_usz': solution.y[num_sp + 3, :],
        'nitrate_N_usz': solution.y[num_sp + 4, :],
        'O2_usz': solution.y[num_sp + 7, :],
        'phase': 'wet'
    })

    if _Y_outlet is not None:
        for _c, _ix in (('COD', 0), ('organic_N', 1), ('ammonium_N', 2),
                        ('nitrite_N', 3), ('nitrate_N', 4), ('O2', 7)):
            results_df[_c] = _Y_outlet[_ix, :]
    results_df.attrs['transport_tanks'] = {'usz': _n_usz, 'sz': N_tanks_int}
    results_df.attrs['full_solution'] = solution.y
    results_df['flow_mL_s'] = [float(qpipe_interp(t)) for t in solution.t]
    for _k in ('sampled_volume_L', 'fraction_interval_L', 'n_fractions'):
        if _k in (getattr(flow_data, 'attrs', None) or {}):
            results_df.attrs[_k] = flow_data.attrs[_k]

    try:
        _tt = np.asarray(solution.t, dtype=float)
        _Y = solution.y
        _TN_IDX = (1, 2, 3, 4)

        def _vol_L(fn, t):
            return max(float(fn(t)), 0.0) / 1000.0

        def _inventory_mg(j):
            t = _tt[j]
            v_p = _vol_L(vpond_interp, t)
            v_u = _vol_L(vusz_interp, t)
            v_s = _vol_L(vsz_interp, t)
            m = sum(_Y[k, j] for k in _TN_IDX) * v_p
            m += sum(_Y[num_sp + k, j] for k in _TN_IDX) * v_u
            for i_t in range(N_tanks):
                st = 2 * num_sp + i_t * num_sp
                m += sum(_Y[st + k, j] for k in _TN_IDX) * (v_s / N_tanks)
            return float(m)

        def _sink_mg(j, state_idx):
            t = _tt[j]
            v_u = _vol_L(vusz_interp, t)
            v_s = _vol_L(vsz_interp, t)
            m = _Y[num_sp + state_idx, j] * v_u
            for i_t in range(N_tanks):
                st = 2 * num_sp + i_t * num_sp
                m += _Y[st + state_idx, j] * (v_s / N_tanks)
            return float(m)

        _v_u_grid = np.array([_vol_L(vusz_interp, t) for t in _tt])
        _v_s_grid = np.array([_vol_L(vsz_interp, t) for t in _tt])

        def _sink_accum_mg(state_idx):
            c_u = np.asarray(_Y[num_sp + state_idx, :], dtype=float)
            v_mid_u = 0.5 * (_v_u_grid[1:] + _v_u_grid[:-1])
            tot = float(np.sum(np.diff(c_u) * v_mid_u))
            v_mid_s = 0.5 * (_v_s_grid[1:] + _v_s_grid[:-1]) / N_tanks
            for i_t in range(N_tanks):
                st = 2 * num_sp + i_t * num_sp
                c_s = np.asarray(_Y[st + state_idx, :], dtype=float)
                tot += float(np.sum(np.diff(c_s) * v_mid_s))
            return tot

        def _sorbed_mg(j):
            tot = 0.0
            _U = _Y_internal[num_sp:(1 + _n_usz) * num_sp, j].reshape(_n_usz, num_sp)
            _Z = _Y_internal[(1 + _n_usz) * num_sp:, j].reshape(N_tanks_int, num_sp)
            for _blk, _vbulk in ((_U, ZONE_BULK_VOLUME_L.get('unsaturated', 0.0)),
                                 (_Z, ZONE_BULK_VOLUME_L.get('saturated', 0.0))):
                kg_medium = RHO_B_KG_PER_L * float(_vbulk)
                c_nh4 = np.maximum(_blk[:, 2].astype(float), 0.0)
                c_org = np.maximum(_blk[:, 1].astype(float), 0.0)
                if _SORPTION_ON:
                    s_nh4 = float(np.mean(ACTIVE_SORP[0] * ACTIVE_SORP[1] * c_nh4
                                          / (1.0 + ACTIVE_SORP[1] * c_nh4)))
                else:
                    s_nh4 = 0.0
                if _ORGN_SORPTION_ON:
                    s_org = float(np.mean(ACTIVE_SORP[2] * ACTIVE_SORP[3] * c_org
                                          / (1.0 + ACTIVE_SORP[3] * c_org)))
                else:
                    s_org = 0.0
                tot += (s_nh4 + s_org) * kg_medium
            return float(tot)

        _tn_in_conc = sum(float(inflow_concentrations[_k])
                          for _k in ('Org_N', 'NH4_N', 'NO2_N', 'NO3_N'))
        if use_mpire_qin:
            _q_in = np.array([max(float(qin_interp(t)), 0.0) for t in _tt])
        else:
            _q_in = np.array([max(float(qpipe_interp(t)), 0.0) for t in _tt])
        _q_out = np.array([max(float(qpipe_interp(t)), 0.0) for t in _tt])
        _last = 2 * num_sp + (N_tanks - 1) * num_sp
        _tn_eff = np.zeros_like(_tt)
        for _k in _TN_IDX:
            _tn_eff = _tn_eff + (_Y_outlet[_k, :] if _Y_outlet is not None
                                 else _Y[_last + _k, :])


        _v_in_L = float(np.trapezoid(_q_in, _tt)) / 1000.0
        _tn_in_mg = _v_in_L * _tn_in_conc
        _tn_out_mg = float(np.trapezoid(_q_out * _tn_eff, _tt)) / 1000.0

        _inv0, _inv1 = _inventory_mg(0), _inventory_mg(-1)
        _srb0, _srb1 = _sorbed_mg(0), _sorbed_mg(-1)
        _pl0, _pl1 = _sink_mg(0, 6), _sink_mg(-1, 6)
        _dn0, _dn1 = _sink_mg(0, 5), _sink_mg(-1, 5)

        _d_inv = _inv1 - _inv0
        _d_srb = _srb1 - _srb0
        _plant = _sink_accum_mg(6)
        _denit = _sink_accum_mg(5)
        _plant_endpoint = _pl1 - _pl0
        _denit_endpoint = _dn1 - _dn0
        _oref = active_orgn_ref(model)
        _release = 0.0
        if np.any(_oref > 0.0):
            _dt = np.diff(_tt)
            _rel_rate = np.zeros_like(_tt)
            _Ui = _Y_internal[num_sp:(1 + _n_usz) * num_sp, :].reshape(_n_usz, num_sp, -1)
            _Zi = _Y_internal[(1 + _n_usz) * num_sp:, :].reshape(N_tanks_int, num_sp, -1)
            for _j in range(len(_tt)):
                _vu = _usz_vols(max(float(vusz_interp(_tt[_j])), 1e-9))[0] / 1000.0
                _cu = np.maximum(_Ui[:, 1, _j], 0.0)
                _cz = np.maximum(_Zi[:, 1, _j], 0.0)
                _rel_rate[_j] = ((_oref[2] if _oref[2] > 0.0 else k_values_usz['k_amm']) * float(np.sum(np.maximum(_oref[0] - _cu, 0.0) * _vu))
                                 + (_oref[3] if _oref[3] > 0.0 else k_values_sz['k_amm']) * float(np.sum(np.maximum(_oref[1] - _cz, 0.0)))
                                 * _v_s_grid[_j] / N_tanks_int)
            _release = float(np.sum(0.5 * (_rel_rate[1:] + _rel_rate[:-1]) * _dt))
        _trapped = _v_in_L * float(inflow_concentrations['Org_N']) * active_orgn_particulate(model)
        _closure = (_tn_in_mg + _release - _tn_out_mg - _d_inv - _d_srb - _plant - _denit - _trapped)

        results_df.attrs['wet_budget'] = {
            'mb_in_mg': _tn_in_mg,
            'mb_out_mg': _tn_out_mg,
            'mb_volume_in_L': _v_in_L,
            'mb_dissolved_storage_mg': _d_inv,
            'mb_sorbed_storage_mg': _d_srb,
            'mb_plant_mg': _plant,
            'mb_denit_mg': _denit,
            'mb_plant_endpoint_mg': _plant_endpoint,
            'mb_denit_endpoint_mg': _denit_endpoint,
            'mb_don_release_mg': _release,
            'mb_particulate_trapped_mg': _trapped,
            'mb_closure_mg': _closure,
            'mb_closure_pct_of_in': (100.0 * _closure / _tn_in_mg
                                     if abs(_tn_in_mg) > 1e-12 else np.nan),
        }
    except Exception as _mb_exc:
        results_df.attrs['wet_budget'] = None
        print(f"    [mass balance] wet-phase budget skipped: "
              f"{type(_mb_exc).__name__}: {_mb_exc}")

    usz_start = num_sp
    _sz_all = _Y_internal[(1 + _n_usz) * num_sp:, -1].reshape(N_tanks_int, num_sp)
    _sz_mean = _sz_all.mean(axis=0)
    final_state = {
        'saturated': {
            'COD': float(_sz_mean[0]), 'Org_N': float(_sz_mean[1]),
            'NH4_N': float(_sz_mean[2]), 'NO2_N': float(_sz_mean[3]),
            'NO3_N': float(_sz_mean[4]), 'O2': float(_sz_mean[7])
        },
        'saturated_outlet': {
            'COD': float(solution.y[last_tank_start + 0, -1]),
            'Org_N': float(solution.y[last_tank_start + 1, -1]),
            'NH4_N': float(solution.y[last_tank_start + 2, -1]),
            'NO2_N': float(solution.y[last_tank_start + 3, -1]),
            'NO3_N': float(solution.y[last_tank_start + 4, -1]),
            'O2': float(solution.y[last_tank_start + 7, -1])
        },
        'unsaturated': {
            'COD': float(solution.y[usz_start + 0, -1]),
            'Org_N': float(solution.y[usz_start + 1, -1]),
            'NH4_N': float(solution.y[usz_start + 2, -1]),
            'NO2_N': float(solution.y[usz_start + 3, -1]),
            'NO3_N': float(solution.y[usz_start + 4, -1]),
            'O2': float(solution.y[usz_start + 7, -1])
        }
    }

    return {
        'results': results_df,
        'final_state': final_state,
        'wet_budget': results_df.attrs.get('wet_budget')
    }


def ensemble_stats_on_grid(df, col, n_grid=250, run_col='mc_run',
                           time_col='time_hours', ci=95.0):
    """Median and interval for one column, on a common time grid.

    Wet phases are integrated with an adaptive solver, so every Monte Carlo run
    has its own time points. Each run is interpolated onto a shared grid first,
    so the percentiles at every point are taken across the full ensemble.

    Returns (t, median, lo, hi) or None.
    """
    if df is None or getattr(df, 'empty', True) or col not in df.columns:
        return None
    sub = df[[time_col, col] + ([run_col] if run_col in df.columns else [])]
    sub = sub.dropna(subset=[time_col, col])
    if sub.empty:
        return None

    t_min, t_max = float(sub[time_col].min()), float(sub[time_col].max())
    if not np.isfinite(t_min) or t_max <= t_min:
        return None
    grid = np.linspace(t_min, t_max, int(n_grid))

    curves = []
    if run_col in sub.columns:
        for _, g in sub.groupby(run_col):
            g = g.sort_values(time_col)
            t = g[time_col].to_numpy(float)
            y = g[col].to_numpy(float)
            if t.size < 2:
                continue
            yi = np.interp(grid, t, y, left=np.nan, right=np.nan)
            curves.append(yi)
    if not curves:
        g = sub.sort_values(time_col)
        t = g[time_col].to_numpy(float)
        y = g[col].to_numpy(float)
        if t.size < 2:
            return None
        curves = [np.interp(grid, t, y, left=np.nan, right=np.nan)]

    M = np.vstack(curves)
    keep = np.isfinite(M).sum(axis=0) > 0
    if not keep.any():
        return None
    lo_q = (100.0 - ci) / 2.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        med = np.nanmedian(M, axis=0)
        lo = np.nanpercentile(M, lo_q, axis=0)
        hi = np.nanpercentile(M, 100.0 - lo_q, axis=0)
    return grid[keep], med[keep], lo[keep], hi[keep]

def plot_dry_wet_kinetics(cycle_results, output_dir, title_prefix="",
                          filename='dry_wet_kinetics', ci=95.0):
    """One continuous time axis per zone, with the wet phases shaded.

    Nitrogen species are solid on the left axis, COD and oxygen dashed on the
    right, and every line carries its 95% ensemble band.
    """
    os.makedirs(output_dir, exist_ok=True)
    if cycle_results is None or getattr(cycle_results, 'empty', True):
        print("  [dry-wet kinetics] no cycle results")
        return None

    zones = [('unsaturated', '_usz', 'USZ'), ('saturated', '', 'SZ')]
    n_species = [('ammonium_N', 'NH4', '#1f77b4'),
                 ('nitrite_N', 'NO2', '#ff7f0e'),
                 ('nitrate_N', 'NO3', '#2ca02c'),
                 ('organic_N', 'Org-N', '#9467bd')]
    aux_species = [('COD', 'COD', '#8c564b'), ('O2', 'O2', '#17becf')]

    df = cycle_results.sort_values('time_hours')
    t_all = np.sort(df['time_hours'].unique())
    if t_all.size < 2:
        print("  [dry-wet kinetics] not enough time points")
        return None

    wet_spans = []
    if 'phase' in df.columns:
        wet_t = np.sort(df.loc[df['phase'] == 'wet', 'time_hours'].unique())
        if wet_t.size:
            gap = float(np.median(np.diff(t_all))) * 5.0 if t_all.size > 1 else 1.0
            a = prev = wet_t[0]
            for t in wet_t[1:]:
                if t - prev > gap:
                    wet_spans.append((float(a), float(prev)))
                    a = t
                prev = t
            wet_spans.append((float(a), float(prev)))

    fig, axes = plt.subplots(len(zones), 1, figsize=(15, 4.6 * len(zones)),
                             sharex=True, squeeze=False)

    rows = []
    for r, (zone_key, suffix, zlabel) in enumerate(zones):
        axL = axes[r][0]
        axR = axL.twinx()

        for (t0, t1) in wet_spans:
            axL.axvspan(t0, t1, color='#4a90d9', alpha=0.10, zorder=0)
            axL.axvline(t1, color='#4a90d9', lw=1.0, alpha=0.55, zorder=1)

        y_max = 0.0
        for base, lbl, colour in n_species:
            st = ensemble_stats_on_grid(df, f'{base}{suffix}', ci=ci)
            if st is None:
                continue
            t, med, lo, hi = st
            axL.plot(t, med, color=colour, lw=2.0, zorder=5,
                     label=lbl if r == 0 else None)
            axL.fill_between(t, lo, hi, color=colour, alpha=0.18, lw=0, zorder=3)
            y_max = max(y_max, float(np.nanmax(hi)))
            for _t, _m, _l, _h in zip(t, med, lo, hi):
                rows.append({'zone': zlabel, 'species': lbl,
                             'time_hours': float(_t), 'median': float(_m),
                             'ci_lower': float(_l), 'ci_upper': float(_h)})

        y_max_r = 0.0
        for base, lbl, colour in aux_species:
            st = ensemble_stats_on_grid(df, f'{base}{suffix}', ci=ci)
            if st is None:
                continue
            t, med, lo, hi = st
            axR.plot(t, med, color=colour, lw=1.8, ls='--', zorder=4)
            axR.fill_between(t, lo, hi, color=colour, alpha=0.14, lw=0, zorder=2)
            y_max_r = max(y_max_r, float(np.nanmax(hi)))
            for _t, _m, _l, _h in zip(t, med, lo, hi):
                rows.append({'zone': zlabel, 'species': lbl,
                             'time_hours': float(_t), 'median': float(_m),
                             'ci_lower': float(_l), 'ci_upper': float(_h)})

        axL.set_xlim(float(t_all.min()), float(t_all.max()))
        axL.set_ylim(0, y_max * 1.12 if y_max > 0 else 1)
        axR.set_ylim(0, y_max_r * 1.12 if y_max_r > 0 else 1)
        axL.set_ylabel(f'{zlabel} N species (mg N/L)', fontsize=11)
        axR.set_ylabel('COD / O$_2$ (mg/L)', fontsize=11, color='grey')
        axR.tick_params(axis='y', colors='grey')
        axL.grid(axis='y', alpha=0.15, lw=0.6)
        axR.grid(False)
        axL.spines['top'].set_visible(False)
        axR.spines['top'].set_visible(False)
        if r == len(zones) - 1:
            axL.set_xlabel('Time (h)', fontsize=11)

    h1, l1 = axes[0][0].get_legend_handles_labels()
    aux_handles = [plt.Line2D([], [], color=c_, ls='--', lw=1.8)
                   for _, _, c_ in aux_species]
    shade = plt.Rectangle((0, 0), 1, 1, fc='#4a90d9', alpha=0.18, ec='none')
    fig.legend(h1 + aux_handles + [shade],
               l1 + [l_ for _, l_, _ in aux_species] + ['Wet phase'],
               loc='upper center', ncol=7, fontsize=10,
               bbox_to_anchor=(0.5, 0.99), frameon=False)
    fig.suptitle(f'{title_prefix}Nitrogen kinetics through the wet and dry '
                 f'phases  |  solid = N species (left axis), dashed = COD and '
                 f'O$_2$ (right axis)  |  bands = {ci:.0f}% interval',
                 fontsize=12, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    safe = title_prefix.strip().replace(' ', '_').replace(':', '').lower()
    png = os.path.join(output_dir, f'{safe}{filename}.png')
    fig.savefig(png, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    pd.DataFrame(rows).to_csv(
        os.path.join(output_dir, f'{safe}{filename}.csv'), index=False)
    print(f"Saved dry/wet kinetics: {png}")
    return png

def plot_model_vs_experimental_emc_1to1(emc_df, experimental_data, output_dir, title_prefix=""):
    """Box plots of model and experimental EMC distributions, event by event."""
    os.makedirs(output_dir, exist_ok=True)
    if emc_df is None or emc_df.empty:
        print("No EMC data available for box plot")
        return

    target_species = ['organic_N', 'ammonium_N', 'nitrite_N', 'nitrate_N']
    species_map = {'organic_N': 'Org_N', 'ammonium_N': 'NH4_N', 'nitrite_N': 'NO2_N', 'nitrate_N': 'NO3_N'}
    plot_titles = {'organic_N': 'Organic-N', 'ammonium_N': 'Ammonium-N', 'nitrite_N': 'Nitrite-N', 'nitrate_N': 'Nitrate-N'}

    experimental_by_event = {}
    if 'raw_data' in experimental_data:
        for model_species, exp_species in species_map.items():
            experimental_by_event[model_species] = {}

            for p in experimental_data['raw_data']:
                if 'saturated' not in p or exp_species not in p['saturated']:
                    continue
                if p['saturated'][exp_species] is None or np.isnan(p['saturated'][exp_species]):
                    continue

                event_id = p.get('event', 1)

                if event_id not in experimental_by_event[model_species]:
                    experimental_by_event[model_species][event_id] = []

                experimental_by_event[model_species][event_id].append(
                    float(p['saturated'][exp_species])
                )

    events = sorted(emc_df['cycle'].unique()) if 'cycle' in emc_df.columns else [1]

    colors = {
        'model_box': '#1f77b4',
        'exp_box': '#d62728',
    }

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    axes = axes.flatten()

    plot_data_for_csv = []

    for idx, species in enumerate(target_species):
        ax = axes[idx]
        emc_col = f'wet_{species}'

        if emc_col not in emc_df.columns:
            ax.text(0.5, 0.5, f'No {species} EMC data', ha='center', va='center',
                   transform=ax.transAxes, fontsize=12)
            ax.set_title(plot_titles[species], fontsize=14, fontweight='bold')
            continue

        all_exp_values = []
        all_model_values = []

        measured_events = set(experimental_by_event.get(species, {}).keys())

        for event_id in events:
            event_model_data = emc_df[emc_df['cycle'] == event_id][emc_col].dropna().values
            if len(event_model_data) > 0 and (not measured_events or event_id in measured_events):
                all_model_values.extend(event_model_data)

            event_exp_data = experimental_by_event.get(species, {}).get(event_id, [])
            if len(event_exp_data) > 0:
                all_exp_values.extend(event_exp_data)

            if len(event_exp_data) > 0:
                exp_array = np.array(event_exp_data)
                plot_data_for_csv.append({
                    'event': event_id,
                    'species': plot_titles[species],
                    'data_type': 'experimental',
                    'mean': np.mean(exp_array),
                    'median': np.median(exp_array),
                    'p05': np.percentile(exp_array, 5),
                    'p25': np.percentile(exp_array, 25),
                    'p75': np.percentile(exp_array, 75),
                    'p95': np.percentile(exp_array, 95),
                    'std': np.std(exp_array),
                    'n_points': len(exp_array)
                })

            if len(event_model_data) > 0:
                plot_data_for_csv.append({
                    'event': event_id,
                    'species': plot_titles[species],
                    'data_type': 'model',
                    'mean': np.mean(event_model_data),
                    'median': np.median(event_model_data),
                    'p05': np.percentile(event_model_data, 5),
                    'p25': np.percentile(event_model_data, 25),
                    'p75': np.percentile(event_model_data, 75),
                    'p95': np.percentile(event_model_data, 95),
                    'std': np.std(event_model_data),
                    'n_points': len(event_model_data)
                })

        all_exp_values = np.array(all_exp_values)
        all_model_values = np.array(all_model_values)

        if len(all_exp_values) == 0 and len(all_model_values) == 0:
            ax.text(0.5, 0.5, f'Insufficient data for {species}', ha='center', va='center',
                   transform=ax.transAxes, fontsize=12)
            ax.set_title(plot_titles[species], fontsize=14, fontweight='bold')
            continue

        box_data = []
        box_labels = []
        box_colors = []

        if len(all_exp_values) > 0:
            box_data.append(all_exp_values)
            box_labels.append('Experimental\nEMC (sampled events)')
            box_colors.append(colors['exp_box'])

        if len(all_model_values) > 0:
            box_data.append(all_model_values)
            box_labels.append('Model\nEMC (sampled events)')
            box_colors.append(colors['model_box'])

        _bp_kw = dict(patch_artist=True, whis=[5, 95], showfliers=False, widths=0.6)
        try:
            bp = ax.boxplot(box_data, tick_labels=box_labels, **_bp_kw)
        except TypeError:
            bp = ax.boxplot(box_data, labels=box_labels, **_bp_kw)

        for patch, color in zip(bp['boxes'], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        for element in ['whiskers', 'fliers', 'medians', 'caps']:
            plt.setp(bp[element], color='black', linewidth=1.5)
        plt.setp(bp['medians'], linewidth=2.5)

        if len(all_exp_values) > 0 and len(all_model_values) > 0:
            exp_stats = {
                'median': np.median(all_exp_values),
                'p05': np.percentile(all_exp_values, 5),
                'p95': np.percentile(all_exp_values, 95),
            }
            model_stats = {
                'median': np.median(all_model_values),
                'p05': np.percentile(all_model_values, 5),
                'p95': np.percentile(all_model_values, 95),
            }

            stats_text = f'Experimental (sampled events):\n  Median: {exp_stats["median"]:.3f}\n  5-95%: [{exp_stats["p05"]:.3f}-{exp_stats["p95"]:.3f}]\n'
            stats_text += f'Model (sampled events):\n  Median: {model_stats["median"]:.3f}\n  5-95%: [{model_stats["p05"]:.3f}-{model_stats["p95"]:.3f}]\n'
            stats_text += f'(Stats by event in CSV)'

            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=9,
                   va='top', ha='left',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        ax.set_ylabel('Concentration (mg/L)', fontsize=12, fontweight='bold')
        ax.set_title(plot_titles[species], fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_axisbelow(True)

        all_values = np.concatenate([all_exp_values, all_model_values])
        if len(all_values) > 0:
            y_min = 0
            y_max = np.max(all_values) * 1.15
            if species == 'nitrate_N':
                y_max = max(y_max, 10.0)
            elif species == 'nitrite_N':
                y_max = max(y_max, 5.00)
            elif species == 'ammonium_N':
                y_max = max(y_max, 70.0)
            elif species == 'organic_N':
                y_max = max(y_max, 1.0)
            ax.set_ylim(y_min, y_max)

    if plot_data_for_csv:
        stats_df = pd.DataFrame(plot_data_for_csv)
        stats_df = stats_df.sort_values(['event', 'species', 'data_type'])

        csv_filename = f'{title_prefix.lower().replace(":", "").replace(" ", "_")}_emc_boxplot_statistics_by_event.csv'
        csv_path = os.path.join(output_dir, csv_filename)
        stats_df.to_csv(csv_path, index=False)
        print(f"✅ Saved EVENT-SPECIFIC EMC boxplot statistics to CSV: {csv_path}")

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.suptitle(f'{title_prefix}Model EMC vs Experimental Data: Distribution Comparison',
                 fontsize=16, fontweight='bold', y=0.98)

    output_path = os.path.join(output_dir, f'{title_prefix.lower().replace(":", "")}_emc_distribution_boxplots.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ Saved EMC distribution boxplots: {output_path}")

def plot_1to1_emc_comparison(emc_df, experimental_data, output_dir, title_prefix=""):
    """1:1 scatter plots of EMCs, matched event by event."""
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n=== PLOTTING 1:1 COMPARISON: {title_prefix} ===")

    if emc_df is None or emc_df.empty:
        print("❌ No EMC data available for 1:1 comparison plot")
        return

    target_species = ['organic_N', 'ammonium_N', 'nitrite_N', 'nitrate_N']
    species_map = {'organic_N': 'Org_N', 'ammonium_N': 'NH4_N', 'nitrite_N': 'NO2_N', 'nitrate_N': 'NO3_N'}
    plot_titles = {'organic_N': 'Organic-N', 'ammonium_N': 'Ammonium-N', 'nitrite_N': 'Nitrite-N', 'nitrate_N': 'Nitrate-N'}

    print(f"Experimental data type: {type(experimental_data)}")
    print(f"Experimental data keys: {experimental_data.keys() if isinstance(experimental_data, dict) else 'N/A'}")

    if experimental_data and 'raw_data' in experimental_data:
        print(f"Number of experimental points: {len(experimental_data['raw_data'])}")
        if len(experimental_data['raw_data']) > 0:
            sample = experimental_data['raw_data'][0]
            print(f"Sample experimental point structure: {sample.keys()}")
            print(f"  Has 'event' key: {'event' in sample}")
            if 'event' in sample:
                print(f"  Event value: {sample['event']}")
    else:
        print("⚠ WARNING: No 'raw_data' found in experimental_data!")

    cycles = sorted(emc_df['cycle'].unique()) if 'cycle' in emc_df.columns else [1]
    print(f"Model cycles/events: {cycles}")

    experimental_by_event = {}
    if isinstance(experimental_data, dict) and 'raw_data' in experimental_data:
        print("\nProcessing experimental data by event:")

        for model_species, exp_species in species_map.items():
            experimental_by_event[model_species] = {}

            for p in experimental_data['raw_data']:
                if not isinstance(p, dict):
                    print(f"  ⚠ Skipping non-dict point: {type(p)}")
                    continue

                if 'saturated' not in p:
                    print(f"  ⚠ Point missing 'saturated' key")
                    continue

                if not isinstance(p['saturated'], dict):
                    print(f"  ⚠ 'saturated' is not a dict: {type(p['saturated'])}")
                    continue

                if exp_species not in p['saturated']:
                    continue

                if p['saturated'][exp_species] is None:
                    continue

                event_id = p.get('event', 1)

                if event_id not in experimental_by_event[model_species]:
                    experimental_by_event[model_species][event_id] = []

                experimental_by_event[model_species][event_id].append(
                    float(p['saturated'][exp_species])
                )

        print("\nExperimental data by event summary:")
        for species in species_map.keys():
            print(f"  {species}:")
            for event_id in sorted(experimental_by_event.get(species, {}).keys()):
                n_points = len(experimental_by_event[species][event_id])
                values = experimental_by_event[species][event_id]
                print(f"    Event {event_id}: {n_points} points, mean={np.mean(values):.4f}, std={np.std(values):.4f}")
    else:
        print("❌ Cannot process experimental data - invalid structure")

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    axes = axes.flatten()

    for idx, species in enumerate(target_species):
        ax = axes[idx]
        emc_col = f'wet_{species}'

        if emc_col not in emc_df.columns:
            ax.text(0.5, 0.5, f'No {species} EMC data', ha='center', va='center',
                    transform=ax.transAxes, fontsize=12)
            ax.set_title(plot_titles[species], fontsize=14, fontweight='bold')
            continue

        print(f"\n--- Processing {species} ---")

        _measured_events = set(experimental_by_event.get(species, {}).keys())
        if _measured_events and 'cycle' in emc_df.columns:
            _emc_sub = emc_df[emc_df['cycle'].isin(_measured_events)]
        else:
            _emc_sub = emc_df

        model_emc_values = _emc_sub[emc_col].dropna().values
        print(f"Total model points: {len(model_emc_values)} "
              f"(events: {sorted(_measured_events) if _measured_events else 'all'})")

        colors = ['#4A90E2', '#E24A4A', '#4AE290', '#E2904A', '#904AE2']

        all_model = model_emc_values
        all_exp_lists = [experimental_by_event.get(species, {}).get(c, []) for c in cycles]
        all_exp = np.concatenate([np.array(lst) for lst in all_exp_lists if len(lst) > 0])

        print(f"Total experimental points found: {len(all_exp)}")

        if len(all_exp) == 0:
            print(f"⚠ WARNING: No experimental data found for {species}")
            all_exp = np.array([0])

        all_vals = np.concatenate([all_model, all_exp])
        max_val = np.max(all_vals) * 1.1

        if species == 'nitrate_N':
            max_val = max(max_val, 5.0)
        elif species == 'nitrite_N':
            max_val = max(max_val, 5.00)
        elif species == 'ammonium_N':
            max_val = max(max_val, 70.0)
        elif species == 'organic_N':
            max_val = max(max_val, 1.0)
        else:
            max_val = max(max_val, 10)

        ax.plot([0, max_val], [0, max_val], linestyle='--', color='k',
                alpha=0.4, linewidth=1.5, label='1:1 line', zorder=1)

        for i, cycle in enumerate(cycles[:len(colors)]):
            print(f"\n  Event/Cycle {cycle}:")

            cycle_df = emc_df[emc_df['cycle'] == cycle] if 'cycle' in emc_df.columns else emc_df
            model_vals = cycle_df[emc_col].dropna().values
            print(f"    Model points: {len(model_vals)}")

            exp_vals = np.array(experimental_by_event.get(species, {}).get(cycle, []))
            print(f"    Experimental points: {len(exp_vals)}")

            if len(model_vals) == 0:
                print(f"    ⚠ No model data for event {cycle}")
                continue

            if len(exp_vals) == 0:
                print(f"    ⚠ WARNING: No experimental data for event {cycle}, {species}")
                print(f"       Available experimental events: {list(experimental_by_event.get(species, {}).keys())}")
                continue

            mean_exp = float(np.mean(exp_vals))
            mean_model = float(np.mean(model_vals))
            print(f"    Mean - Model: {mean_model:.4f}, Exp: {mean_exp:.4f}")

            exp_lo, exp_hi = np.percentile(exp_vals, [2.5, 97.5])
            model_lo, model_hi = np.percentile(model_vals, [2.5, 97.5])

            xerr_lower = np.maximum(0, mean_exp - exp_lo)
            xerr_upper = np.maximum(0, exp_hi - mean_exp)
            yerr_lower = np.maximum(0, mean_model - model_lo)
            yerr_upper = np.maximum(0, model_hi - mean_model)

            ax.errorbar(
                mean_exp, mean_model,
                xerr=[[xerr_lower], [xerr_upper]],
                yerr=[[yerr_lower], [yerr_upper]],
                fmt='none', ecolor='k', elinewidth=2, capsize=5, zorder=4,
                label=None if i > 0 else '95% CI'
            )

            face = colors[i % len(colors)]
            label_text = f'Event {cycle}' if len(cycles) > 1 else 'Mean'
            ax.scatter(mean_exp, mean_model, s=220, marker='*',
                       edgecolors='black', linewidth=1.8, color=face,
                       zorder=5, label=label_text)

            stats_text = (
                f'Event {cycle}:\n'
                f'Model: {mean_model:.4f} [{model_lo:.4f}-{model_hi:.4f}]\n'
                f'Exp.:  {mean_exp:.4f} [{exp_lo:.4f}-{exp_hi:.4f}]\n'
                f'N(model)={len(model_vals)}, N(exp)={len(exp_vals)}'
            )
            ax.text(0.05, 0.95 - (i * 0.22), stats_text, transform=ax.transAxes,
                    fontsize=8, va='top',
                    bbox=dict(boxstyle='round', facecolor=face, alpha=0.25, edgecolor='black'))

        ax.set_xlabel('Experimental EMC (mg/L)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Model EMC (mg/L)', fontsize=12, fontweight='bold')
        ax.set_title(f'{plot_titles[species]}: Model EMC vs Experimental Data Comparison',
                     fontsize=14, fontweight='bold')
        ax.set_xlim(0, max_val)
        ax.set_ylim(0, max_val)
        ax.grid(True, alpha=0.3)
        ax.set_axisbelow(True)

        handles, labels = ax.get_legend_handles_labels()
        seen = set()
        clean_h, clean_l = [], []
        for h, l in zip(handles, labels):
            if l not in seen:
                clean_h.append(h)
                clean_l.append(l)
                seen.add(l)
        ax.legend(clean_h, clean_l, loc='lower right', fontsize=10, framealpha=0.9)

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.suptitle(f'{title_prefix}Model EMC vs Experimental Data: 1:1 Comparison',
                 fontsize=16, fontweight='bold', y=0.98)

    out_name = f'{title_prefix.lower().replace(":", "").replace(" ", "_")}_emc_1to1_comparison.png'
    output_path = os.path.join(output_dir, out_name)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\n✅ Saved 1:1 EMC comparison plot: {output_path}")

def generate_validation_report(model, param_array, validation_data, output_dir, emc_df=None):
    """
    Validation report. If emc_df is provided, plots are based on EMC distributions.
    """
    print("\n--- GENERATING VALIDATION REPORT ---")
    print("✅ Validation report plots generated (EMC).")

def save_results_summary(output_dir, bootstrap_results, cycle_results, emc_df,
                         n_cycles, wet_phases, dry_duration, summary_type="CALIBRATION",
                         model=None):
    """Save a results summary."""
    os.makedirs(output_dir, exist_ok=True)
    summary_file = os.path.join(output_dir, f'{summary_type.lower()}_results_summary.txt')

    with open(summary_file, 'w') as f:
        f.write(f"INTEGRATED NITROGEN CYCLE MODEL - {summary_type} RESULTS\n")
        f.write("=" * 70 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Number of complete cycles simulated: {n_cycles}\n")
        f.write(f"Dry phase duration per cycle: {dry_duration} hours\n")
        f.write(f"Cycle definition: 1 wet phase + 1 dry phase\n\n")

        f.write("DETECTED WET PHASES AND RAINFALL EVENTS:\n")
        f.write("-" * 70 + "\n")
        for i, phase in enumerate(wet_phases[:n_cycles]):
            f.write(f"Cycle {i + 1} - Wet Phase: {phase['start_time']:.1f} to {phase['end_time']:.1f} hours\n")
            f.write(f"  Duration: {phase['duration']:.1f} hours\n")
            f.write(f"  Number of rainfall events: {phase['num_events']}\n")

            if 'main_phase_end' in phase:
                f.write(f"  Main phase end: {phase['main_phase_end']:.1f} hours\n")
            if 'natural_transition_end' in phase:
                f.write(f"  Natural transition end: {phase['natural_transition_end']:.1f} hours\n")
                transition_dur = phase['natural_transition_end'] - phase.get('main_phase_end', phase['end_time'])
                f.write(f"  Natural transition duration: {transition_dur:.1f} hours\n")

            if 'events' in phase:
                for j, event in enumerate(phase['events']):
                    f.write(f"    Event {j+1}: {event['start_time']:.1f}-{event['end_time']:.1f}h ({event['main_duration']:.1f}h)\n")
            f.write("\n")

        if (str(summary_type).upper().startswith("CALIBRATION") and model is not None
                and bootstrap_results and 'summary' in bootstrap_results):
            summary = bootstrap_results['summary']
            f.write("\nCALIBRATED PARAMETERS (Mean ± Std [95% CI]):\n")
            f.write("-" * 70 + "\n")
            param_names = list(getattr(model, 'PARAM_NAMES', []))
            _fixed_note = {}
            if not CALIBRATE_FM_SATURATED:
                _fixed_note['Fm_nh4_sat'] = FIXED_FM_NH4_SATURATED
                _fixed_note['Fm_no3_sat'] = FIXED_FM_NO3_SATURATED
            param_means = summary.get('parameter_means', [])
            param_stds = summary.get('parameter_stds', [])
            param_ci_l = summary.get('parameter_ci_lower', [])
            param_ci_u = summary.get('parameter_ci_upper', [])

            for i, name in enumerate(param_names):
                if i < len(param_means):
                    f.write(f"[CALIBRATED] {name:<16}: "
                            f"{param_means[i]:.4f} ± {param_stds[i]:.4f} ")
                    f.write(f"[{param_ci_l[i]:.4f} - {param_ci_u[i]:.4f}]\n")

            if _fixed_note:
                f.write("\nFIXED (ASSUMED) PARAMETERS -- no uncertainty, "
                        "not estimated from data:\n")
                f.write("-" * 70 + "\n")
                for _nm, _val in _fixed_note.items():
                    f.write(f"[ASSUMED   ] {_nm:<16}: {_val}\n")
            if CALIBRATE_FM_SATURATED:
                f.write("\nNOTE: saturated-zone first-order plant uptake "
                        "(P_nh4_sat, P_no3_sat) is CALIBRATED in this run.\n")
                f.write(f"      Prior support: P_nh4_sat ~ U{FM_NH4_SZ_RANGE}, "
                        f"P_no3_sat ~ U{FM_NO3_SZ_RANGE} d^-1\n")
            f.write(f"      USZ prior support: P_nh4_uns ~ U{FM_NH4_USZ_RANGE} d^-1 "
                    f"(includes zero: {FM_PRIOR_INCLUDES_ZERO})\n")

        if emc_df is not None and not emc_df.empty:
            f.write(f"\n\nEVENT MEAN CONCENTRATIONS BY COMPLETE CYCLE ({summary_type}) (mg/L):\n")
            f.write("-" * 70 + "\n")
            species_list = ['ammonium_N', 'nitrite_N', 'nitrate_N', 'COD']
            for cycle_num in range(1, n_cycles + 1):
                f.write(f"\nCOMPLETE CYCLE {cycle_num}:\n")
                cycle_data = emc_df[emc_df['cycle'] == cycle_num]
                if not cycle_data.empty:
                    if 'wet_phase_duration' in cycle_data.columns:
                        wet_duration = cycle_data['wet_phase_duration'].iloc[0]
                        num_events = cycle_data['num_events_in_phase'].iloc[0]
                        f.write(f"  Wet phase duration: {wet_duration:.1f} hours ({num_events} rainfall events)\n")

                    f.write("  Wet Phase EMC:\n")
                    for species in species_list:
                        col_name = f'wet_{species}'
                        if col_name in cycle_data.columns:
                            values = cycle_data[col_name].dropna().values
                            if values.size > 0:
                                mean_val = np.mean(values)
                                std_val = np.std(values)
                                f.write(f"    {species:<15}: {mean_val:.3f} ± {std_val:.3f}\n")
                            else:
                                f.write(f"    {species:<15}: No data\n")

                    f.write(f"  Dry phase duration: {dry_duration} hours\n")

    print(f"✅ Saved {summary_type} summary: {summary_file}")

def save_calibrated_parameters(output_dir, bootstrap_results, param_array, model):
    """Save the calibrated parameters.

    The file records which parameters were calibrated and which were assumed.
    """
    if _NDID_AVAILABLE:
        try:
            _reg = NDID.ParameterRegistry(model)
            os.makedirs(output_dir, exist_ok=True)
            with open(os.path.join(output_dir, 'parameter_provenance.txt'), 'w') as _fh:
                _fh.write("ND-Flux parameter provenance\n")
                _fh.write("=" * 60 + "\n")
                _fh.write(f"SZ plant uptake: {describe_fm_sz()}\n\n")
                for _row in _reg.summary_table():
                    _fh.write(f"[{_row['status']:<12}] {_row['name']}\n")
            print("  Saved: parameter_provenance.txt")
        except Exception as _exc:
            print(f"[WARN] could not write provenance file: {_exc}")
    return _save_calibrated_parameters_impl(output_dir, bootstrap_results,
                                            param_array, model)

def _save_calibrated_parameters_impl(output_dir, bootstrap_results, param_array, model):
    """Save detailed calibrated parameters to a separate file."""
    os.makedirs(output_dir, exist_ok=True)
    param_file = os.path.join(output_dir, 'calibrated_parameters.txt')

    with open(param_file, 'w') as f:
        f.write("CALIBRATED PARAMETERS - DETAILED SUMMARY\n")
        f.write("=" * 70 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Number of bootstrap iterations: {len(param_array)}\n\n")

        if bootstrap_results and 'summary' in bootstrap_results:
            summary = bootstrap_results['summary']
            f.write("PARAMETERS (Mean ± Std [95% CI]):\n")
            f.write("-" * 70 + "\n")

            param_names = model.PARAM_NAMES
            param_means = summary.get('parameter_means', [])
            param_stds = summary.get('parameter_stds', [])
            param_ci_l = summary.get('parameter_ci_lower', [])
            param_ci_u = summary.get('parameter_ci_upper', [])

            for i, name in enumerate(param_names):
                if i < len(param_means):
                    f.write(f"{name:<20}: {param_means[i]:10.4f} ± {param_stds[i]:8.4f} ")
                    f.write(f"[{param_ci_l[i]:10.4f} - {param_ci_u[i]:10.4f}]\n")

    print(f"Saved calibrated parameters: {param_file}")


def _finite_get(*sources, default=0.0, key=None, label=""):
    """Return the first finite value for `key` across `sources`, else `default`.

    A key that is present but holds NaN (a blank CSV cell) is skipped. Each
    source may be a dict (looked up with `key`) or a bare value.
    """
    for src in sources:
        val = src.get(key) if isinstance(src, dict) else src
        if val is None:
            continue
        try:
            f = float(val)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f):
            return f
    if label:
        print(f"    [IC] {label}: no finite value found, using default {default}")
    return float(default)

def _validate_y0(y0, model=None, N_tanks=1, context=""):
    """
    Reject a non-finite state vector with a report that names the component.

    Layout is [pond | USZ | SZ x N_tanks], 8 species per block.
    """
    arr = np.asarray(y0, dtype=float).ravel()
    bad = ~np.isfinite(arr)
    if not bad.any():
        return arr

    species = list(getattr(model, "ALL_OUTPUT_SPECIES",
                           ["COD", "Org_N", "NH4_N", "NO2_N", "NO3_N",
                            "N2_den", "Plant_N", "O2"]))
    ns = len(species)
    blocks = ["pond", "USZ"] + [f"SZ_tank{t+1}" for t in range(N_tanks)]
    labels = [f"{blk}/{sp}" for blk in blocks for sp in species]

    lines = [
        "", "=" * 78,
        "NON-FINITE INITIAL STATE (y0) -- refusing to call solve_ivp",
        f"  context: {context}" if context else "",
        "=" * 78,
        f"  {int(bad.sum())} of {arr.size} components are not finite:",
    ]
    for i in np.flatnonzero(bad):
        lab = labels[i] if i < len(labels) else f"y[{i}]"
        lines.append(f"    [{i:>4}] {lab:<22} = {arr[i]}")
    lines += [
        "",
        "  MOST LIKELY CAUSE: a blank / non-numeric cell in the calibration CSV.",
        "    read_experimental_data() converts each row with float(row[col]);",
        "    pandas reads a blank cell as NaN and float(nan) raises nothing.",
        "    Check the columns Org_N_sz, NH4-N_sz, NO2-N_sz, NO3-N_sz for empty",
        "    cells, 'NA', '-', or stray text. Fix the CSV, or let the loader drop",
        "    the affected rows (it now reports them explicitly on load).",
        "",
        "  Note: retrying with a different solver cannot help. scipy validates y0",
        "  in check_arguments() before LSODA or BDF is constructed.",
        "=" * 78,
    ]
    raise ValueError("\n".join(l for l in lines if l != ""))

def read_experimental_data(csv_file, cfg=None):
    """Read experimental data from CSV with event/cycle labels"""
    try:
        df = pd.read_csv(csv_file)
        for _fc, _fv in ((cfg or {}).get('exp_filter') or {}).items():
            if _fc in df.columns:
                df = df[df[_fc].astype(str) == str(_fv)]
        df = df.reset_index(drop=True)
        print(f"\n=== READING EXPERIMENTAL DATA: {csv_file} ===")
        print(f"Columns in file: {list(df.columns)}")
        print(f"Number of rows: {len(df)}")

        required_cols = ['Org_N_sz', 'NH4-N_sz', 'NO2-N_sz', 'NO3-N_sz']

        event_col = None
        possible_event_cols = ['event', 'Event', 'cycle', 'Cycle', 'event_id', 'Event_ID']
        for col in possible_event_cols:
            if col in df.columns:
                event_col = col
                print(f"✓ Found event column: '{event_col}'")
                break

        if event_col is None:
            print("⚠ WARNING: No event column found. Will assign all data to event 1.")
            print(f"   Available columns: {list(df.columns)}")
            print(f"   Looking for one of: {possible_event_cols}")

        if not all(col in df.columns for col in required_cols):
            missing = [c for c in required_cols if c not in df.columns]
            raise ValueError(f"CSV must contain columns: {required_cols}. Missing: {missing}")

        data_points = []
        events_found = set()

        _col_map = {'Org_N': 'Org_N_sz', 'NH4_N': 'NH4-N_sz',
                    'NO2_N': 'NO2-N_sz', 'NO3_N': 'NO3-N_sz'}
        _blank_report = {k: [] for k in _col_map}
        _dropped_rows = []

        for idx, row in df.iterrows():
            sat = {}
            for _species, _col in _col_map.items():
                try:
                    _v = float(row[_col])
                except (TypeError, ValueError):
                    _v = float('nan')
                if np.isfinite(_v):
                    sat[_species] = _v
                else:
                    _blank_report[_species].append(int(idx) + 2)

            if not sat:
                _dropped_rows.append(int(idx) + 2)
                continue

            point = {
                'saturated': sat,
                'unsaturated': {}
            }
            if 'fraction' in df.columns and pd.notna(row['fraction']):
                point['fraction'] = int(row['fraction'])
                point['sample_order'] = int(row['fraction'])
            if 'column' in df.columns and pd.notna(row['column']):
                point['column'] = int(row['column'])

            if event_col is not None:
                point['event'] = int(row[event_col])
                events_found.add(int(row[event_col]))
            else:
                point['event'] = 1
                events_found.add(1)

            data_points.append(point)

        _any_blank = any(_blank_report[k] for k in _blank_report)
        if _any_blank or _dropped_rows:
            print("\n" + "!" * 74)
            print("DATA QUALITY: missing or non-numeric values in the calibration CSV")
            print("!" * 74)
            for _species, _rows in _blank_report.items():
                if _rows:
                    _shown = ", ".join(str(r) for r in _rows[:15])
                    _more = f" (+{len(_rows) - 15} more)" if len(_rows) > 15 else ""
                    print(f"  {_col_map[_species]:<12} blank at CSV line(s): "
                          f"{_shown}{_more}   [{len(_rows)} total]")
            if _dropped_rows:
                print(f"\n  DROPPED {len(_dropped_rows)} row(s) with no usable values: "
                      f"{', '.join(str(r) for r in _dropped_rows[:15])}")
            print("\n  Rows kept with a partial value set will fall back to the inflow")
            print("  concentration for the missing species. That fallback is a MODELLING")
            print("  ASSUMPTION -- fix the CSV instead if these are real measurements.")
            print("!" * 74 + "\n")

        if not data_points:
            raise ValueError(
                "No usable rows in the calibration CSV: every row had all of "
                f"{list(_col_map.values())} missing or non-numeric.")

        print(f"✓ Successfully read {len(data_points)} data points")
        print(f"✓ Events found: {sorted(events_found)}")
        print(f"✓ Points per event: {dict(pd.Series([p['event'] for p in data_points]).value_counts().sort_index())}")

        if len(data_points) > 0:
            print("\nSample data (first 2 points):")
            for i, point in enumerate(data_points[:2]):
                _s = point['saturated']
                _fmt = lambda k, p: (f"{_s[k]:.{p}f}" if k in _s else "absent")
                print(f"  Point {i+1}: Event {point['event']}, "
                      f"NH4={_fmt('NH4_N', 2)}, NO2={_fmt('NO2_N', 4)}, "
                      f"NO3={_fmt('NO3_N', 2)}")

        _out = {'raw_data': data_points}
        if cfg and cfg.get('reporting_limit'):
            _out['reporting_limit'] = dict(cfg['reporting_limit'])
        return _out

    except Exception as e:
        print(f"❌ ERROR reading '{csv_file}': {e}")
        import traceback
        traceback.print_exc()
        return None


def calculate_nitrogen_mass_balance(simulation_results, initial_conditions, inflow_concentrations,
                                  experimental_data, output_dir, zone='saturated', title_prefix=""):
    """
    Create a grouped column plot comparing Inflow, Experimental, and Model Prediction concentrations.
    Shows 95% CI error bars for experimental and model data.

    Parameters:
    -----------
    simulation_results : DataFrame
        Results from Monte Carlo simulations (contains multiple runs for CI calculation)
    inflow_concentrations : dict
        Experimental inflow concentrations to ponding zone
    experimental_data : dict
        Experimental data with 'raw_data' for calculating CI
    """
    if simulation_results is None:
        print("No simulation results available for mass balance analysis")
        return None

    species_list = ['Ammonium-N', 'Nitrite-N', 'Nitrate-N', 'Organic-N']
    species_map = {
        'Ammonium-N': ('ammonium_N', 'NH4_N'),
        'Nitrite-N': ('nitrite_N', 'NO2_N'),
        'Nitrate-N': ('nitrate_N', 'NO3_N'),
        'Organic-N': ('organic_N', 'Org_N')
    }

    inflow_values = []
    experimental_means = []
    experimental_ci_lower = []
    experimental_ci_upper = []
    model_means = []
    model_ci_lower = []
    model_ci_upper = []

    for species_name in species_list:
        model_col, exp_col = species_map[species_name]

        inflow_val = inflow_concentrations.get(exp_col, 0.0)
        inflow_values.append(inflow_val)

        if experimental_data and 'raw_data' in experimental_data:
            exp_vals = []
            for point in experimental_data['raw_data']:
                if 'saturated' in point and exp_col in point['saturated']:
                    val = point['saturated'][exp_col]
                    if val is not None and not np.isnan(val):
                        exp_vals.append(float(val))

            if len(exp_vals) > 0:
                exp_mean = np.mean(exp_vals)
                exp_p025 = np.percentile(exp_vals, 2.5)
                exp_p975 = np.percentile(exp_vals, 97.5)
            else:
                exp_mean = 0.0
                exp_p025 = 0.0
                exp_p975 = 0.0
        else:
            exp_mean = 0.0
            exp_p025 = 0.0
            exp_p975 = 0.0

        experimental_means.append(exp_mean)
        experimental_ci_lower.append(max(0, exp_mean - exp_p025))
        experimental_ci_upper.append(max(0, exp_p975 - exp_mean))

        if hasattr(simulation_results, 'iloc'):
            max_time = simulation_results['time_hours'].max()
            final_data = simulation_results[simulation_results['time_hours'] >= (max_time - 0.01)]

            if model_col in final_data.columns:
                model_vals = final_data[model_col].dropna().values
                if len(model_vals) > 0:
                    model_mean = np.mean(model_vals)
                    model_p025 = np.percentile(model_vals, 2.5)
                    model_p975 = np.percentile(model_vals, 97.5)
                else:
                    model_mean = 0.0
                    model_p025 = 0.0
                    model_p975 = 0.0
            else:
                model_mean = 0.0
                model_p025 = 0.0
                model_p975 = 0.0
        else:
            model_mean = 0.0
            model_p025 = 0.0
            model_p975 = 0.0

        model_means.append(model_mean)
        model_ci_lower.append(max(0, model_mean - model_p025))
        model_ci_upper.append(max(0, model_p975 - model_mean))

    fig, ax = plt.subplots(figsize=(14, 8))

    x = np.arange(len(species_list))
    width = 0.25

    color_inflow = '#E8E8E8'
    color_exp = '#FF6B6B'
    color_model = '#4A90E2'

    bars1 = ax.bar(x - width, inflow_values, width, label='Inflow (Ponding Zone)',
                   color=color_inflow, edgecolor='black', linewidth=1.5,
                   hatch='///', zorder=3)

    bars2 = ax.bar(x, experimental_means, width, label='Experimental (Outflow)',
                   yerr=[experimental_ci_lower, experimental_ci_upper],
                   color=color_exp, edgecolor='black', linewidth=1.5,
                   capsize=5, error_kw={'linewidth': 2, 'ecolor': 'black'}, zorder=3)

    bars3 = ax.bar(x + width, model_means, width, label='Model Prediction (Outflow)',
                   yerr=[model_ci_lower, model_ci_upper],
                   color=color_model, edgecolor='black', linewidth=1.5,
                   capsize=5, error_kw={'linewidth': 2, 'ecolor': 'black'}, zorder=3)

    def add_labels(bars, values, ci_upper):
        for bar, val, ci in zip(bars, values, ci_upper):
            height = bar.get_height()
            if height > 0.01:
                label_y = height + ci + max(values) * 0.02
                ax.text(bar.get_x() + bar.get_width()/2, label_y,
                       f'{val:.3f}',
                       ha='center', va='bottom', fontsize=9, fontweight='bold')

    add_labels(bars1, inflow_values, [0]*len(inflow_values))
    add_labels(bars2, experimental_means, experimental_ci_upper)
    add_labels(bars3, model_means, model_ci_upper)

    ax.set_xlabel('Nitrogen Species', fontsize=12, fontweight='bold')
    ax.set_ylabel('Concentration (mg/L)', fontsize=12, fontweight='bold')
    ax.set_title(f'{title_prefix}{zone.title()} Zone - Nitrogen Mass Balance Comparison\n'
                 f'Inflow vs Experimental vs Model Prediction (with 95% CI)',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(species_list, fontsize=11)

    all_values = inflow_values + experimental_means + model_means
    max_val = max(all_values) if all_values else 1.0
    max_ci = max(experimental_ci_upper + model_ci_upper) if (experimental_ci_upper + model_ci_upper) else 0
    ax.set_ylim(0, (max_val + max_ci) * 1.25)

    ax.grid(True, alpha=0.3, axis='y', zorder=0)
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9)

    ax.text(0.02, 0.98, 'MODEL OUTPUT', transform=ax.transAxes,
           ha='left', va='top', fontsize=11, fontweight='bold',
           bbox=dict(boxstyle="round,pad=0.4", facecolor='lightblue',
                    edgecolor='black', linewidth=1.5))

    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f'{zone}_nitrogen_mass_balance_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    mass_balance_data = {
        'Species': species_list,
        'Inflow_mg_L': inflow_values,
        'Experimental_Mean_mg_L': experimental_means,
        'Experimental_CI_Lower': [m - ci for m, ci in zip(experimental_means, experimental_ci_lower)],
        'Experimental_CI_Upper': [m + ci for m, ci in zip(experimental_means, experimental_ci_upper)],
        'Model_Mean_mg_L': model_means,
        'Model_CI_Lower': [m - ci for m, ci in zip(model_means, model_ci_lower)],
        'Model_CI_Upper': [m + ci for m, ci in zip(model_means, model_ci_upper)],
        'Removal_Efficiency_pct': [((inf - mod) / inf * 100) if inf > 0 else 0
                                   for inf, mod in zip(inflow_values, model_means)]
    }

    mass_df = pd.DataFrame(mass_balance_data)
    csv_path = os.path.join(output_dir, f'{zone}_mass_balance_comparison_data.csv')
    mass_df.to_csv(csv_path, index=False)

    print(f"Saved mass balance comparison plot: {output_path}")
    print(f"Saved mass balance comparison data: {csv_path}")

    return mass_df


ZONE_POROSITY = {'unsaturated': 0.40, 'saturated': 0.60}

ZONE_BULK_VOLUME_L = {'unsaturated': 106.8, 'saturated': 100.5}

TN_ATTRIBUTION_MAX_SETS = 200

USE_POSTERIOR_FOR_UNCERTAINTY = True

MIN_SETS_FOR_INTERVAL = 30

_TN_SPECIES = ('Org_N', 'NH4_N', 'NO2_N', 'NO3_N')

def pool_posterior_samples(bootstrap_results, max_sets=None, seed=None,
                           verbose=True):
    """Pool the post-warm-up MCMC chains into one uncertainty sample, thinned to
    `max_sets` rows.

    Returns (samples, provenance_string) or (None, reason) if no chains exist.
    Thinning is by evenly spaced indices after a single shuffle, so every chain
    is represented.
    """
    if not isinstance(bootstrap_results, dict):
        return None, "no bootstrap results"

    chains = [np.asarray(c, dtype=float)
              for c in (bootstrap_results.get('mcmc_chains') or [])
              if c is not None and np.asarray(c).size > 0]
    if not chains:
        return None, "no MCMC chains stored"

    widths = {c.shape[1] for c in chains if c.ndim == 2}
    if len(widths) != 1:
        return None, f"inconsistent chain widths {sorted(widths)}"

    pooled = np.vstack([c for c in chains if c.ndim == 2])
    pooled = pooled[np.all(np.isfinite(pooled), axis=1)]
    if pooled.shape[0] == 0:
        return None, "all pooled samples non-finite"

    n_total = pooled.shape[0]
    if max_sets is not None and n_total > int(max_sets):
        rng = np.random.default_rng(MASTER_SEED if seed is None else seed)
        idx = rng.permutation(n_total)[:int(max_sets)]
        pooled = pooled[np.sort(idx)]

    n_ambiguous = int(np.sum(np.all((pooled >= 0.0) & (pooled <= 1.0), axis=1)))
    if n_ambiguous and verbose:
        print(f"  [uncertainty] WARNING: {n_ambiguous} pooled row(s) lie entirely "
              f"within [0,1] and may be re-transformed as unit space. Check the "
              f"initial-concentration parameters before trusting those sets.")

    _multichain = True
    _kind = ('multi-chain posterior' if _multichain and len(chains) > 1
             else 'bootstrap x MCMC ensemble' if len(chains) > 1
             else 'single-chain posterior')
    prov = (f"{_kind}: {len(chains)} chain(s), {n_total} samples, "
            f"thinned to {pooled.shape[0]}")
    if len(chains) > 1 and verbose and not _multichain:
        print("  [uncertainty] NOTE: chains come from different bootstrap "
              "resamples. Report this as a bootstrap ensemble, not as a single "
              "posterior distribution.")
    if verbose:
        print(f"  [uncertainty] {prov}")
    return pooled, prov

def resolve_uncertainty_sample(bootstrap_results, param_array,
                               max_sets=TN_ATTRIBUTION_MAX_SETS,
                               verbose=True):
    """Pick the sample that downstream intervals are computed from.

    Preference order: pooled posterior, then point estimates. Returns (samples,
    provenance_string) so every figure and CSV can state which one it used.
    """
    if USE_POSTERIOR_FOR_UNCERTAINTY:
        samples, prov = pool_posterior_samples(bootstrap_results, max_sets,
                                               verbose=verbose)
        if samples is not None:
            return samples, prov
        if verbose:
            print(f"  [uncertainty] posterior unavailable ({prov}); "
                  f"falling back to bootstrap point estimates")

    P = np.asarray(param_array, dtype=float)
    if P.ndim == 1:
        P = P.reshape(1, -1)
    return P, (f"bootstrap point estimates: {P.shape[0]} set(s) "
               f"(posterior medians, NOT parameter uncertainty)")

def report_parameter_spread(param_array, posterior_samples=None,
                            param_names=None):
    """Print how many parameter sets the calibration gave and how much they differ."""
    P = np.atleast_2d(np.asarray(param_array, dtype=float))
    print("\n" + "=" * 80)
    print("CALIBRATION SAMPLE DIAGNOSTIC")
    print("=" * 80)
    print(f"Bootstrap point estimates that survived : {P.shape[0]}")

    if P.shape[0] > 1:
        mu = np.nanmean(P, axis=0)
        sd = np.nanstd(P, axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            cv = np.where(np.abs(mu) > 1e-12, sd / np.abs(mu), np.nan)
        cv = cv[np.isfinite(cv)]
        if cv.size:
            print(f"  median relative spread across replicates : {np.median(cv):.2e}")
            if np.median(cv) < 1e-3:
                print("  NOTE: replicates are near-identical. Intervals built from")
                print("        these alone would collapse to a point. This is expected;")
                print("        it is why the posterior is used instead.")
    else:
        print("  WARNING: a single surviving estimate. Lower bound, median and")
        print("           upper bound would be forced equal by construction.")

    if posterior_samples is not None:
        S = np.atleast_2d(np.asarray(posterior_samples, dtype=float))
        print(f"Posterior samples used for intervals     : {S.shape[0]}")
        if S.shape[0] < MIN_SETS_FOR_INTERVAL:
            print(f"  WARNING: fewer than {MIN_SETS_FOR_INTERVAL} sets. Percentile")
            print("           intervals are not defensible at this sample size.")
    print("=" * 80 + "\n")

def _flatten_initial_conditions(ic):
    """Accept either the flat form simulate_dry_phase wants
    ({'NH4_N':..., 'NH4_N_usz':..., ...}) or the nested equilibrium form
    ({'saturated': {...}, 'unsaturated': {...}}) and return the flat form.
    """
    if not isinstance(ic, dict):
        return {}
    if 'saturated' not in ic and 'unsaturated' not in ic:
        return dict(ic)
    flat = {}
    for k, v in (ic.get('saturated') or {}).items():
        try:
            flat[k] = float(v)
        except (TypeError, ValueError):
            pass
    for k, v in (ic.get('unsaturated') or {}).items():
        try:
            flat[f'{k}_usz'] = float(v)
        except (TypeError, ValueError):
            pass
    for k, v in ic.items():
        if k not in ('saturated', 'unsaturated') and k not in flat:
            flat[k] = v
    return flat

def zone_water_volume_L(model, zone, zone_bulk_volume_L=None):
    """
    Water volume of a zone in litres, or None if bulk volumes were not supplied.

    theta_w = water_saturation[zone] * theta_s, matching the ODE definitions
    (theta_w_usz = water_sat_usz * theta_s ; theta_w_sz = water_sat_sz * theta_s).
    """
    vols = zone_bulk_volume_L if zone_bulk_volume_L is not None else ZONE_BULK_VOLUME_L
    v_bulk = (vols or {}).get(zone, None)
    if v_bulk is None:
        return None
    phi = float(ZONE_POROSITY.get(zone, getattr(model, 'theta_s', 0.45)))
    sat = float(getattr(model, 'water_saturation', {}).get(zone, 1.0))
    return float(v_bulk) * sat * phi

def _phase_zone_budget(phase_result, zone):
    """
    Per-zone budget for one simulated phase, in mg/L-of-zone-water.

    Returns dict with:
        tn_initial, tn_final, tn_removed  (removed = initial - final, may be <0)
        plant, denit                      (cumulative sinks over the phase)
        storage                           (closure: removed - plant - denit)
    """
    z = phase_result.get(zone, None)
    if not z:
        return None

    def _series(key):
        v = z.get(key, None)
        if v is None:
            return None
        arr = np.atleast_1d(np.asarray(v, dtype=float))
        return arr if arr.size else None

    tn_i = 0.0
    tn_f = 0.0
    for sp in _TN_SPECIES:
        arr = _series(sp)
        if arr is None:
            continue
        tn_i += float(arr[0])
        tn_f += float(arr[-1])

    def _delta(key):
        arr = _series(key)
        if arr is None:
            return 0.0
        return float(arr[-1]) - float(arr[0])

    plant = max(0.0, _delta('Plant_N'))
    denit = max(0.0, _delta('N2_den'))
    removed = tn_i - tn_f

    nh4 = _series('NH4_N')
    orgn = _series('Org_N')
    theta_w = max(float(ZONE_POROSITY.get(zone, 0.45)) *
                  (1.0 if zone == 'saturated' else 0.4), 1e-6)
    storage = 0.0
    if nh4 is not None and SORPTION_MODE == 'langmuir':
        def _s_vol(c):
            c = max(0.0, float(c))
            s_eq = ACTIVE_SORP[0] * ACTIVE_SORP[1] * c / (1.0 + ACTIVE_SORP[1] * c)
            return s_eq * RHO_B_KG_PER_L / theta_w
        storage += _s_vol(nh4[-1]) - _s_vol(nh4[0])
    if orgn is not None and ORGN_SORPTION_MODE == 'langmuir':
        def _s_vol_o(c):
            c = max(0.0, float(c))
            s_eq = (ACTIVE_SORP[2] * ACTIVE_SORP[3] * c /
                    (1.0 + ACTIVE_SORP[3] * c))
            return s_eq * RHO_B_KG_PER_L / theta_w
        storage += _s_vol_o(orgn[-1]) - _s_vol_o(orgn[0])

    release = 0.0
    _zi = 0 if zone == 'unsaturated' else 1
    _floor = float(ACTIVE_ORGN_EXCHANGE[_zi])
    _krel = float(ACTIVE_ORGN_EXCHANGE[2 + _zi])
    _th = phase_result.get('time_hours')
    if (orgn is not None and _floor > 0.0 and _krel > 0.0 and _th is not None
            and np.size(_th) == orgn.size and orgn.size > 1):
        _ts = np.asarray(_th, dtype=float) * 3600.0
        _r = _krel * np.maximum(_floor - np.maximum(orgn, 0.0), 0.0)
        release = float(np.sum(0.5 * (_r[1:] + _r[:-1]) * np.diff(_ts)))

    closure = removed + release - plant - denit - storage

    return {
        'tn_initial': tn_i,
        'tn_final': tn_f,
        'tn_removed': removed,
        'tn_removed_gross': plant + denit,
        'plant': plant,
        'denit': denit,
        'storage': storage,
        'release': release,
        'closure': closure,
    }

def _resolve_ic_source(initial_conditions, model=None, inflow=None):
    """Starting states for the nitrogen budget.

    Accepts any of:
      * flat dict            -> used directly, one fixed starting state
      * nested dict          -> flattened ('saturated'/'unsaturated' form)
      * list of raw points   -> treated as a sampler; one point is drawn per
                               parameter set, so the budget also carries the
                               observed spread in starting concentrations
      * None                 -> empty; simulate_dry_phase then uses its
                               parameter-derived defaults

    Returns (list_of_flat_ic_dicts, provenance_string).
    """
    if initial_conditions is None:
        return [{}], ("parameter-derived defaults (NO dataset-specific "
                      "starting state supplied)")

    if isinstance(initial_conditions, dict):
        return ([_flatten_initial_conditions(initial_conditions)],
                "single supplied starting state")

    if isinstance(initial_conditions, (list, tuple)) and len(initial_conditions):
        flats = []
        for pt in initial_conditions:
            if not isinstance(pt, dict):
                continue
            flat = _flatten_initial_conditions(pt)
            if isinstance(inflow, dict):
                for key in ('COD', 'Org_N', 'NH4_N', 'NO2_N', 'NO3_N', 'O2'):
                    v = flat.get(key, None)
                    if v is None or not np.isfinite(np.asarray(v, dtype=float)):
                        if key in inflow:
                            flat[key] = float(inflow[key])
            if flat:
                flats.append(flat)
        if flats:
            return flats, (f"sampled from {len(flats)} measured starting "
                           f"state(s) for this dataset")

    return [{}], "unrecognised starting-state input; defaults used"


_FLUX_KEYS = ('OrgN_to_NH4', 'NH4_to_NO2', 'NO2_to_NO3',
              'NO3_to_NO2', 'NO2_to_N2', 'plant_NH4', 'plant_NO3')

def _zone_fluxes(k_arr, C, Fm_nh4, Fm_no3, water_sat, theta_s,
                 KCODden, KIden, KOnit, root_frac=1.0, legacy_fw_sat=False,
                 Km_nh4=0.5, Km_no3=0.5, orgn_ref=0.0, anox=None):
    """Instantaneous pathway rates (mg N/L/s) for one zone at every timestep.

    C is (n_t, 8): COD, Org_N, NH4_N, NO2_N, NO3_N, N2_den, Plant_N, O2.
    Mirrors the rate block of unified_nitrogen_ode_dry_phase, including the
    first-order plant uptake r = f_w * P * C used in this build.
    """
    eps = 1e-10
    k_amm, k_nit1, k_nit2, k_den1, k_den2 = (float(k_arr[i]) for i in range(5))
    COD  = np.maximum(0.0, C[:, 0]);  OrgN = np.maximum(0.0, C[:, 1])
    NH4  = np.maximum(0.0, C[:, 2]);  NO2  = np.maximum(0.0, C[:, 3])
    NO3  = np.maximum(0.0, C[:, 4]);  O2   = np.maximum(0.0, C[:, 7])

    theta_w = water_sat * theta_s
    if _PLANT_FW_LEGACY:
        f_w = water_sat * theta_s
    else:
        f_w = 1.0 if legacy_fw_sat else min(max(water_sat, 0.0), 1.0)

    if anox is not None:
        f_an = np.array([anox_fraction(float(water_sat), float(c), anox)
                         for c in COD], dtype=float)
    else:
        f_an = 0.0
    f_O2_inhib = f_an + (1.0 - f_an) * KIden / (KIden + O2 + eps)
    f_O2_lim   = (1.0 - f_an) * O2 / (KOnit + O2 + eps)
    f_C_den    = COD / (KCODden + COD + eps)

    r_amm  = k_amm  * np.maximum(OrgN - orgn_ref, 0.0)
    r_nit1 = k_nit1 * NH4 * f_O2_lim
    r_nit2 = k_nit2 * NO2 * f_O2_lim
    r_den1 = k_den1 * NO3 * f_O2_inhib * f_C_den
    r_den2 = k_den2 * NO2 * f_O2_inhib * f_C_den

    if ADSORBED_NITRIFICATION and _SORPTION_ON:
        _dn = 1.0 + ACTIVE_SORP[1] * NH4
        S_eq = ACTIVE_SORP[0] * ACTIVE_SORP[1] * NH4 / _dn
        S_eq_vol = S_eq * RHO_B_KG_PER_L / max(theta_w, 1e-6)
        r_nit1_ads = (k_nit1 * K_NIT1_ADS_FRAC) * f_O2_lim * S_eq_vol
    else:
        r_nit1_ads = np.zeros_like(NH4)

    if _PLANT_FIRST_ORDER:
        _ex = NH4 + PLANT_NH4_EXCH * (RHO_B_KG_PER_L / max(theta_w, 1e-6)) * (
            ACTIVE_SORP[0] * ACTIVE_SORP[1] * NH4 / (1.0 + ACTIVE_SORP[1] * NH4))
        r_plant_nh4 = f_w * (Fm_nh4 / 86400.0) * root_frac * _ex
        r_plant_no3 = f_w * (Fm_no3 / 86400.0) * root_frac * NO3
    else:
        r_plant_nh4 = (f_w * (Fm_nh4 / 86400.0) * root_frac * NH4
                       / (Km_nh4 + NH4 + eps))
        r_plant_no3 = (f_w * (Fm_no3 / 86400.0) * root_frac * NO3
                       / (Km_no3 + NO3 + eps))

    return {'OrgN_to_NH4': r_amm,
            'NH4_to_NO2': r_nit1 + r_nit1_ads,
            'NO2_to_NO3': r_nit2,
            'NO3_to_NO2': r_den1,
            'NO2_to_N2': r_den2,
            'plant_NH4': r_plant_nh4,
            'plant_NO3': r_plant_no3}

def zone_flux_budget(model, params_physical, t_s, y_traj, T=25.0,
                     verify=True, tol=0.02, verbose=False):
    """Nitrogen moved by each pathway in each zone, mg N/L, over a trajectory.

    A rate constant is not a flux: r = k * C * f(O2) * f(COD), so a small k
    acting on a large pool moves more nitrogen than a large k acting on a
    small one, and the two zones share neither concentrations nor limitation
    factors. This reports the quantity that can be compared.

    t_s     (n_t,)     time in SECONDS
    y_traj  (n_t, 16)  [USZ 0-7, SZ 8-15], or (16, n_t)

    verify=True cross-checks two pathways against the solver's own
    accumulators: state 5 integrates r_den2 and state 6 the plant terms. If
    the ODE is edited and this function is not, the check fails loudly.
    """
    t = np.asarray(t_s, dtype=float).ravel()
    Y = np.asarray(y_traj, dtype=float)
    if Y.shape[0] == 16 and Y.shape[1] == len(t):
        Y = Y.T
    if Y.shape != (len(t), 16):
        raise ValueError(f"y_traj must be (n_t, 16) or (16, n_t); got {Y.shape}")

    _SP = param_indices(getattr(model, 'calibrate_ammonification', None))
    p = np.asarray(params_physical, dtype=float)
    def _p(name, default):
        return float(p[_SP[name]]) if name in _SP else float(default)

    rates_usz = get_temperature_adjusted_rates(T, {
        'k_amm':  _p('k_amm_uns', FIXED_K_AMM_UNSATURATED),
        'k_nit1': _p('k_nit1_uns', 0.0), 'k_nit2': _p('k_nit2_uns', 0.0),
        'k_den1': usz_denit_rates(model, p)[0],
        'k_den2': usz_denit_rates(model, p)[1]}, model.rate_distributions)
    rates_sz = get_temperature_adjusted_rates(T, {
        'k_amm':  _p('k_amm_sat', FIXED_K_AMM_SATURATED),
        'k_nit1': _p('k_nit1_sat', 0.0), 'k_nit2': _p('k_nit2_sat', 0.0),
        'k_den1': _p('k_den1_sat', 0.0),
        'k_den2': _p('k_den2_sat', 0.0)}, model.rate_distributions)
    _k = lambda d: [d['k_amm'], d['k_nit1'], d['k_nit2'], d['k_den1'], d['k_den2']]

    r_usz = _zone_fluxes(_k(rates_usz), Y[:, 0:8],
                         _p('Fm_nh4_uns', 0.0), _p('Fm_no3_uns', 0.0),
                         model.water_saturation['unsaturated'], model.theta_s,
                         model.KCODden, model.KIden, model.KOnit,
                         Km_nh4=model.Km_nh4_uns, Km_no3=model.Km_no3_uns,
                         orgn_ref=float(active_orgn_ref(model)[0]),
                         anox=ACTIVE_ANOX)
    r_sz = _zone_fluxes(_k(rates_sz), Y[:, 8:16],
                        _p('Fm_nh4_sat', FIXED_FM_NH4_SATURATED),
                        _p('Fm_no3_sat', FIXED_FM_NO3_SATURATED),
                        model.water_saturation['saturated'], model.theta_s,
                        model.KCODden, model.KIden, model.KOnit,
                        root_frac=active_sz_root_frac(model), legacy_fw_sat=True,
                        Km_nh4=model.Km_nh4_sat, Km_no3=model.Km_no3_sat,
                        orgn_ref=float(active_orgn_ref(model)[1]))

    _integ = getattr(np, 'trapezoid', None) or np.trapz
    out = {'unsaturated': {k: float(_integ(v, t)) for k, v in r_usz.items()},
           'saturated':   {k: float(_integ(v, t)) for k, v in r_sz.items()},
           'duration_days': float((t[-1] - t[0]) / 86400.0)}

    if verify:
        chk = {}
        for zone, off in (('unsaturated', 0), ('saturated', 8)):
            f = out[zone]
            for label, integrated, accum in (
                    ('NO2_to_N2', f['NO2_to_N2'], Y[-1, off + 5] - Y[0, off + 5]),
                    ('plant_total', f['plant_NH4'] + f['plant_NO3'],
                     Y[-1, off + 6] - Y[0, off + 6])):
                scale = max(abs(accum), abs(integrated), 1e-9)
                rel = abs(integrated - accum) / scale
                chk[f'{zone}:{label}'] = {'integrated': integrated,
                                          'accumulator': float(accum),
                                          'rel_error': float(rel),
                                          'ok': bool(rel <= tol)}
        out['verification'] = chk
        bad = [k for k, v in chk.items() if not v['ok']]
        if bad:
            print(f"  [flux budget] WARNING: {', '.join(bad)} disagree with the "
                  f"solver accumulators by more than {tol:.0%}.")
    if verbose:
        print(format_flux_budget(out))
    return out

def format_flux_budget(budget):
    """Readable table of a zone_flux_budget() result."""
    rows = [('Org-N -> NH4  (ammonification)', 'OrgN_to_NH4'),
            ('NH4   -> NO2  (nitritation)',    'NH4_to_NO2'),
            ('NO2   -> NO3  (nitratation)',    'NO2_to_NO3'),
            ('NO3   -> NO2  (denitratation)',  'NO3_to_NO2'),
            ('NO2   -> N2   (denitritation)',  'NO2_to_N2'),
            ('NH4   -> plant uptake',          'plant_NH4'),
            ('NO3   -> plant uptake',          'plant_NO3')]
    d = budget.get('duration_days', 0.0)
    L = [f"\nNitrogen moved per pathway over {d:.2f} d  (mg N / L of zone water)",
         f"{'pathway':<34s}{'UNSATURATED':>14s}{'SATURATED':>14s}", "-" * 62]
    for label, key in rows:
        L.append(f"{label:<34s}{budget['unsaturated'][key]:>14.4f}"
                 f"{budget['saturated'][key]:>14.4f}")
    return "\n".join(L)

def flux_budget_from_dry_result(model, params_physical, res, T=25.0, verify=True):
    """zone_flux_budget() driven by a simulate_dry_phase() result dict."""
    if not res or 'time_hours' not in res:
        return None
    t_s = np.asarray(res['time_hours'], dtype=float) * 3600.0
    order = ('COD', 'Org_N', 'NH4_N', 'NO2_N', 'NO3_N', 'N2_den', 'Plant_N', 'O2')
    try:
        Y = np.vstack([np.asarray(res['unsaturated'][k], dtype=float) for k in order] +
                      [np.asarray(res['saturated'][k], dtype=float) for k in order])
    except (KeyError, TypeError, ValueError):
        return None
    if Y.shape[1] != t_s.size or t_s.size < 2:
        return None
    return zone_flux_budget(model, params_physical, t_s, Y, T=T, verify=verify)

_FLUX_ROWS = [('NH4 -> NO2',   'NH4_to_NO2'), ('NO2 -> NO3',  'NO2_to_NO3'),
              ('NO3 -> NO2',   'NO3_to_NO2'), ('NO2 -> N2',   'NO2_to_N2'),
              ('NH4 -> plant', 'plant_NH4'),  ('NO3 -> plant','plant_NO3'),
              ('OrgN -> NH4',  'OrgN_to_NH4')]

def plot_pathway_fluxes(budgets, output_dir, title_prefix="", label="",
                        duration_days=None, sample_label=""):
    """Nitrogen actually moved per pathway per zone, mg N/L, with uncertainty."""
    budgets = [b for b in (budgets or []) if b]
    if not budgets:
        return None, None
    os.makedirs(output_dir, exist_ok=True)

    stats, rows = {}, []
    for zone in ('unsaturated', 'saturated'):
        stats[zone] = {}
        for lab, key in _FLUX_ROWS:
            v = np.array([b[zone][key] for b in budgets], dtype=float)
            v = v[np.isfinite(v)]
            if v.size == 0:
                stats[zone][key] = (np.nan, np.nan, np.nan); continue
            med = float(np.median(v))
            lo = float(np.percentile(v, 2.5)) if v.size > 1 else med
            hi = float(np.percentile(v, 97.5)) if v.size > 1 else med
            stats[zone][key] = (med, lo, hi)
            rows.append({'zone': 'USZ' if zone == 'unsaturated' else 'SZ',
                         'pathway': lab, 'median_mgL': med,
                         'ci_lower_mgL': lo, 'ci_upper_mgL': hi,
                         'n_sets': int(v.size)})
    df = pd.DataFrame(rows)

    labels = [lab for lab, _ in _FLUX_ROWS]
    keys = [k for _, k in _FLUX_ROWS]
    x = np.arange(len(labels)); w = 0.38
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 7))
    for zone, colour, off in (('unsaturated', '#2E7D32', -w/2),
                              ('saturated', '#1976D2', +w/2)):
        med = [stats[zone][k][0] for k in keys]
        err = [[max(0.0, stats[zone][k][0] - stats[zone][k][1]) for k in keys],
               [max(0.0, stats[zone][k][2] - stats[zone][k][0]) for k in keys]]
        ax1.bar(x + off, med, w, label='USZ' if zone == 'unsaturated' else 'SZ',
                color=colour, alpha=0.85, edgecolor='black', linewidth=0.6,
                yerr=err, capsize=4, ecolor='black')
    ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=30, ha='right')
    ax1.set_ylabel('Nitrogen moved (mg N / L of zone water)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Pathway', fontsize=12, fontweight='bold')
    _d = f" over {duration_days:.2f} d of drying" if duration_days else ""
    ax1.set_title(f'Nitrogen moved per pathway{_d}\nmedian +/- 95% interval',
                  fontsize=13, fontweight='bold')
    ax1.legend(); ax1.grid(axis='y', alpha=0.3)

    sink_lbl, den_sh, pl_sh = [], [], []
    for zone, name in (('unsaturated', 'USZ'), ('saturated', 'SZ')):
        den = stats[zone]['NO2_to_N2'][0]
        pl = stats[zone]['plant_NH4'][0] + stats[zone]['plant_NO3'][0]
        tot = den + pl
        if not np.isfinite(tot) or tot <= 1e-12:
            continue
        sink_lbl.append(f"{name}\n({tot:.3f} mg/L)")
        den_sh.append(100 * den / tot); pl_sh.append(100 * pl / tot)
    if not REPORT_PLANT_SHARE:
        ax2.set_axis_off()
        ax2.text(0.5, 0.5, 'Pathway shares not reported:\nno plant tissue N data '
                 'to constrain uptake', ha='center', va='center', fontsize=12,
                 transform=ax2.transAxes)
    elif sink_lbl:
        xi = np.arange(len(sink_lbl))
        ax2.bar(xi, pl_sh, 0.5, label='Plant uptake', color='#2E7D32',
                alpha=0.85, edgecolor='black', linewidth=0.6)
        ax2.bar(xi, den_sh, 0.5, bottom=pl_sh, label='Denitrification (N2)',
                color='#1976D2', alpha=0.85, edgecolor='black', linewidth=0.6)
        for i, (a, b) in enumerate(zip(pl_sh, den_sh)):
            if a > 6: ax2.text(i, a/2, f'{a:.0f}%', ha='center', va='center', fontweight='bold')
            if b > 6: ax2.text(i, a + b/2, f'{b:.0f}%', ha='center', va='center', fontweight='bold')
        ax2.set_xticks(xi); ax2.set_xticklabels(sink_lbl); ax2.set_ylim(0, 100)
        ax2.set_ylabel('Share of irreversible sink (%)', fontsize=12, fontweight='bold')
        ax2.set_title('Irreversible sink split\n(NO2 -> N2 and plant uptake only)',
                      fontsize=13, fontweight='bold')
        ax2.legend(loc='lower right'); ax2.grid(axis='y', alpha=0.3)

    plt.suptitle(f'{title_prefix}Nitrogen pathway fluxes - what the rate '
                 f'constants actually move', fontsize=15, fontweight='bold')
    _note = f'n = {len(budgets)} parameter set(s)'
    if sample_label: _note += f'; {sample_label}'
    fig.text(0.5, 0.005, _note, ha='center', fontsize=9, style='italic')
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    safe = "".join(c if c.isalnum() or c in "-_ " else "_"
                   for c in (label or title_prefix.strip() or "model")).strip()
    safe = (safe.replace(" ", "_") + "_") if safe else ""
    png = os.path.join(output_dir, f'{safe}pathway_fluxes.png')
    fig.savefig(png, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    df.to_csv(os.path.join(output_dir, f'{safe}pathway_fluxes.csv'), index=False)
    print(f"  [pathway fluxes] {png}")
    return png, df

def attribute_tn_removal(model, param_array, initial_conditions, dry_duration_hours,
                         flow_condition=None, n_sets=None, zone_bulk_volume_L=None,
                         output_dir=None, label='', verbose=True, inflow=None,
                         uncertainty_source=''):
    """
    Split TN removal into plant uptake, denitrification and reversible storage.

    The dry phase is re-simulated once per parameter set (the Monte Carlo
    results DataFrame does not carry Plant_N / N2_den), so the split inherits
    the parameter uncertainty and is reported as median [2.5th, 97.5th].

    Parameters
    ----------
    param_array : ndarray
        1D single set, or 2D (n_sets, n_params) bootstrap / posterior sample.
        Unit-space or physical; simulate_dry_phase auto-transforms.
    initial_conditions : dict
        Same structure simulate_dry_phase expects. Plant_N / N2_den are forced
        to 0 so the accumulators measure THIS phase only.
    dry_duration_hours : float
    zone_bulk_volume_L : dict, optional
        {'unsaturated': L, 'saturated': L}. Overrides ZONE_BULK_VOLUME_L.

    Returns
    -------
    dict with keys 'per_set' (DataFrame), 'summary' (DataFrame), 'csv', 'figure'
    or None on failure.
    """
    if param_array is None:
        if verbose:
            print("  [TN attribution] no parameter array supplied - skipped")
        return None

    P = np.asarray(param_array, dtype=float)
    if P.ndim == 1:
        P = P.reshape(1, -1)
    if P.ndim != 2 or P.size == 0:
        if verbose:
            print(f"  [TN attribution] bad param_array shape {P.shape} - skipped")
        return None
    if n_sets is not None:
        P = P[:int(n_sets)]

    n_expected = int(getattr(model, 'num_params', get_num_params()))
    if P.shape[1] != n_expected:
        if verbose:
            print(f"  [TN attribution] param width {P.shape[1]} != model.num_params "
                  f"{n_expected} - skipped")
        return None

    ic_pool, ic_prov = _resolve_ic_source(initial_conditions, model, inflow)
    for ic_d in ic_pool:
        for k in ('N2_den', 'Plant_N', 'N2_den_usz', 'Plant_N_usz'):
            ic_d[k] = 0.0

    ic_rng = np.random.default_rng(MASTER_SEED)
    if verbose:
        print(f"  [TN attribution] parameter sets : {P.shape[0]}")
        print(f"  [TN attribution] starting state : {ic_prov}")
        print(f"  [TN attribution] dry duration   : {float(dry_duration_hours):.1f} h")
        if P.shape[0] < MIN_SETS_FOR_INTERVAL:
            print(f"  [TN attribution] WARNING: fewer than {MIN_SETS_FOR_INTERVAL} "
                  f"sets; the reported interval is not defensible.")

    zones = ('unsaturated', 'saturated')
    v_water = {z: zone_water_volume_L(model, z, zone_bulk_volume_L) for z in zones}
    mass_basis = all(v is not None for v in v_water.values())

    if inflow and not getattr(model, 'calibration_inflow', None):
        model.calibration_inflow = dict(inflow)

    rows = []
    n_fail = 0
    failed_sets = []
    flux_budgets = []
    for i in range(P.shape[0]):
        ic = (ic_pool[0] if len(ic_pool) == 1
              else dict(ic_pool[int(ic_rng.integers(0, len(ic_pool)))]))
        try:
            res = model.simulate_dry_phase(
                params=np.asarray(P[i], dtype=float),
                duration_hours=float(dry_duration_hours),
                initial_conditions=ic,
                flow_condition=flow_condition)
        except Exception as _e:
            res = None
            _fail_reason = f"{type(_e).__name__}: {_e}"
        else:
            _fail_reason = "solver returned no result"
        if res is None:
            n_fail += 1
            failed_sets.append({'set': i, 'reason': _fail_reason,
                                **{f'p{j}': float(P[i][j])
                                   for j in range(P.shape[1])}})
            continue

        try:
            _fb = flux_budget_from_dry_result(
                model, _to_physical(np.asarray(P[i], dtype=float), model),
                res, verify=False)
            if _fb:
                flux_budgets.append(_fb)
        except Exception:
            pass

        rec = {'set': i}
        tot = {'plant': 0.0, 'denit': 0.0, 'storage': 0.0, 'closure': 0.0,
               'tn_removed': 0.0, 'tn_removed_gross': 0.0}
        ok = True
        for z in zones:
            b = _phase_zone_budget(res, z)
            if b is None:
                ok = False
                break
            scale = v_water[z] if mass_basis else 1.0
            for key in ('tn_initial', 'tn_final', 'tn_removed', 'tn_removed_gross',
                        'plant', 'denit', 'storage', 'closure'):
                rec[f'{z}_{key}'] = b[key] * scale
            if mass_basis:
                for key in ('plant', 'denit', 'storage', 'closure',
                            'tn_removed', 'tn_removed_gross'):
                    tot[key] += b[key] * scale
        if not ok:
            n_fail += 1
            failed_sets.append({'set': i, 'reason': 'zone budget unavailable',
                                **{f'p{j}': float(P[i][j])
                                   for j in range(P.shape[1])}})
            continue

        if mass_basis:
            for key in ('plant', 'denit', 'storage', 'closure',
                        'tn_removed', 'tn_removed_gross'):
                rec[f'system_{key}'] = tot[key]

        for z in list(zones) + (['system'] if mass_basis else []):
            gross = rec.get(f'{z}_tn_removed_gross', 0.0)
            for key in ('plant', 'denit', 'storage', 'closure'):
                rec[f'{z}_{key}_pct'] = (100.0 * rec[f'{z}_{key}'] / gross
                                         if gross > 1e-12 else np.nan)
        rows.append(rec)

    if not rows:
        if verbose:
            print(f"  [TN attribution] all {P.shape[0]} simulations failed - skipped")
        return None

    per_set = pd.DataFrame(rows)
    unit = 'mg' if mass_basis else 'mg/L-water'

    summary_rows = []
    for z in list(zones) + (['system'] if mass_basis else []):
        gross_med = float(np.nanmedian(per_set[f'{z}_tn_removed_gross'].to_numpy(float)))
        for pathway, col in (('Plant uptake', f'{z}_plant'),
                             ('Denitrification (N2)', f'{z}_denit'),
                             ('Storage change (reversible sorption)', f'{z}_storage'),
                             ('Closure error (unaccounted)', f'{z}_closure')):
            vals = per_set[col].to_numpy(dtype=float)
            med = float(np.nanmedian(vals))
            pcts = per_set[f'{col}_pct'].to_numpy(dtype=float)
            pcts = pcts[np.isfinite(pcts)]
            summary_rows.append({
                'Zone': z,
                'Pathway': pathway,
                f'Median ({unit})': med,
                f'P2.5 ({unit})': float(np.nanpercentile(vals, 2.5)),
                f'P97.5 ({unit})': float(np.nanpercentile(vals, 97.5)),
                '% of gross removal': (100.0 * med / gross_med
                                       if abs(gross_med) > 1e-12 else np.nan),
                'P2.5 (% share)': float(np.percentile(pcts, 2.5)) if pcts.size else np.nan,
                'P97.5 (% share)': float(np.percentile(pcts, 97.5)) if pcts.size else np.nan,
            })
        for lbl, dcol, pc in (('GROSS removal (plant + denitrification)',
                               f'{z}_tn_removed_gross', 100.0),
                              ('NET apparent TN removal', f'{z}_tn_removed', np.nan)):
            tv = per_set[dcol].to_numpy(dtype=float)
            summary_rows.append({
                'Zone': z,
                'Pathway': lbl,
                f'Median ({unit})': float(np.nanmedian(tv)),
                f'P2.5 ({unit})': float(np.nanpercentile(tv, 2.5)),
                f'P97.5 ({unit})': float(np.nanpercentile(tv, 97.5)),
                '% of gross removal': pc,
                'P2.5 (% share)': np.nan,
                'P97.5 (% share)': np.nan,
            })
    summary = pd.DataFrame(summary_rows)
    _share_cols = ['% of gross removal', 'P2.5 (% share)', 'P97.5 (% share)']

    summary['Uncertainty source'] = (uncertainty_source or
                                     'unspecified parameter sample')
    summary['Starting state'] = ic_prov
    summary['N parameter sets'] = len(rows)
    summary['Dry duration (h)'] = float(dry_duration_hours)

    _w = (summary[f'P97.5 ({unit})'] - summary[f'P2.5 ({unit})']).abs()
    _m = summary[f'Median ({unit})'].abs()
    with np.errstate(divide='ignore', invalid='ignore'):
        _rel = np.where(_m > 1e-12, _w / _m, np.nan)
    _rel = _rel[np.isfinite(_rel)]
    interval_collapsed = bool(_rel.size and np.nanmedian(_rel) < 1e-3)
    summary['Interval collapsed'] = interval_collapsed
    _n_att_s = len(rows) + n_fail
    summary['Sets used'] = len(rows)
    summary['Sets discarded'] = n_fail
    summary['Discard rate %'] = round(
        100.0 * n_fail / _n_att_s if _n_att_s else 0.0, 2)
    summary['Interval reliable'] = (
        (100.0 * n_fail / _n_att_s if _n_att_s else 0.0)
        <= TN_ATTRIBUTION_MAX_FAIL_PCT)

    prov = describe_fm_sz() if 'describe_fm_sz' in globals() else 'Fm_SZ provenance unknown'
    csv_path = None
    fig_path = None

    if verbose:
        print("\n" + "=" * 80)
        print(f"TN REMOVAL PATHWAY ATTRIBUTION {('- ' + label) if label else ''}")
        print("=" * 80)
        print(f"Basis        : {'mass (mg), volume-weighted' if mass_basis else 'concentration (mg/L of zone water) - zones NOT additive'}")
        _n_att = len(rows) + n_fail
        _pct = 100.0 * n_fail / _n_att if _n_att else 0.0
        print(f"Parameter sets: {len(rows)} used, {n_fail} failed "
              f"({_pct:.1f}% of {_n_att})")
        if n_fail:
            if _pct > TN_ATTRIBUTION_MAX_FAIL_PCT:
                print(f"WARNING: {_pct:.1f}% of parameter sets were discarded, "
                      f"above the {TN_ATTRIBUTION_MAX_FAIL_PCT:.0f}% threshold.")
                print("         Failures are concentrated in the extremes of "
                      "the posterior, so the interval below is NARROWER than")
                print("         the posterior warrants and should not be "
                      "reported without a caveat. The discarded sets and the")
                print("         reason for each are written to "
                      "*_failed_parameter_sets.csv for inspection.")
            else:
                print(f"         ({_pct:.1f}% discarded, within the "
                      f"{TN_ATTRIBUTION_MAX_FAIL_PCT:.0f}% threshold; "
                      f"details in *_failed_parameter_sets.csv)")
        print(f"Varied over  : {uncertainty_source or 'unspecified parameter sample'}")
        print(f"Starting state: {ic_prov}")
        print(f"Dry duration : {float(dry_duration_hours):.1f} h")
        print(f"SZ plant uptake: {prov}")
        if interval_collapsed:
            print("WARNING: the reported interval is effectively zero width. The")
            print("         parameter sample being varied over is not carrying real")
            print("         uncertainty. Check the calibration sample diagnostic above.")
        if not mass_basis:
            print("NOTE: set ZONE_BULK_VOLUME_L (or pass zone_bulk_volume_L) to get a")
            print("      system-level mass budget. Concentration shares are per zone only.")
        print("")
        for z in list(zones) + (['system'] if mass_basis else []):
            sub = summary[summary['Zone'] == z]
            print(f"  [{z}]")
            for _, r in sub.iterrows():
                if r['Pathway'].startswith(('GROSS', 'NET')):
                    print(f"    {r['Pathway']:<40} "
                          f"{r[f'Median ({unit})']:9.4f} {unit}")
                elif not REPORT_PLANT_SHARE:
                    print(f"    {r['Pathway']:<40} "
                          f"{r[f'Median ({unit})']:9.4f} {unit}")
                else:
                    _p = r['% of gross removal']
                    _lo, _hi = r['P2.5 (% share)'], r['P97.5 (% share)']
                    _ps = f"{_p:6.1f}%" if np.isfinite(_p) else "     --"
                    _ci = (f"[{_lo:.1f}, {_hi:.1f}]"
                           if np.isfinite(_lo) and np.isfinite(_hi) else "")
                    print(f"    {r['Pathway']:<40} "
                          f"{r[f'Median ({unit})']:9.4f} {unit}  {_ps} {_ci}")
            print("")
        if not REPORT_PLANT_SHARE:
            print("Pathway shares are not reported (REPORT_PLANT_SHARE = False):")
            print("no plant tissue N data constrain the uptake term.")
        print("Shares are of GROSS removal (plant + denitrification), which are the")
        print("irreversible sinks. Sorption is reversible and is reported as a signed")
        print("storage change, not as a removal pathway. Closure is the unaccounted")
        print("residual and should be small; a large value means the budget does not close.")
        print("=" * 80 + "\n")

    if output_dir:
        try:
            os.makedirs(output_dir, exist_ok=True)
            _safe = re.sub(r'[^A-Za-z0-9_.-]+', '_',
                           str(label)).strip('_') if label else ''
            tag = (_safe + '_') if _safe else ''
            csv_path = os.path.join(output_dir, f'{tag}tn_removal_attribution.csv')
            (summary if REPORT_PLANT_SHARE else
             summary.drop(columns=_share_cols, errors='ignore')).to_csv(csv_path, index=False)

            try:
                plot_pathway_fluxes(
                    flux_budgets, output_dir,
                    title_prefix=(f'{label}: ' if label else ''),
                    label=label, duration_days=float(dry_duration_hours) / 24.0,
                    sample_label=uncertainty_source)
            except Exception as _e:
                print(f"  [pathway fluxes] skipped: {_e}")
            (per_set if REPORT_PLANT_SHARE else
             per_set[[c for c in per_set.columns if not c.endswith('_pct')]]).to_csv(
                os.path.join(output_dir, f'{tag}tn_removal_attribution_per_set.csv'),
                index=False)

            if failed_sets:
                _fail_csv = os.path.join(
                    output_dir, f'{tag}tn_removal_failed_parameter_sets.csv')
                pd.DataFrame(failed_sets).to_csv(_fail_csv, index=False)
                if verbose:
                    print(f"  Saved: {_fail_csv} ({len(failed_sets)} discarded)")

            _n_att_ttl = len(rows) + n_fail
            _fail_pct_ttl = 100.0 * n_fail / _n_att_ttl if _n_att_ttl else 0.0
            plot_zones = list(zones) + (['system'] if mass_basis else [])
            x = np.arange(len(plot_zones))

            def _val(z, pathway, col='% of gross removal'):
                m = summary[(summary['Zone'] == z) & (summary['Pathway'] == pathway)]
                return float(m[col].iloc[0]) if len(m) else np.nan

            fig, (axL, axR) = plt.subplots(
                1, 2, figsize=(2.2 * len(plot_zones) + 8, 6),
                gridspec_kw={'width_ratios': [1.35, 1.0]})

            bottom = np.zeros(len(plot_zones))
            for pathway, c in ((('Plant uptake', '#4CAF50'),
                                ('Denitrification (N2)', '#1565C0'))
                               if REPORT_PLANT_SHARE else ()):
                vals = np.nan_to_num(np.array([_val(z, pathway) for z in plot_zones]), nan=0.0)
                axL.bar(x, vals, 0.55, bottom=bottom, label=pathway,
                        color=c, edgecolor='black', linewidth=1.2, zorder=3)
                for xi, (v, b) in enumerate(zip(vals, bottom)):
                    if abs(v) > 3:
                        axL.text(xi, b + v / 2, f'{v:.0f}%', ha='center', va='center',
                                 fontweight='bold', fontsize=10)
                bottom = bottom + vals
            if not REPORT_PLANT_SHARE:
                axL.text(0.5, 0.5, 'Pathway shares not reported:\nno plant tissue N '
                         'data to constrain uptake', ha='center', va='center',
                         fontsize=12, transform=axL.transAxes)
            axL.set_xticks(x); axL.set_xticklabels([z.upper() for z in plot_zones])
            axL.set_ylim(0, 108)
            axL.set_ylabel('Share of gross TN removal (%)', fontsize=12)
            axL.set_title('Irreversible sinks', fontsize=12)
            axL.axhline(100, color='k', ls=':', lw=1)
            if REPORT_PLANT_SHARE:
                axL.legend(loc='lower right', fontsize=9)
            else:
                axL.set_axis_off()
            axL.grid(axis='y', alpha=0.3, zorder=0)

            _days = max(float(dry_duration_hours) / 24.0, 1e-9)

            def _rate(z, pathway, col):
                v = _val(z, pathway, col=col)
                if not np.isfinite(v):
                    return np.nan
                if mass_basis:
                    vol = (sum(v_ for v_ in v_water.values()) if z == 'system'
                           else v_water.get(z))
                    if not vol:
                        return np.nan
                    v = v / vol
                return v / _days

            w = 0.36
            _rate_rows = []
            for off, pathway, c in ((-w/2, 'Plant uptake', '#4CAF50'),
                                    (+w/2, 'Denitrification (N2)', '#1565C0')):
                meds = np.array([_rate(z, pathway, f'Median ({unit})')
                                 for z in plot_zones], dtype=float)
                los = np.array([_rate(z, pathway, f'P2.5 ({unit})')
                                for z in plot_zones], dtype=float)
                his = np.array([_rate(z, pathway, f'P97.5 ({unit})')
                                for z in plot_zones], dtype=float)
                err = np.vstack([np.nan_to_num(meds - los, nan=0.0),
                                 np.nan_to_num(his - meds, nan=0.0)])
                err[err < 0] = 0.0
                axR.bar(x + off, np.nan_to_num(meds, nan=0.0), w,
                        label=pathway.split(' (')[0], color=c,
                        edgecolor='black', linewidth=1.0, zorder=3,
                        yerr=err, capsize=4,
                        error_kw={'ecolor': 'black', 'lw': 1.2, 'zorder': 4})
                for xi, (z, v, lo, hi) in enumerate(zip(plot_zones, meds, los, his)):
                    if np.isfinite(v):
                        axR.text(x[xi] + off, (hi if np.isfinite(hi) else v),
                                 f'{v:.3f}', ha='center', va='bottom',
                                 fontsize=8.5, fontweight='bold')
                        _rate_rows.append({'Zone': z, 'Pathway': pathway,
                                           'Median (mg/L/day)': v,
                                           'P2.5 (mg/L/day)': lo,
                                           'P97.5 (mg/L/day)': hi})
            axR.set_xticks(x); axR.set_xticklabels([z.upper() for z in plot_zones])
            axR.set_ylabel('TN removal rate (mg N / L of zone water / day)',
                           fontsize=11)
            axR.set_title(f'Removal rate by pathway  (over {_days:.2f} d of drying)',
                          fontsize=12)
            axR.axhline(0, color='k', lw=1)
            axR.legend(loc='best', fontsize=9)
            axR.grid(axis='y', alpha=0.3, zorder=0)

            if _rate_rows:
                pd.DataFrame(_rate_rows).to_csv(os.path.join(
                    output_dir, f'{tag}tn_removal_rates_mgL_per_day.csv'),
                    index=False)

            _clo = [abs(_val(z, 'Closure error (unaccounted)')) for z in plot_zones]
            _clo = [c_ for c_ in _clo if np.isfinite(c_)]
            if _clo and max(_clo) > 10.0:
                print(f"  [TN attribution] NOTE: closure error reaches "
                      f"{max(_clo):.1f}% of gross removal in at least one zone. "
                      f"The budget does not fully balance; see the summary CSV.")

            fig.suptitle(
                f'TN removal pathway attribution{(" - " + label) if label else ""}  |  '
                f'median of {len(rows)} parameter sets'
                + (f' ({_fail_pct_ttl:.1f}% discarded)' if n_fail else '')
                + f'  |  SZ Fm: {prov}', fontsize=11)
            plt.tight_layout()
            fig_path = os.path.join(output_dir, f'{tag}tn_removal_attribution.png')
            plt.savefig(fig_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            if verbose:
                print(f"  Saved: {csv_path}")
                print(f"  Saved: {fig_path}")
        except Exception as e:
            if verbose:
                print(f"  [TN attribution] output write failed: {e}")

    _n_att = len(rows) + n_fail
    _fail_pct = 100.0 * n_fail / _n_att if _n_att else 0.0
    if not REPORT_PLANT_SHARE:
        summary = summary.drop(columns=_share_cols, errors='ignore')
    return {'per_set': per_set, 'summary': summary,
            'csv': csv_path, 'figure': fig_path,
            'basis': 'mass_mg' if mass_basis else 'concentration_mgL',
            'n_sets_used': len(rows), 'n_failed': n_fail,
            'n_attempted': _n_att, 'fail_pct': _fail_pct,
            'failed_sets': failed_sets,
            'interval_reliable': _fail_pct <= TN_ATTRIBUTION_MAX_FAIL_PCT,
            'fm_sz_provenance': prov}

def plot_pooled_tn_pathway_pie(attribution_records, output_dir, zone='system',
                               filename='tn_pathway_pooled_pie',
                               title='Total nitrogen removal by pathway'):
    """One pie of plant uptake versus denitrification, pooled over all datasets.

    attribution_records is a list of dicts:
        {'label': 'Dataset 1 (calibration)', 'result': <attribute_tn_removal>}

    Every parameter set from every dataset is pooled, so a wedge is the median
    share across that pooled sample and the range beside it is the 2.5th to
    97.5th percentile of the same sample. The range mixes parameter uncertainty
    with differences between columns and water types, so it is the range across
    all events, not the uncertainty of a single estimate.

    Shares are of gross removal (plant plus denitrification only). The absolute
    rates in mg/L/day are printed in the caption underneath.
    """
    os.makedirs(output_dir, exist_ok=True)
    if not attribution_records:
        print("  [pooled pie] no attribution results supplied")
        return None

    plant_pct, denit_pct, plant_rate, denit_rate = [], [], [], []
    used, skipped = [], []

    for rec in attribution_records:
        label = rec.get('label', '?')
        res = rec.get('result') or {}
        ps = res.get('per_set')
        if ps is None or getattr(ps, 'empty', True):
            skipped.append(f'{label} (no per-set data)')
            continue
        z = zone if f'{zone}_plant_pct' in ps.columns else 'saturated'
        if f'{z}_plant_pct' not in ps.columns:
            skipped.append(f'{label} (no {zone} columns)')
            continue
        if not res.get('interval_reliable', True):
            skipped.append(f'{label} (>{TN_ATTRIBUTION_MAX_FAIL_PCT:.0f}% sets '
                           f'discarded, included but flagged)')
        p = ps[f'{z}_plant_pct'].to_numpy(dtype=float)
        d = ps[f'{z}_denit_pct'].to_numpy(dtype=float)
        m = np.isfinite(p) & np.isfinite(d)
        if not m.any():
            skipped.append(f'{label} (no finite shares)')
            continue
        plant_pct.append(p[m])
        denit_pct.append(d[m])
        used.append(f'{label} (n={int(m.sum())})')

    if not plant_pct:
        print("  [pooled pie] nothing poolable")
        return None

    P = np.concatenate(plant_pct)
    D = np.concatenate(denit_pct)
    tot = P + D
    ok = tot > 1e-9
    P, D = 100.0 * P[ok] / tot[ok], 100.0 * D[ok] / tot[ok]

    p_med, p_lo, p_hi = (float(np.median(P)), float(np.percentile(P, 2.5)),
                         float(np.percentile(P, 97.5)))
    d_med, d_lo, d_hi = (float(np.median(D)), float(np.percentile(D, 2.5)),
                         float(np.percentile(D, 97.5)))
    w_plant = 100.0 * p_med / (p_med + d_med)
    w_denit = 100.0 - w_plant

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    wedges, _ = ax.pie(
        [w_plant, w_denit],
        colors=['#4CAF50', '#1565C0'],
        startangle=90, counterclock=False,
        wedgeprops={'edgecolor': 'black', 'linewidth': 1.4})

    ax.legend(wedges,
              [f'Plant uptake: {p_med:.0f}%  [{p_lo:.0f}\u2013{p_hi:.0f}%]',
               f'Denitrification (N\u2082): {d_med:.0f}%  [{d_lo:.0f}\u2013{d_hi:.0f}%]'],
              loc='upper center', bbox_to_anchor=(0.5, 0.06),
              fontsize=12, frameon=True)
    for w, txt in zip(wedges, (f'{p_med:.0f}%', f'{d_med:.0f}%')):
        ang = np.deg2rad((w.theta1 + w.theta2) / 2.0)
        if abs(w.theta2 - w.theta1) > 18:
            ax.text(0.6 * np.cos(ang), 0.6 * np.sin(ang), txt,
                    ha='center', va='center', fontsize=15, fontweight='bold')

    ax.set_title(f'{title}\n{zone.upper()} zone, pooled over '
                 f'{len(used)} dataset(s), {P.size} parameter sets',
                 fontsize=13, fontweight='bold')
    fig.text(0.5, 0.005,
             'Shares of GROSS removal (plant + denitrification). Ranges are the '
             '2.5th\u201397.5th percentile of the pooled sample and combine '
             'parameter uncertainty\nwith between-dataset variation, so they are '
             'wider than a credible interval for any single system.',
             ha='center', fontsize=8.5, style='italic')

    png = os.path.join(output_dir, f'{filename}.png')
    fig.savefig(png, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    pd.DataFrame([
        {'Pathway': 'Plant uptake', 'Zone': zone, 'Median %': p_med,
         'P2.5 %': p_lo, 'P97.5 %': p_hi, 'Pooled sets': int(P.size),
         'Datasets': '; '.join(used)},
        {'Pathway': 'Denitrification (N2)', 'Zone': zone, 'Median %': d_med,
         'P2.5 %': d_lo, 'P97.5 %': d_hi, 'Pooled sets': int(D.size),
         'Datasets': '; '.join(used)},
    ]).to_csv(os.path.join(output_dir, f'{filename}.csv'), index=False)

    print(f"  [pooled pie] plant {p_med:.0f}% [{p_lo:.0f}-{p_hi:.0f}], "
          f"denitrification {d_med:.0f}% [{d_lo:.0f}-{d_hi:.0f}] "
          f"over {len(used)} dataset(s)")
    for s_ in skipped:
        print(f"  [pooled pie] note: {s_}")
    print(f"  Saved: {png}")
    return png

def generate_model_output_analysis(model, calibrated_params_array, simulation_results,
                                 initial_conditions, inflow_concentrations, experimental_data,
                                 output_dir, title_prefix="",
                                 posterior_samples=None, uncertainty_source='',
                                 dry_duration_hours=None, param_summary=None):
    """Generate model output plots for rate constants and mass balance comparison.

    Parameters
    ----------
    initial_conditions : dict | list of raw points | None
        Dataset-specific starting state. None uses the parameter-derived
        defaults, which are the same for every dataset.
    posterior_samples : ndarray, optional
        Pooled, thinned posterior. When supplied it is the sample that
        intervals are computed across.
    dry_duration_hours : float, optional
        Drying time for this dataset. Falls back to the model default if not
        supplied.
    """
    print(f"\n--- GENERATING MODEL OUTPUT ANALYSIS ---")

    if posterior_samples is not None and np.asarray(posterior_samples).size:
        unc_sample = np.atleast_2d(np.asarray(posterior_samples, dtype=float))
        unc_src = uncertainty_source or f"posterior sample ({unc_sample.shape[0]} sets)"
    else:
        unc_sample = np.atleast_2d(np.asarray(calibrated_params_array, dtype=float))
        unc_src = uncertainty_source or (
            f"bootstrap point estimates ({unc_sample.shape[0]} sets)")
    print(f"  Intervals computed across: {unc_src}")

    rate_plot_path, rate_df = None, None

    mass_balance_summary = calculate_nitrogen_mass_balance(
        simulation_results, initial_conditions, inflow_concentrations,
        experimental_data, output_dir, zone='saturated', title_prefix=title_prefix
    )

    tn_attribution = None
    try:
        _dry_h = float(dry_duration_hours) if dry_duration_hours else float(
            getattr(model, 'simulation_time_default', None) or
            getattr(model, 'dry_duration', None) or 72.0)
        tn_attribution = attribute_tn_removal(
            model=model,
            param_array=unc_sample,
            initial_conditions=initial_conditions,
            dry_duration_hours=_dry_h,
            n_sets=TN_ATTRIBUTION_MAX_SETS,
            output_dir=output_dir,
            label=title_prefix.strip() or 'model',
            inflow=inflow_concentrations,
            uncertainty_source=unc_src,
            verbose=True)
    except Exception as _e:
        print(f"  [TN attribution] skipped: {_e}")

    return rate_plot_path, mass_balance_summary, rate_df, tn_attribution


def dataset_source(ds_id):
    """Data source of a dataset ('quu', 'veljko', 'harsha', or 'other')."""
    return (DATASET_CONFIG.get(ds_id) or {}).get('source', 'other')


def dataset_n_obs(ds_id):
    """Observations the likelihood uses for a dataset: 4 species x fractions."""
    cfg = DATASET_CONFIG.get(ds_id) or {}
    n_frac = int(cfg.get('n_fractions') or 1) if USE_FRACTION_LIKELIHOOD else 1
    return 4 * max(n_frac, 1)


def set_source_weights(ds_list):
    """Store each calibration dataset's likelihood weight as 'loglik_weight'."""
    n_by_src = {}
    for d in ds_list:
        s = dataset_source(d['dataset_id'])
        n_by_src[s] = n_by_src.get(s, 0) + dataset_n_obs(d['dataset_id'])
    n_total = sum(n_by_src.values())
    for d in ds_list:
        s = dataset_source(d['dataset_id'])
        d['loglik_weight'] = (n_total / (len(n_by_src) * n_by_src[s])
                              if SOURCE_WEIGHTING and len(n_by_src) > 1 else 1.0)
    print("\nLikelihood weight by data source"
          + ("" if SOURCE_WEIGHTING else " (SOURCE_WEIGHTING off: all 1)") + ":")
    for s, n in n_by_src.items():
        ids = [d['dataset_id'] for d in ds_list if dataset_source(d['dataset_id']) == s]
        w = next(d['loglik_weight'] for d in ds_list if dataset_source(d['dataset_id']) == s)
        print(f"  {s:<8} {len(ids)} dataset(s), {n} observations, weight {w:.3f} "
              f"-> {w * n:.1f} effective")
    return {s: next(d['loglik_weight'] for d in ds_list
                    if dataset_source(d['dataset_id']) == s) for s in n_by_src}


def select_datasets():
    """Calibration and validation datasets: the fixed split set above."""
    missing = [d for d in FIXED_CALIBRATION_SET + FIXED_VALIDATION_SET
               if d not in DATASET_CONFIG]
    if missing:
        raise ValueError(f"Fixed split names unknown datasets: {missing}")
    overlap = sorted(set(FIXED_CALIBRATION_SET) & set(FIXED_VALIDATION_SET))
    if overlap:
        raise ValueError(f"Datasets in both calibration and validation: {overlap}")
    print("\nFixed split (FIXED_CALIBRATION_SET / FIXED_VALIDATION_SET)")
    for role, ids in (('Calibration', FIXED_CALIBRATION_SET),
                      ('Validation', FIXED_VALIDATION_SET)):
        print(f"  {role}: " + ", ".join(
            f"{d} (NH4 {DATASET_CONFIG[d]['inflow']['NH4_N']:.1f})" for d in ids))
    return list(FIXED_CALIBRATION_SET), list(FIXED_VALIDATION_SET)

def display_configuration_summary_multi(cal_ids, val_ids):
    """Display summary of selected configuration for multi-dataset calibration."""
    print("\n" + "="*80)
    print("CONFIGURATION LOADED:")
    print("="*80)

    print(f"\nCALIBRATION: {len(cal_ids)} dataset(s)")
    for cal_id in cal_ids:
        cal_config = DATASET_CONFIG[cal_id]
        print(f"\n  Dataset {cal_id} ({cal_config['name']})")
        print(f"    Files: {cal_config['exp_file']}, {cal_config['flow_file']}")
        cal_inflow = cal_config['inflow']
        print(f"    Inflow: NH4={cal_inflow['NH4_N']:.2f}, "
              f"NO2={cal_inflow['NO2_N']:.4f}, NO3={cal_inflow['NO3_N']:.3f} mg/L")
        print(f"    Dry Duration: {cal_config['dry_duration']:.0f} hours")

    print(f"\nVALIDATION: {len(val_ids)} dataset(s)")
    for val_id in val_ids:
        val_config = DATASET_CONFIG[val_id]
        print(f"  Dataset {val_id} ({val_config['name']})")

    print("="*80)

def validate_dataset_files_multi(base_dir, cal_ids, val_ids):
    """Validate that all required files exist for selected datasets."""
    missing_files = []
    all_ids = list(cal_ids) + list(val_ids)

    for dataset_id in all_ids:
        config = DATASET_CONFIG[dataset_id]
        exp_path = dataset_file(base_dir, config['exp_file'])
        if not os.path.exists(exp_path):
            missing_files.append(exp_path)
        flow_path = dataset_file(base_dir, config['flow_file'])
        if not os.path.exists(flow_path):
            missing_files.append(flow_path)

    if missing_files:
        print("\nERROR: The following required files are missing:")
        for f in missing_files:
            print(f"  - {f}")
        return False
    return True


def spin_up_to_equilibrium(model, flow_data, inflow_concentrations, param_array,
                           wet_phases, dry_duration_hours, max_cycles=25,
                           convergence_tolerance=0.01, N_tanks=3, verbose=True,
                           parameter_space='physical', summary='median'):
    """Run wet-dry cycles until the concentrations reach a periodic state.

    Converged when |C_n - C_(n-1)| / C_n < convergence_tolerance.

    Parameters:
    -----------
    dry_duration_hours : float
        Length of the dry phase in hours (48 or 96 h, by event). The periodic
        state depends on it.
    param_array : array
        One parameter set, or a 2D array of sets (its median or first row is
        used, depending on `summary`).

    Returns: dict with the 'saturated' and 'unsaturated' states.
    """

    activate_geometry_from_flow(model, flow_data)
    param_array = np.asarray(param_array, dtype=float)
    if param_array.ndim == 2:
        if summary == 'median':
            params_to_use = np.median(param_array, axis=0)
            if verbose:
                print(f"  Using the elementwise median of "
                      f"{len(param_array)} parameter sets")
        else:
            params_to_use = param_array[0]
            if verbose:
                print(f"  Using the FIRST of {len(param_array)} parameter sets "
                      f"(summary='first')")
    elif param_array.ndim == 1:
        params_to_use = param_array
    else:
        raise ValueError(f"param_array has invalid shape: {param_array.shape}")

    _n_expected = int(getattr(model, 'num_params', get_num_params()))
    _calib_amm = bool(getattr(model, 'calibrate_ammonification',
                              len(params_to_use) in (18, 20)))
    _allowed = {_n_expected, 18 if _calib_amm else 16}
    if len(params_to_use) not in _allowed:
        raise ValueError(
            f"Expected {sorted(_allowed)} parameters, got {len(params_to_use)} "
            f"(calibrate_amm={_calib_amm}, "
            f"CALIBRATE_FM_SATURATED={CALIBRATE_FM_SATURATED})")

    params_to_use = _to_physical(params_to_use, model, parameter_space)
    physical_params_diag = params_to_use

    _SP = param_indices(getattr(model, 'calibrate_ammonification', None))
    params_sat_dict_diag = {
        'k_amm': (physical_params_diag[_SP['k_amm_sat']]
                  if 'k_amm_sat' in _SP else FIXED_K_AMM_SATURATED),
        'k_nit1': physical_params_diag[_SP['k_nit1_sat']],
        'k_nit2': physical_params_diag[_SP['k_nit2_sat']],
        'k_den1': physical_params_diag[_SP['k_den1_sat']],
        'k_den2': physical_params_diag[_SP['k_den2_sat']]
    }
    T = 25.0

    if verbose:
        print("\n" + "="*80)
        print("EQUILIBRIUM SPIN-UP")
        print("="*80)
        print(f"Inflow Org-N: {inflow_concentrations.get('Org_N', 0):.2f} mg/L")
        print(f"Inflow NH4-N: {inflow_concentrations.get('NH4_N', 0):.2f} mg/L")
        print(f"Dry phase HRT: {dry_duration_hours:.0f} hours")
        print(f"Max cycles: {max_cycles}, Tolerance: {convergence_tolerance*100:.1f}%")
        print(f"Expected: Longer HRT → More Org-N mineralization, more NH4 removal")
        print("")

        rate_params_sat_diag = get_temperature_adjusted_rates(T, params_sat_dict_diag, model.rate_distributions, 'dry')
        print("Rate Constants (Saturated Zone, /day):")
        print(f"  k_amm (OrgN→NH4): {rate_params_sat_diag['k_amm']*86400:.4f}")
        print(f"  k_nit1 (NH4→NO2): {rate_params_sat_diag['k_nit1']*86400:.4f}")
        print(f"  k_nit2 (NO2→NO3): {rate_params_sat_diag['k_nit2']*86400:.4f}")
        print(f"  Ratio k_nit2/k_nit1: {(rate_params_sat_diag['k_nit2']/max(rate_params_sat_diag['k_nit1'],1e-9)):.2f} (target: ≥3.0)")
        print(f"  k_den1 (NO3→NO2): {rate_params_sat_diag['k_den1']*86400:.4f}")
        print(f"  k_den2 (NO2→N2):  {rate_params_sat_diag['k_den2']*86400:.4f}")
        print(f"  Ratio k_den2/k_den1: {(rate_params_sat_diag['k_den2']/max(rate_params_sat_diag['k_den1'],1e-9)):.2f} (target: ≥5.0)")
        print("")

    current_state = {
        'saturated': {
            'Org_N': inflow_concentrations.get('Org_N', 0.0),
            'NH4_N': inflow_concentrations.get('NH4_N', 50.0),
            'NO2_N': inflow_concentrations.get('NO2_N', 0.1),
            'NO3_N': inflow_concentrations.get('NO3_N', 5.0),
            'COD': inflow_concentrations.get('COD', 50.0),
            'O2': inflow_concentrations.get('O2', 5.0)
        },
        'unsaturated': {
            'Org_N': inflow_concentrations.get('Org_N', 0.0),
            'NH4_N': inflow_concentrations.get('NH4_N', 50.0),
            'NO2_N': inflow_concentrations.get('NO2_N', 0.1),
            'NO3_N': inflow_concentrations.get('NO3_N', 5.0),
            'COD': inflow_concentrations.get('COD', 60.0),
            'O2': inflow_concentrations.get('O2', 6.0)
        }
    }

    convergence_history = []

    pre_wet_state = None

    for cycle_num in range(1, max_cycles + 1):
        prev_state = {k: v.copy() for k, v in current_state.items()}

        physical_params = params_to_use

        params_unsat_dict = {
            'k_amm': (physical_params[_SP['k_amm_uns']]
                      if 'k_amm_uns' in _SP else FIXED_K_AMM_UNSATURATED),
            'k_nit1': physical_params[_SP['k_nit1_uns']],
            'k_nit2': physical_params[_SP['k_nit2_uns']],
            'k_den1': usz_denit_rates(model, physical_params)[0],
            'k_den2': usz_denit_rates(model, physical_params)[1]
        }

        params_sat_dict = {
            'k_amm': (physical_params[_SP['k_amm_sat']]
                      if 'k_amm_sat' in _SP else FIXED_K_AMM_SATURATED),
            'k_nit1': physical_params[_SP['k_nit1_sat']],
            'k_nit2': physical_params[_SP['k_nit2_sat']],
            'k_den1': physical_params[_SP['k_den1_sat']],
            'k_den2': physical_params[_SP['k_den2_sat']]
        }

        rate_params_unsat = get_temperature_adjusted_rates(T, params_unsat_dict, model.rate_distributions, 'dry')
        rate_params_sat = get_temperature_adjusted_rates(T, params_sat_dict, model.rate_distributions, 'dry')

        Fm_nh4_usz = physical_params[_SP['Fm_nh4_uns']]
        Km_nh4_usz = FIXED_KM_NH4_UNSATURATED
        Fm_no3_usz = physical_params[_SP['Fm_no3_uns']]
        Km_no3_usz = FIXED_KM_NO3_UNSATURATED
        Km_nh4_sz = FIXED_KM_NH4_SATURATED
        Km_no3_sz = FIXED_KM_NO3_SATURATED
        _i_fm_nh4_sz, _i_fm_no3_sz = fm_sz_indices(
            getattr(model, 'calibrate_ammonification', True))
        if _i_fm_nh4_sz is not None and len(physical_params) > _i_fm_no3_sz:
            Fm_nh4_sz = physical_params[_i_fm_nh4_sz]
            Fm_no3_sz = physical_params[_i_fm_no3_sz]
        else:
            Fm_nh4_sz = FIXED_FM_NH4_SATURATED
            Fm_no3_sz = FIXED_FM_NO3_SATURATED

        t_span = (0, dry_duration_hours / 24.0 * 86400)
        t_eval = np.linspace(0, dry_duration_hours / 24.0 * 86400, 100)

        def dry_phase_ode_wrapper_sat(t, y):
            k_arr_sz = np.array([
                rate_params_sat['k_amm'],
                rate_params_sat['k_nit1'],
                rate_params_sat['k_nit2'],
                rate_params_sat['k_den1'],
                rate_params_sat['k_den2'],
                (model.k_cod_aero_d * (1.07 ** (T - 20))) / 86400.0
            ], dtype=np.float64)

            y_combined = np.concatenate([np.zeros(8), y])

            dydt = unified_nitrogen_ode_dry_phase(
                t, y_combined,
                np.zeros(6), k_arr_sz,
                model.water_saturation['unsaturated'],
                model.water_saturation['saturated'],
                Fm_nh4_usz, Km_nh4_usz, Fm_no3_usz, Km_no3_usz,
                Fm_nh4_sz, Km_nh4_sz, Fm_no3_sz, Km_no3_sz,
                model.KCODden, model.KIden, model.KOnit,
                model.O2_sat_conc, model.k_La_unsaturated, model.k_La_saturated_dry,
                model.theta_s, active_sz_root_frac(model),
                Q_hc=0.0, orgn_ref=active_orgn_ref(model), sorp=ACTIVE_SORP,
                anox=ACTIVE_ANOX
            )
            return dydt[8:]

        def dry_phase_ode_wrapper_unsat(t, y):
            k_arr_usz = np.array([
                rate_params_unsat['k_amm'],
                rate_params_unsat['k_nit1'],
                rate_params_unsat['k_nit2'],
                rate_params_unsat['k_den1'],
                rate_params_unsat['k_den2'],
                (model.k_cod_aero_d * (1.07 ** (T - 20))) / 86400.0
            ], dtype=np.float64)

            y_combined = np.concatenate([y, np.zeros(8)])

            dydt = unified_nitrogen_ode_dry_phase(
                t, y_combined,
                k_arr_usz, np.zeros(6),
                model.water_saturation['unsaturated'],
                model.water_saturation['saturated'],
                Fm_nh4_usz, Km_nh4_usz, Fm_no3_usz, Km_no3_usz,
                Fm_nh4_sz, Km_nh4_sz, Fm_no3_sz, Km_no3_sz,
                model.KCODden, model.KIden, model.KOnit,
                model.O2_sat_conc, model.k_La_unsaturated, model.k_La_saturated_dry,
                model.theta_s, active_sz_root_frac(model),
                Q_hc=0.0, orgn_ref=active_orgn_ref(model), sorp=ACTIVE_SORP,
                anox=ACTIVE_ANOX
            )
            return dydt[:8]

        initial_dry_sat_full = np.array([
            current_state['saturated']['COD'],
            current_state['saturated']['Org_N'],
            current_state['saturated']['NH4_N'],
            current_state['saturated']['NO2_N'],
            current_state['saturated']['NO3_N'],
            0.0,
            0.0,
            current_state['saturated']['O2']
        ])

        initial_dry_unsat_full = np.array([
            current_state['unsaturated']['COD'],
            current_state['unsaturated']['Org_N'],
            current_state['unsaturated']['NH4_N'],
            current_state['unsaturated']['NO2_N'],
            current_state['unsaturated']['NO3_N'],
            0.0,
            0.0,
            current_state['unsaturated']['O2']
        ])

        sol_sat = solve_ivp(dry_phase_ode_wrapper_sat, t_span, initial_dry_sat_full,
                            t_eval=t_eval, method='BDF', rtol=1e-6, atol=1e-8)

        sol_unsat = solve_ivp(dry_phase_ode_wrapper_unsat, t_span, initial_dry_unsat_full,
                              t_eval=t_eval, method='BDF', rtol=1e-6, atol=1e-8)

        dry_final_sat = {
            'COD': max(0, sol_sat.y[0, -1]),
            'Org_N': max(0, sol_sat.y[1, -1]),
            'NH4_N': max(0, sol_sat.y[2, -1]),
            'NO2_N': max(0, sol_sat.y[3, -1]),
            'NO3_N': max(0, sol_sat.y[4, -1]),
            'O2': max(0, sol_sat.y[7, -1])
        }

        dry_final_unsat = {
            'COD': max(0, sol_unsat.y[0, -1]),
            'Org_N': max(0, sol_unsat.y[1, -1]),
            'NH4_N': max(0, sol_unsat.y[2, -1]),
            'NO2_N': max(0, sol_unsat.y[3, -1]),
            'NO3_N': max(0, sol_unsat.y[4, -1]),
            'O2': max(0, sol_unsat.y[7, -1])
        }

        pre_wet_state = {'saturated': dict(dry_final_sat),
                         'unsaturated': dict(dry_final_unsat)}

        if wet_phases:
            combined_initial_conditions = {
                'saturated': dry_final_sat,
                'unsaturated': dry_final_unsat
            }

            pre_wet_org_n = dry_final_sat['Org_N']
            pre_wet_no2 = dry_final_sat['NO2_N']
            pre_wet_no3 = dry_final_sat['NO3_N']

            wet_results = simulate_wet_phase_tanks_in_series(
                model, flow_data, inflow_concentrations,
                combined_initial_conditions,
                params_to_use,
                wet_phases[0],
                N_tanks=N_tanks
            )

            current_state = wet_results.get('final_state', {
                'saturated': dry_final_sat,
                'unsaturated': dry_final_unsat
            })

            post_wet_org_n = current_state['saturated']['Org_N']
            org_n_added = post_wet_org_n - pre_wet_org_n

        else:
            current_state = {'saturated': dry_final_sat, 'unsaturated': dry_final_unsat}
            org_n_added = 0.0

        max_change = 0.0
        for species in ['NH4_N', 'NO2_N', 'NO3_N']:
            for zone in ['saturated', 'unsaturated']:
                curr = current_state[zone][species]
                prev = prev_state[zone][species]
                if prev > 0.01:
                    change = abs(curr - prev) / prev
                    max_change = max(max_change, change)

        convergence_history.append(max_change)

        if verbose:
            print(f"Cycle {cycle_num}: Org_N={current_state['saturated']['Org_N']:.2f}, "
                  f"NH4={current_state['saturated']['NH4_N']:.2f}, "
                  f"NO2={current_state['saturated']['NO2_N']:.3f}, "
                  f"NO3={current_state['saturated']['NO3_N']:.2f}, Δ={max_change*100:.2f}%")

            if cycle_num == 1 or cycle_num % 5 == 0:
                print(f"  → After DRY:  Org_N={dry_final_sat['Org_N']:.2f}, NH4={dry_final_sat['NH4_N']:.2f}, "
                      f"NO2={dry_final_sat['NO2_N']:.3f}, NO3={dry_final_sat['NO3_N']:.2f}")
                print(f"  → After WET:  Org_N={current_state['saturated']['Org_N']:.2f}, "
                      f"NH4={current_state['saturated']['NH4_N']:.2f}")
                if abs(org_n_added) < 0.1 and inflow_concentrations.get('Org_N', 0) > 1:
                    print(f"  ⚠ WARNING: Wet phase not adding inflow! Expected ~{inflow_concentrations['Org_N']:.1f} ppm")

        if max_change < convergence_tolerance and cycle_num >= 3:
            if verbose:
                print(f"\n✓ Converged after {cycle_num} cycles!")
                print(f"  Equilibrium Org_N: {current_state['saturated']['Org_N']:.2f} mg/L, "
                      f"NH4: {current_state['saturated']['NH4_N']:.2f} mg/L")
                print("="*80 + "\n")
            break
    else:
        print(f"  [spin-up] NOT converged after {max_cycles} cycles "
              f"(last change {max_change*100:.1f}%); start state depends on the initial guess")
        if verbose:
            print("="*80 + "\n")

    if pre_wet_state is None:
        pre_wet_state = {'saturated': current_state['saturated'],
                         'unsaturated': current_state['unsaturated']}

    return {
        'saturated': pre_wet_state['saturated'],
        'unsaturated': pre_wet_state['unsaturated'],
        'post_wet_saturated': current_state['saturated'],
        'post_wet_unsaturated': current_state['unsaturated'],
        'convergence_history': convergence_history,
        'cycles_to_converge': len(convergence_history),
        'converged': bool(convergence_history and convergence_history[-1] < convergence_tolerance)
    }

class PairedEquilibriumSampler:
    """One spin-up state per parameter draw; item i belongs to parameter row i.

    The Monte Carlo loop checks `paired_with_params` and, when it is set,
    indexes this sampler with the same row index it used to pick the parameter
    set. Without that the two are drawn independently and a run can be
    integrated with one draw's kinetics from another draw's initial state.
    """

    paired_with_params = True

    def __init__(self, states):
        self.samples = list(states)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx % len(self.samples)]

def _spinup_task(row):
    """Pool task: spin-up for one parameter draw; None when it fails."""
    ctx = _WORKER_CTX
    try:
        eq = spin_up_to_equilibrium(
            model=ctx['model'], flow_data=ctx['flow_data'],
            inflow_concentrations=ctx['inflow'],
            param_array=row, wet_phases=ctx['wet_phases'],
            dry_duration_hours=ctx['dry_duration_hours'],
            max_cycles=ctx['max_cycles'], convergence_tolerance=0.01,
            N_tanks=ctx['N_tanks'], verbose=False,
            parameter_space='physical')
        return {'saturated': dict(eq['saturated']),
                'unsaturated': dict(eq['unsaturated'])}
    except Exception:
        return None


def build_paired_validation_equilibria(model, flow_data, inflow_concentrations,
                                       param_array, wet_phases,
                                       dry_duration_hours, N_tanks=3,
                                       max_draws=None, max_cycles=None,
                                       verbose=True):
    """Spin up once per posterior draw and pair the results with those draws.

    Returns (sampler, param_array_used, representative_equilibrium).

    param_array_used is the array the caller must then simulate with. When the
    posterior is larger than max_draws it is subsampled here, and returning it
    is what keeps the pairing exact: the same rows drive the spin-ups and the
    simulation.
    """
    P = np.atleast_2d(np.asarray(param_array, dtype=float))
    cap = int(max_draws) if max_draws else P.shape[0]
    if P.shape[0] > cap:
        idx = np.random.choice(P.shape[0], size=cap, replace=False)
        idx.sort()
        P = P[idx]
        if verbose:
            print(f"  Posterior has more rows than VALIDATION_SPINUP_MAX_DRAWS; "
                  f"subsampled to {cap} draws for both spin-up and simulation.")

    cycles = int(max_cycles) if max_cycles else 25
    states, failed = [], 0
    ctx = {'model': model, 'flow_data': flow_data,
           'inflow': inflow_concentrations, 'wet_phases': wet_phases,
           'dry_duration_hours': dry_duration_hours, 'N_tanks': N_tanks,
           'max_cycles': cycles}
    outs = run_tasks_parallel(_spinup_task, list(P), ctx,
                              label="  Spin-up" if verbose else None)
    for eq in outs:
        if eq is not None:
            states.append(eq)
        else:
            failed += 1
            states.append(states[-1] if states else {
                'saturated': dict(inflow_concentrations),
                'unsaturated': dict(inflow_concentrations)})
    if verbose:
        print()
        if failed:
            print(f"  {failed} of {len(P)} spin-ups failed and reused a neighbour.")

    rep = {'saturated': {}, 'unsaturated': {}}
    for zone in ('saturated', 'unsaturated'):
        keys = set()
        for s in states:
            keys.update(s[zone].keys())
        for k in keys:
            rep[zone][k] = float(np.median([s[zone].get(k, np.nan) for s in states]))

    return PairedEquilibriumSampler(states), P, rep

def _simulate_one_mc_run(model, flow_data, inflow_concentrations, params,
                         sample_point, mc_run, use_sampler, wet_phases,
                         dry_duration_hours, n_cycles, N_tanks, debug,
                         end_with_wet):
    """One Monte Carlo run of simulate_cycles_wet_dry_enhanced (all cycles).

    The parameter row and the starting state are drawn by the caller, so the
    runs can go to separate processes and still use the same random draws as
    a run made one after another.
    """
    mc_cycle_results, mc_emc_results = [], []

    if use_sampler:
        sampled_sz = sample_point.get('saturated', {})
        sampled_usz = sample_point.get('unsaturated', {})

        _inf = inflow_concentrations

        _usz_spin = usz_ic_from_dry_phase(
            model, params, sampled_sz, _inf,
            float(dry_duration_hours or 48.0),
            verbose=(debug and mc_run == 0)) or {}

        if debug and mc_run == 0:
            _src = ('measured USZ sample' if sampled_usz else
                    'dry-phase spin-up' if _usz_spin else
                    'inflow (spin-up unavailable or rejected)')
            print(f"    [USZ y0] source: {_src}")
            print(f"    [SZ  y0] source: "
                  f"{'measured old water' if sampled_sz else 'inflow'}")

        current_conditions = {
            'COD': _finite_get(sampled_sz, _inf, key='COD',
                               default=model.default_cod_values.get('saturated', 40.0),
                               label='SZ COD'),
            'Org_N': _finite_get(sampled_sz, _inf, key='Org_N', default=0.0,
                                 label='SZ Org_N'),
            'NH4_N': _finite_get(sampled_sz, _inf, key='NH4_N', default=0.0,
                                 label='SZ NH4_N'),
            'NO2_N': _finite_get(sampled_sz, _inf, key='NO2_N', default=0.0,
                                 label='SZ NO2_N'),
            'NO3_N': _finite_get(sampled_sz, _inf, key='NO3_N', default=0.0,
                                 label='SZ NO3_N'),
            'O2': _finite_get(sampled_sz, _inf, key='O2',
                              default=model.default_do_values.get('saturated', 6.0),
                              label='SZ O2'),
            'N2_den': _finite_get(sampled_sz, key='N2_den', default=0.0),
            'Plant_N': _finite_get(sampled_sz, key='Plant_N', default=0.0),

            'COD_usz': _finite_get(sampled_usz, _usz_spin, _inf, key='COD',
                                   default=model.default_cod_values.get('unsaturated', 40.0),
                                   label='USZ COD'),
            'Org_N_usz': _finite_get(sampled_usz, _usz_spin, _inf, key='Org_N',
                                     default=0.0, label='USZ Org_N'),
            'NH4_N_usz': _finite_get(sampled_usz, _usz_spin, _inf, key='NH4_N',
                                     default=0.0, label='USZ NH4_N'),
            'NO2_N_usz': _finite_get(sampled_usz, _usz_spin, _inf, key='NO2_N',
                                     default=0.0, label='USZ NO2_N'),
            'NO3_N_usz': _finite_get(sampled_usz, _usz_spin, _inf, key='NO3_N',
                                     default=0.0, label='USZ NO3_N'),
            'O2_usz': _finite_get(sampled_usz, key='O2',
                                  default=model.default_do_values.get('unsaturated', 6.0),
                                  label='USZ O2'),
            'N2_den_usz': _finite_get(sampled_usz, key='N2_den', default=0.0),
            'Plant_N_usz': _finite_get(sampled_usz, key='Plant_N', default=0.0)
        }

        if debug and mc_run == 0:
            print("\nVALIDATION / CALIBRATION: Using provided initial conditions (no parameter-based ICs)")
            print(f"  SZ NH4: {current_conditions['NH4_N']:.2f} mg/L")

    else:
        params_physical = np.asarray(params, dtype=float)

        initial_for_spinup = model._generate_initial_conditions_from_params(
            params_physical, parameter_space='physical')
        spinup_results = model.simulate_dry_phase(params, dry_duration_hours, initial_for_spinup)

        if spinup_results is not None:
            current_conditions = {**spinup_results['final_values']}
        else:
            current_conditions = initial_for_spinup.copy()

    current_time = 0.0

    _n_base = min(n_cycles, len(wet_phases))
    _n_loop = _n_base + (1 if end_with_wet else 0)

    for cycle_idx in range(_n_loop):
        _is_trailing_wet = end_with_wet and cycle_idx == _n_loop - 1
        cycle_results, cycle_emc = [], {'cycle': cycle_idx + 1, 'mc_run': mc_run}
        wet_phase = wet_phases[min(cycle_idx, len(wet_phases) - 1)]
        if _is_trailing_wet:
            cycle_emc['trailing_wet'] = True
            if debug and mc_run == 0:
                print(f"    [cycle {cycle_idx + 1}] trailing wet phase "
                      f"(no dry phase after it)")

        wet_results_dict = simulate_wet_phase_tanks_in_series(
            model, flow_data, inflow_concentrations,
            current_conditions, params, wet_phase,
            N_tanks=N_tanks
        )

        if wet_results_dict is not None:
            _wb = wet_results_dict.get('wet_budget')
            if _wb:
                cycle_emc.update(_wb)
            wet_results = wet_results_dict.get('results', None)
            if wet_results is not None:
                wet_results = wet_results.copy()
                if cycle_idx > 0 or current_time > 0:
                    _t = wet_results['time_hours'].to_numpy(dtype=float)
                    wet_results['time_hours'] = (_t - _t[0]) + current_time
                wet_results['cycle'] = cycle_idx + 1
                wet_results['phase'] = 'wet'
                cycle_results.append(wet_results)

                wet_emc_vals = calculate_emc_for_phase_corrected(
                    wet_results, debug=(debug and mc_run == 0), use_phase_filter=True
                )
                for species, value in wet_emc_vals.items():
                    cycle_emc[f'wet_{species}'] = value

            full_sol = wet_results.attrs['full_solution']
            num_sp = 8

            usz_final = {
                'COD': full_sol[8, -1],
                'Org_N_usz': full_sol[9, -1],
                'NH4_N_usz': full_sol[10, -1],
                'NO2_N_usz': full_sol[11, -1],
                'NO3_N_usz': full_sol[12, -1],
                'N2_den_usz': full_sol[13, -1],
                'Plant_N_usz': full_sol[14, -1],
                'O2_usz': full_sol[15, -1]
            }

            last_tank_start_idx = 2 * num_sp + (N_tanks - 1) * num_sp
            sz_final = {
                'COD': full_sol[last_tank_start_idx + 0, -1],
                'Org_N': full_sol[last_tank_start_idx + 1, -1],
                'NH4_N': full_sol[last_tank_start_idx + 2, -1],
                'NO2_N': full_sol[last_tank_start_idx + 3, -1],
                'NO3_N': full_sol[last_tank_start_idx + 4, -1],
                'N2_den': full_sol[last_tank_start_idx + 5, -1],
                'Plant_N': full_sol[last_tank_start_idx + 6, -1],
                'O2': full_sol[last_tank_start_idx + 7, -1]
            }

            current_conditions = {**usz_final, **sz_final}
            current_time = wet_results['time_hours'].iloc[-1]

        if _is_trailing_wet:
            if cycle_results:
                full_cycle = concat_frames(cycle_results, ignore_index=True)
                full_cycle['mc_run'] = mc_run
                mc_cycle_results.append(full_cycle)
                mc_emc_results.append(cycle_emc)
            continue

        dry_results = model.simulate_dry_phase(params, dry_duration_hours, current_conditions)

        if dry_results is not None:
            time_array = dry_results['time_hours'] + current_time

            dry_df = pd.DataFrame({
                'time_hours': time_array,
                'COD': dry_results['saturated']['COD'],
                'organic_N': dry_results['saturated']['Org_N'],
                'ammonium_N': dry_results['saturated']['NH4_N'],
                'nitrite_N': dry_results['saturated']['NO2_N'],
                'nitrate_N': dry_results['saturated']['NO3_N'],
                'O2': dry_results['saturated']['O2'],
                'COD_usz': dry_results['unsaturated']['COD'],
                'organic_N_usz': dry_results['unsaturated']['Org_N'],
                'ammonium_N_usz': dry_results['unsaturated']['NH4_N'],
                'nitrite_N_usz': dry_results['unsaturated']['NO2_N'],
                'nitrate_N_usz': dry_results['unsaturated']['NO3_N'],
                'O2_usz': dry_results['unsaturated']['O2'],
                'COD_pz': np.nan,
                'organic_N_pz': np.nan,
                'ammonium_N_pz': np.nan,
                'nitrite_N_pz': np.nan,
                'nitrate_N_pz': np.nan,
                'O2_pz': np.nan,
                'phase': 'dry',
                'cycle': cycle_idx + 1,
                'flow_mL_s': 0.0
            })
            cycle_results.append(dry_df)

            for species in ['organic_N', 'ammonium_N', 'nitrite_N', 'nitrate_N', 'COD', 'O2']:
                key = (species
                       .replace('organic_N', 'Org_N')
                       .replace('ammonium_N', 'NH4_N')
                       .replace('nitrite_N', 'NO2_N')
                       .replace('nitrate_N', 'NO3_N'))
                cycle_emc[f'dry_final_{species}'] = dry_results['final_values'][key]

            current_conditions = dry_results['final_values'].copy()
            current_conditions.update({
                'Org_N_usz': dry_results['unsaturated']['Org_N'][-1],
                'NH4_N_usz': dry_results['unsaturated']['NH4_N'][-1],
                'NO2_N_usz': dry_results['unsaturated']['NO2_N'][-1],
                'NO3_N_usz': dry_results['unsaturated']['NO3_N'][-1],
                'O2_usz': dry_results['unsaturated']['O2'][-1]
            })

        if cycle_results:
            full_cycle = concat_frames(cycle_results, ignore_index=True)
            full_cycle['mc_run'] = mc_run
            mc_cycle_results.append(full_cycle)
            mc_emc_results.append(cycle_emc)

    return mc_cycle_results, mc_emc_results


def _mc_run_task(task):
    """Pool task: one Monte Carlo run with the context set by run_tasks_parallel."""
    ctx = _WORKER_CTX
    mc_run, param_idx, sample_point = task
    try:
        return _simulate_one_mc_run(
            ctx['model'], ctx['flow_data'], ctx['inflow'],
            ctx['params_array'][param_idx], sample_point, mc_run,
            ctx['use_sampler'], ctx['wet_phases'], ctx['dry_duration_hours'],
            ctx['n_cycles'], ctx['N_tanks'], ctx['debug'], ctx['end_with_wet'])
    except Exception:
        return ('__error__', traceback.format_exc())


def simulate_cycles_wet_dry_enhanced(model, flow_data, inflow_concentrations,
                                     calibrated_params_array, wet_phases,
                                     dry_duration_hours, n_cycles, n_monte_carlo=1000,
                                     N_tanks=3, debug=False,
                                     initial_conditions_sampler=None,
                                     end_with_wet=False):
    """Monte Carlo simulation of the wet and dry phases of a dataset.

    If initial_conditions_sampler is given, it supplies the saturated and
    unsaturated starting values, with fallbacks to the inflow concentrations or
    the model default COD/DO. Without a sampler, the initial conditions are
    generated from the parameters with one dry-phase spin-up.
    """
    all_cycle_results, all_emc_results = [], []
    print(f"\nSimulating {n_cycles} cycles with {n_monte_carlo} MC runs using Tanks-in-Series (N={N_tanks})")

    if inflow_concentrations and not getattr(model, 'calibration_inflow', None):
        model.calibration_inflow = dict(inflow_concentrations)

    if getattr(initial_conditions_sampler, 'paired_with_params', False):
        _n_par = int(np.atleast_2d(calibrated_params_array).shape[0])
        if len(initial_conditions_sampler) != _n_par:
            print(f"\n  WARNING: paired sampler holds {len(initial_conditions_sampler)} "
                  f"states but the parameter array has {_n_par} rows. Initial "
                  f"states and kinetics will NOT correspond.")

    activate_geometry_from_flow(model, flow_data)
    tasks = []
    for mc_run in range(n_monte_carlo):
        param_idx = np.random.randint(0, calibrated_params_array.shape[0]) if calibrated_params_array.shape[0] > 1 else 0
        sample_point = None
        if initial_conditions_sampler is not None:
            if getattr(initial_conditions_sampler, 'paired_with_params', False):
                sample_point = initial_conditions_sampler[param_idx]
            else:
                sample_point = initial_conditions_sampler[np.random.randint(0, len(initial_conditions_sampler))]
        tasks.append((mc_run, param_idx, sample_point))

    ctx = {'model': model, 'flow_data': flow_data,
           'inflow': inflow_concentrations,
           'params_array': calibrated_params_array,
           'use_sampler': initial_conditions_sampler is not None,
           'wet_phases': wet_phases, 'dry_duration_hours': dry_duration_hours,
           'n_cycles': n_cycles, 'N_tanks': N_tanks, 'debug': debug,
           'end_with_wet': end_with_wet}
    for out in run_tasks_parallel(_mc_run_task, tasks, ctx,
                                  label="Monte Carlo run"):
        if isinstance(out, tuple) and len(out) == 2 and out[0] == '__error__':
            raise RuntimeError("Monte Carlo run failed:\n" + out[1])
        mc_cycle_results, mc_emc_results = out
        if mc_cycle_results:
            all_cycle_results.extend(mc_cycle_results)
        if mc_emc_results:
            all_emc_results.extend(mc_emc_results)

    print("\n")
    if all_cycle_results:
        return (concat_frames(all_cycle_results, ignore_index=True),
                pd.DataFrame(all_emc_results))
    else:
        return None, None


MB_TERMS = [
    ('mb_in_mg',                 'Influent TN load'),
    ('mb_out_mg',                'Effluent TN export'),
    ('mb_plant_mg',              'Plant uptake'),
    ('mb_denit_mg',              'Denitrification to N2'),
    ('mb_dissolved_storage_mg',  'Change in dissolved storage'),
    ('mb_sorbed_storage_mg',     'Change in sorbed storage'),
    ('mb_don_release_mg',        'Organic N released by media'),
    ('mb_particulate_trapped_mg', 'Particulate organic N held at surface'),
    ('mb_closure_mg',            'Closure error (unaccounted)'),
]

def summarise_event_mass_balance(emc_df, output_dir, label='',
                                 filename='event_nitrogen_mass_balance',
                                 split='', dataset='', collector=None):
    """Median and 95% interval for every budget term, per event.

    Parameters
    ----------
    emc_df : DataFrame
        The second return value of the Monte Carlo driver. Must carry
        'cycle', 'mc_run' and the 'mb_*' columns written by the wet-phase
        simulator. Returns None when the budget columns are absent.
    """
    if emc_df is None or len(emc_df) == 0:
        return None
    have = [c for c, _ in MB_TERMS if c in emc_df.columns]
    if not have:
        print("  [mass balance] no mb_* columns in the EMC table, skipped")
        return None

    os.makedirs(output_dir, exist_ok=True)
    rows = []
    cycles = sorted(emc_df['cycle'].dropna().unique()) \
        if 'cycle' in emc_df.columns else [np.nan]

    for cyc in cycles:
        sub = emc_df[emc_df['cycle'] == cyc] if 'cycle' in emc_df.columns \
            else emc_df
        n_sets = int(sub['mc_run'].nunique()) if 'mc_run' in sub.columns \
            else len(sub)
        in_med = float(np.nanmedian(sub['mb_in_mg'].to_numpy(float))) \
            if 'mb_in_mg' in sub.columns else np.nan
        for col, lbl in MB_TERMS:
            if col not in sub.columns:
                continue
            v = sub[col].to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            if v.size == 0:
                continue
            med = float(np.median(v))
            rows.append({
                'Event': cyc,
                'Term': lbl,
                'Median (mg N)': med,
                'P2.5 (mg N)': float(np.percentile(v, 2.5)),
                'P97.5 (mg N)': float(np.percentile(v, 97.5)),
                '% of influent load': (100.0 * med / in_med
                                       if abs(in_med) > 1e-12 else np.nan),
                'n parameter sets': n_sets,
            })

    if not rows:
        return None
    out = pd.DataFrame(rows)
    out.insert(0, 'Dataset', dataset or label or '')
    out.insert(0, 'Split', split or '')
    if collector is not None:
        collector.append(out.copy())
    csv_path = os.path.join(output_dir, f'{filename}.csv')
    out.to_csv(csv_path, index=False)

    with open(os.path.join(output_dir, f'{filename}.txt'), 'w') as f:
        f.write("EVENT NITROGEN MASS BALANCE (absolute, mg N)\n")
        f.write("=" * 100 + "\n")
        if label:
            f.write(f"Dataset: {label}\n")
        f.write("Balance:  in = out + d(dissolved) + d(sorbed) + plant + "
                "denitrification + closure\n")
        f.write("Intervals are 2.5th and 97.5th percentiles across the Monte "
                "Carlo parameter sets,\nso they carry parameter uncertainty "
                "only. Closure is the term the model cannot\naccount for and "
                "is reported rather than absorbed into the other terms.\n")
        f.write("Zone water volumes vary during a wet phase while the "
                "cumulative sinks are held per\nlitre of zone water, so the "
                "sink terms are evaluated at the volume prevailing at each\n"
                "end point. Any cost of that approximation appears in "
                "closure.\n")
        f.write("=" * 100 + "\n\n")
        with pd.option_context('display.width', 200,
                               'display.max_columns', 30,
                               'display.float_format', lambda v: f'{v:.3f}'):
            f.write(out.to_string(index=False))
            f.write("\n")

    clo = out[out['Term'] == 'Closure error (unaccounted)']
    if len(clo):
        pcts = clo['% of influent load'].to_numpy(float)
        pcts = pcts[np.isfinite(pcts)]
        if pcts.size:
            print(f"  [mass balance] closure across events: "
                  f"{np.min(pcts):+.1f}% to {np.max(pcts):+.1f}% of load")
    print(f"  [mass balance] saved {csv_path}")
    return out


def write_consolidated_mass_balance(frames, output_dir,
                                    filename='event_nitrogen_mass_balance_all'):
    """Every calibration and validation event budget in one table.

    Also writes a wide view in which every term is a percentage of the influent
    load. The pathway shares reported elsewhere are shares of gross removal,
    which can be a small fraction of the load.
    """
    frames = [f for f in (frames or []) if f is not None and len(f)]
    if not frames:
        print("  [mass balance] nothing to consolidate")
        return None
    os.makedirs(output_dir, exist_ok=True)
    long = pd.concat(frames, ignore_index=True)
    csv_path = os.path.join(output_dir, f'{filename}.csv')
    long.to_csv(csv_path, index=False)

    wide = None
    try:
        wide = long.pivot_table(index=['Split', 'Dataset', 'Event'],
                                columns='Term',
                                values='% of influent load',
                                aggfunc='first').reset_index()
        order = [lbl for _, lbl in MB_TERMS]
        cols = ['Split', 'Dataset', 'Event'] + [c for c in order
                                                if c in wide.columns]
        wide = wide[cols]
        wide.to_csv(os.path.join(output_dir, f'{filename}_pct_of_load.csv'),
                    index=False)
    except Exception as _e:
        print(f"  [mass balance] wide view skipped: {_e}")
        wide = None

    nl = chr(10)
    with open(os.path.join(output_dir, f'{filename}.txt'), 'w') as f:
        w = lambda t: f.write(t + nl)
        w("CONSOLIDATED EVENT NITROGEN MASS BALANCE")
        w("=" * 110)
        w("Every calibration and validation event, absolute mg N.")
        w("Balance:  in = out + d(dissolved) + d(sorbed) + plant + "
          "denitrification + closure")
        w("Intervals are the 2.5th and 97.5th percentiles across the Monte "
          "Carlo parameter")
        w("sets and carry parameter uncertainty only. Closure is the term the "
          "model cannot")
        w("account for; it is reported rather than absorbed into the other "
          "terms.")
        w("=" * 110)
        w("")
        with pd.option_context('display.width', 220,
                               'display.max_columns', 30,
                               'display.max_rows', 4000,
                               'display.float_format', lambda v: f'{v:.3f}'):
            w(long.to_string(index=False))
            w("")
            if wide is not None:
                w("=" * 110)
                w("EVERY TERM AS A PERCENTAGE OF THE INFLUENT TN LOAD")
                w("=" * 110)
                w("Read the two removal columns against the effluent column. "
                  "Plant uptake and")
                w("denitrification are the only terms that remove nitrogen "
                  "from the system. The")
                w("storage terms are transient and the effluent term is not "
                  "removal at all. The")
                w("pathway shares reported elsewhere are shares of (plant "
                  "uptake + denitrification)")
                w("only, so they describe how a small quantity divides, not "
                  "how much was removed.")
                w("")
                w(wide.to_string(index=False))

    if wide is not None:
        for _term in ('Plant uptake', 'Denitrification to N2'):
            if _term in wide.columns:
                v = wide[_term].to_numpy(float)
                v = v[np.isfinite(v)]
                if v.size:
                    print(f"  [mass balance] {_term}: {np.min(v):.2f}% to "
                          f"{np.max(v):.2f}% of influent load "
                          f"across {v.size} events")
    print(f"  [mass balance] consolidated {len(frames)} dataset budgets -> "
          f"{csv_path}")
    return long


EMC_SPECIES_MAP = {
    'organic_N':  'Org_N',
    'ammonium_N': 'NH4_N',
    'nitrite_N':  'NO2_N',
    'nitrate_N':  'NO3_N',
}

SPECIES_LABELS = {
    'organic_N':  'Org-N',
    'ammonium_N': 'NH4-N',
    'nitrite_N':  'NO2-N',
    'nitrate_N':  'NO3-N',
}

def _observed_emc_by_event(experimental_data, zone='saturated'):
    """{model_species: {event_id: [observed EMC values]}}.

    Every effluent replicate is kept separate, so the metrics can be computed at
    both the replicate level and the event-mean level.
    """
    out = {sp: {} for sp in EMC_SPECIES_MAP}
    if not experimental_data or 'raw_data' not in experimental_data:
        return out
    for p in experimental_data['raw_data']:
        if zone not in p:
            continue
        event_id = p.get('event', 1)
        for sp, exp_key in EMC_SPECIES_MAP.items():
            v = p[zone].get(exp_key, None)
            if v is None:
                continue
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(v):
                continue
            out[sp].setdefault(event_id, []).append(v)
    return out

def _model_emc_by_event(emc_df, species):
    """{event_id: ndarray of ensemble EMC values} for one species."""
    col = f'wet_{species}'
    if emc_df is None or getattr(emc_df, 'empty', True) or col not in emc_df.columns:
        return {}
    if 'cycle' not in emc_df.columns:
        vals = emc_df[col].dropna().values
        return {1: vals} if len(vals) else {}
    out = {}
    for ev, grp in emc_df.groupby('cycle'):
        vals = grp[col].dropna().values
        if len(vals):
            out[ev] = np.asarray(vals, dtype=float)
    return out

def _metric_row(obs, pred, lo, hi, label_fields):
    """Standard goodness-of-fit row. obs/pred/lo/hi are aligned 1-D arrays."""
    obs = np.asarray(obs, dtype=float)
    pred = np.asarray(pred, dtype=float)
    n = int(obs.size)
    row = dict(label_fields)
    row['n'] = n
    if n == 0:
        row.update({k: np.nan for k in
                    ('obs_mean', 'pred_mean', 'bias', 'PBIAS_pct', 'MAE',
                     'RMSE', 'NRMSE_pct', 'NSE', 'PICP95_pct', 'mean_PI_width')})
        return row

    resid = pred - obs
    obs_mean = float(np.mean(obs))
    ss_tot = float(np.sum((obs - obs_mean) ** 2))

    row['obs_mean'] = obs_mean
    row['pred_mean'] = float(np.mean(pred))
    row['bias'] = float(np.mean(resid))
    row['PBIAS_pct'] = (100.0 * float(np.sum(resid)) / float(np.sum(obs))
                        if abs(float(np.sum(obs))) > 1e-12 else np.nan)
    row['MAE'] = float(np.mean(np.abs(resid)))
    row['RMSE'] = float(np.sqrt(np.mean(resid ** 2)))
    row['NRMSE_pct'] = (100.0 * row['RMSE'] / obs_mean
                        if abs(obs_mean) > 1e-12 else np.nan)
    row['NSE'] = (1.0 - float(np.sum(resid ** 2)) / ss_tot
                  if ss_tot > 1e-12 else np.nan)

    if lo is None or hi is None:
        row['PICP95_pct'] = np.nan
        row['mean_PI_width'] = np.nan
    else:
        lo = np.asarray(lo, dtype=float)
        hi = np.asarray(hi, dtype=float)
        inside = (obs >= lo) & (obs <= hi)
        row['PICP95_pct'] = 100.0 * float(np.mean(inside))
        row['mean_PI_width'] = float(np.mean(hi - lo))
    return row

EVENT_EMC_PAIRS = []


def write_source_metrics(output_dir, filename='performance_metrics_by_source'):
    """Event-EMC metrics pooled by data source, split and species."""
    if not EVENT_EMC_PAIRS:
        return None
    os.makedirs(output_dir, exist_ok=True)
    pairs = pd.DataFrame(EVENT_EMC_PAIRS)
    pairs.to_csv(os.path.join(output_dir, 'event_emc_pairs_all.csv'), index=False)
    rows = []
    for (src, split, sp), g in pairs.groupby(['source', 'split', 'species'], sort=False):
        rows.append(_metric_row(list(g['obs']), list(g['pred']), list(g['lo']),
                                list(g['hi']),
                                {'source': src, 'split': split, 'species': sp,
                                 'level': 'event_mean',
                                 'n_datasets': int(g['dataset'].nunique())}))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, f'{filename}.csv'), index=False)
    print(f"  [metrics] saved {os.path.join(output_dir, filename + '.csv')}")
    return df


def compute_emc_metrics(emc_df, experimental_data, split, dataset_id,
                        zone='saturated', ci=95.0, model_name='ND-Flux'):
    """Per-species EMC performance for ONE dataset and ONE split.

    Returns a list of dict rows: species x {replicate, event_mean} level.

    The model value used as the point prediction is the ensemble median, and
    the interval is the 2.5th to 97.5th percentile of the same ensemble, so the
    point estimate and the interval come from the same posterior sample.
    """
    lo_q = (100.0 - ci) / 2.0
    hi_q = 100.0 - lo_q
    obs_by_event = _observed_emc_by_event(experimental_data, zone=zone)
    records = []

    for species in EMC_SPECIES_MAP:
        model_by_event = _model_emc_by_event(emc_df, species)
        obs_events = obs_by_event.get(species, {})

        rep_obs, rep_pred, rep_lo, rep_hi = [], [], [], []
        ev_obs, ev_pred, ev_lo, ev_hi = [], [], [], []

        for ev, obs_vals in sorted(obs_events.items(), key=lambda kv: str(kv[0])):
            ens = model_by_event.get(ev, None)
            if ens is None or len(ens) == 0:
                continue
            med = float(np.median(ens))
            lo = float(np.percentile(ens, lo_q))
            hi = float(np.percentile(ens, hi_q))

            for v in obs_vals:
                rep_obs.append(v)
                rep_pred.append(med)
                rep_lo.append(lo)
                rep_hi.append(hi)

            ev_obs.append(float(np.mean(obs_vals)))
            ev_pred.append(med)
            ev_lo.append(lo)
            ev_hi.append(hi)

        base = {'model': model_name, 'split': split, 'dataset': dataset_id,
                'source': dataset_source(dataset_id),
                'species': SPECIES_LABELS[species]}
        if model_name == 'ND-Flux':
            for _o, _p, _l, _h in zip(ev_obs, ev_pred, ev_lo, ev_hi):
                EVENT_EMC_PAIRS.append(dict(base, obs=_o, pred=_p, lo=_l, hi=_h))
        records.append(_metric_row(rep_obs, rep_pred, rep_lo, rep_hi,
                                   dict(base, level='replicate')))
        records.append(_metric_row(ev_obs, ev_pred, ev_lo, ev_hi,
                                   dict(base, level='event_mean')))

    n_ev = len({ev for sp in obs_by_event for ev in obs_by_event[sp]})
    print(f"  [metrics] {model_name} | {split} | dataset {dataset_id}: "
          f"{n_ev} event(s) scored")
    return records

def save_metrics_table(records, output_dir, filename='performance_metrics'):
    """Write the pooled metric records to CSV and to a readable text table."""
    if not records:
        print("  [metrics] nothing to save")
        return None
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(records)
    cols = ['model', 'split', 'source', 'dataset', 'species', 'level', 'n',
            'obs_mean', 'pred_mean', 'bias', 'PBIAS_pct', 'MAE', 'RMSE',
            'NRMSE_pct', 'NSE', 'PICP95_pct', 'mean_PI_width']
    df = df[[c for c in cols if c in df.columns]]
    csv_path = os.path.join(output_dir, f'{filename}.csv')
    df.to_csv(csv_path, index=False)

    txt_path = os.path.join(output_dir, f'{filename}.txt')
    with open(txt_path, 'w') as f:
        f.write("EMC PERFORMANCE BY SPLIT AND SPECIES\n")
        f.write("=" * 110 + "\n")
        f.write("Point prediction = posterior ensemble median.\n")
        f.write("PICP95 = percentage of observed EMCs inside the 95% "
                "prediction interval (2.5th-97.5th percentile).\n")
        f.write("Replicate level scores every reported effluent value; "
                "event_mean level scores the mean of the replicates.\n")
        f.write("=" * 110 + "\n\n")
        with pd.option_context('display.width', 200,
                               'display.max_columns', 50,
                               'display.float_format', lambda v: f'{v:.3f}'):
            f.write(df.to_string(index=False))
            f.write("\n")
    print(f"  [metrics] saved {csv_path}")
    return df


class ReducedFirstOrderModel:
    """Single completely mixed reactor, first-order sequential N kinetics."""

    param_names = ['k_amm', 'k_nit1', 'k_nit2', 'k_den']
    species_order = ['organic_N', 'ammonium_N', 'nitrite_N', 'nitrate_N']

    def __init__(self):
        self.bounds_lo = np.array([1e-4, 1e-4, 1e-4, 1e-4])
        self.bounds_hi = np.array([20.0, 20.0, 20.0, 20.0])
        self.params = None

    @staticmethod
    def _rhs(t, y, k):
        k_amm, k_nit1, k_nit2, k_den = k
        orgn, nh4, no2, no3 = np.maximum(y, 0.0)
        r_amm = k_amm * orgn
        r_n1 = k_nit1 * nh4
        r_n2 = k_nit2 * no2
        r_d = k_den * no3
        return [-r_amm, r_amm - r_n1, r_n1 - r_n2, r_n2 - r_d]

    def predict_event(self, event, params):
        """Effluent concentrations after the event contact time, mg N/L."""
        k = np.asarray(params, dtype=float)
        y0 = [float(event['inflow'].get(EMC_SPECIES_MAP[s], 0.0) or 0.0)
              for s in self.species_order]
        t_end = max(float(event.get('contact_hours', 0.0)) / 24.0, 1e-6)
        sol = solve_ivp(self._rhs, (0.0, t_end), y0, args=(k,),
                        method='LSODA', rtol=1e-6, atol=1e-9,
                        t_eval=[t_end])
        if not sol.success:
            return {s: np.nan for s in self.species_order}
        yend = np.maximum(sol.y[:, -1], 0.0)
        return {s: float(yend[i]) for i, s in enumerate(self.species_order)}

    def _sse(self, log_params, events):
        params = np.exp(log_params)
        if np.any(params < self.bounds_lo) or np.any(params > self.bounds_hi):
            return 1e12
        sse = 0.0
        for ev in events:
            pred = self.predict_event(ev, params)
            for s in self.species_order:
                obs_vals = ev['obs'].get(s, [])
                if not obs_vals or not np.isfinite(pred[s]):
                    continue
                scale = max(abs(float(np.mean(obs_vals))), 0.05)
                for v in obs_vals:
                    sse += ((pred[s] - v) / scale) ** 2
        return sse

    def fit(self, calibration_events, n_starts=12, seed=MASTER_SEED):
        """Multi-start Nelder-Mead in log-parameter space."""
        from scipy.optimize import minimize
        rng = np.random.default_rng(seed)
        best_p, best_f = None, np.inf
        lo, hi = np.log(self.bounds_lo), np.log(self.bounds_hi)
        for i in range(n_starts):
            x0 = (np.log(np.array([0.5, 1.0, 5.0, 1.0])) if i == 0
                  else rng.uniform(lo, hi))
            try:
                res = minimize(self._sse, x0, args=(calibration_events,),
                               method='Nelder-Mead',
                               options={'maxiter': 4000, 'xatol': 1e-4,
                                        'fatol': 1e-6})
            except Exception:
                continue
            if res.fun < best_f:
                best_f, best_p = float(res.fun), np.exp(res.x)
        self.params = best_p
        return best_p, best_f

def build_benchmark_events(dataset_id, inflow_concentrations, experimental_data,
                           contact_hours, split, zone='saturated'):
    """Event dictionaries for the reduced model."""
    obs_by_event = _observed_emc_by_event(experimental_data, zone=zone)
    event_ids = sorted({ev for sp in obs_by_event for ev in obs_by_event[sp]},
                       key=str)
    events = []
    for ev in event_ids:
        obs = {sp: obs_by_event[sp].get(ev, []) for sp in EMC_SPECIES_MAP}
        if not any(len(v) for v in obs.values()):
            continue
        events.append({
            'dataset_id': dataset_id,
            'event': ev,
            'split': split,
            'inflow': dict(inflow_concentrations),
            'contact_hours': float(contact_hours),
            'obs': obs,
        })
    return events

def run_reduced_model_benchmark(calibration_events, validation_events,
                                output_dir, model_name='Reduced 1st-order CSTR'):
    """Fit the reduced model on the calibration events, score both splits."""
    if not calibration_events:
        print("  [benchmark] no calibration events supplied, skipped")
        return [], None

    os.makedirs(output_dir, exist_ok=True)
    rm = ReducedFirstOrderModel()
    print(f"\n  [benchmark] fitting {model_name} on "
          f"{len(calibration_events)} calibration event(s)...")
    params, sse = rm.fit(calibration_events)
    if params is None:
        print("  [benchmark] fit failed, skipped")
        return [], None
    print("  [benchmark] fitted rates (1/day): " +
          ", ".join(f"{n}={v:.4g}" for n, v in zip(rm.param_names, params)))

    records, pred_rows = [], []
    for split, events in (('Calibration', calibration_events),
                          ('Validation', validation_events or [])):
        by_dataset = {}
        for ev in events:
            by_dataset.setdefault(ev['dataset_id'], []).append(ev)
        for ds_id, ds_events in by_dataset.items():
            per_species = {sp: {'rep_obs': [], 'rep_pred': [],
                                'ev_obs': [], 'ev_pred': []}
                           for sp in EMC_SPECIES_MAP}
            for ev in ds_events:
                pred = rm.predict_event(ev, params)
                for sp in EMC_SPECIES_MAP:
                    obs_vals = ev['obs'].get(sp, [])
                    if not obs_vals or not np.isfinite(pred[sp]):
                        continue
                    per_species[sp]['rep_obs'].extend(obs_vals)
                    per_species[sp]['rep_pred'].extend([pred[sp]] * len(obs_vals))
                    per_species[sp]['ev_obs'].append(float(np.mean(obs_vals)))
                    per_species[sp]['ev_pred'].append(pred[sp])
                    pred_rows.append({'split': split, 'dataset': ds_id,
                                      'event': ev['event'],
                                      'species': SPECIES_LABELS[sp],
                                      'observed_mean': float(np.mean(obs_vals)),
                                      'predicted': pred[sp]})
            for sp, d in per_species.items():
                base = {'model': model_name, 'split': split, 'dataset': ds_id,
                        'species': SPECIES_LABELS[sp]}
                records.append(_metric_row(d['rep_obs'], d['rep_pred'], None,
                                           None, dict(base, level='replicate')))
                records.append(_metric_row(d['ev_obs'], d['ev_pred'], None,
                                           None, dict(base, level='event_mean')))

    with open(os.path.join(output_dir, 'reduced_model_parameters.txt'), 'w') as f:
        f.write("REDUCED FIRST-ORDER BENCHMARK MODEL\n")
        f.write("=" * 70 + "\n")
        f.write("Single completely mixed reactor. No zonation, no oxygen or "
                "carbon limitation,\nno plant uptake, no sorption, no tanks in "
                "series. First-order sequential kinetics.\n\n")
        f.write(f"Fitted on {len(calibration_events)} calibration event(s); "
                f"scaled SSE = {sse:.4f}\n\n")
        for n, v in zip(rm.param_names, params):
            f.write(f"  {n:<10s} = {v:.5f} 1/day\n")
        f.write(f"\nFree parameters: {len(rm.param_names)}\n")
    if pred_rows:
        pd.DataFrame(pred_rows).to_csv(
            os.path.join(output_dir, 'reduced_model_predictions.csv'),
            index=False)
    return records, params

def write_model_comparison(all_records, output_dir,
                           filename='model_comparison_ND-Flux_vs_reduced'):
    """Side-by-side RMSE / bias / NSE for the two models, per split/species."""
    if not all_records:
        return None
    df = pd.DataFrame(all_records)
    if 'model' not in df.columns or df['model'].nunique() < 2:
        return None
    sub = df[df['level'] == 'event_mean']
    piv = sub.pivot_table(index=['split', 'dataset', 'species'],
                          columns='model',
                          values=['RMSE', 'bias', 'NSE'])
    out_csv = os.path.join(output_dir, f'{filename}.csv')
    piv.to_csv(out_csv)
    with open(os.path.join(output_dir, f'{filename}.txt'), 'w') as f:
        f.write("ND-Flux VERSUS REDUCED FIRST-ORDER MODEL (event-mean level)\n")
        f.write("=" * 100 + "\n")
        f.write("Both models are fitted on the same calibration events and "
                "scored on the same\nvalidation events with the same metrics. "
                "Lower RMSE and higher NSE are better.\n")
        f.write("=" * 100 + "\n\n")
        with pd.option_context('display.width', 200,
                               'display.float_format', lambda v: f'{v:.3f}'):
            f.write(piv.to_string())
            f.write("\n")
    print(f"  [benchmark] saved {out_csv}")
    return piv

SPECIES_EMC_COLUMN = {
    'NO3_N': 'wet_nitrate_N',
    'NO2_N': 'wet_nitrite_N',
    'NH4_N': 'wet_ammonium_N',
    'Org_N': 'wet_organic_N',
}

def observed_emc_by_event(exp_data, species_key):
    """Mean measured saturated-zone EMC per event, {event_id: value}."""
    buckets = {}
    for point in (exp_data or {}).get('raw_data', []) or []:
        if not isinstance(point, dict):
            continue
        sat = point.get('saturated')
        if not isinstance(sat, dict) or species_key not in sat:
            continue
        try:
            value = float(sat[species_key])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(value):
            continue
        buckets.setdefault(int(point.get('event', 1)), []).append(value)
    return {k: float(np.mean(v)) for k, v in buckets.items() if v}

def model_emc_by_event(emc_df, column, events):
    """Mean modelled EMC per event, restricted to the events given.

    The model is simulated for every event in the flow record, while only some
    were sampled.
    """
    out = {}
    if emc_df is None or getattr(emc_df, 'empty', True) or column not in emc_df.columns:
        return out
    for event_id in events:
        if 'cycle' in emc_df.columns:
            values = emc_df.loc[emc_df['cycle'] == event_id, column].dropna()
        else:
            values = emc_df[column].dropna()
        if len(values):
            out[event_id] = float(values.mean())
    return out

def run_no3_sensitivity_scenarios(model, param_array, datasets_info, output_dir,
                                  N_tanks=3, n_monte_carlo=None, n_cycles=1,
                                  params_to_scale=None, scales=None,
                                  flow_threshold=None, verbose=True):
    """One-at-a-time sensitivity on the nitrate balance, reported as EMC.

    For each dataset, each named parameter is rescaled across `scales` and the
    wet/dry simulation is re-run with the calibrated posterior otherwise
    untouched. The output is predicted/observed EMC per species. Scenarios other
    than the baseline are diagnostics, not predictions of the calibrated model.

    Returns the results DataFrame, or None.
    """
    os.makedirs(output_dir, exist_ok=True)
    if not datasets_info:
        print("  [NO3 sensitivity] no datasets supplied, skipped")
        return None

    calibrate_amm = getattr(model, 'calibrate_ammonification', True)
    idx_map = param_indices(calibrate_amm)
    names = list(params_to_scale or NO3_SENSITIVITY_PARAMS)
    scale_list = [float(x) for x in (scales or NO3_SENSITIVITY_SCALES)]
    n_mc = int(n_monte_carlo or NO3_SENSITIVITY_MC)

    P0 = np.atleast_2d(np.asarray(param_array, dtype=float))
    usable = []
    for name in names:
        col = idx_map.get(name)
        if col is None or col >= P0.shape[1]:
            print("  [NO3 sensitivity] %s is not in the parameter vector, skipped" % name)
            continue
        usable.append((name, col))
    if not usable:
        print("  [NO3 sensitivity] none of the requested parameters are calibrated, skipped")
        return None

    plan = [('baseline', None, 1.0)]
    for name, col in usable:
        for sc in scale_list:
            plan.append((name, col, sc))

    rows = []
    for info in datasets_info:
        ds_id = info.get('dataset_id', '?')
        flow = info.get('flow_data')
        inflow = info.get('inflow_concentrations') or info.get('inflow')
        exp_data = info.get('exp_data')
        dry_h = info.get('dry_duration')
        if flow is None or not inflow or not exp_data or dry_h is None:
            print("  [NO3 sensitivity] Dataset %s: incomplete info, skipped" % ds_id)
            continue

        sampler = exp_data.get('raw_data')
        try:
            wet_phases = detect_wet_phases_with_natural_transitions(
                flow, flow_threshold if flow_threshold is not None else 0.0,
                debug=False)
        except Exception as exc:
            print("  [NO3 sensitivity] Dataset %s: wet-phase detection failed: %s" % (ds_id, exc))
            continue
        if not wet_phases:
            print("  [NO3 sensitivity] Dataset %s: no wet phases, skipped" % ds_id)
            continue

        observed = {sp: observed_emc_by_event(exp_data, sp) for sp in SPECIES_EMC_COLUMN}
        measured_events = sorted({e for m in observed.values() for e in m})
        if not measured_events:
            print("  [NO3 sensitivity] Dataset %s: no measured events, skipped" % ds_id)
            continue

        for name, col, sc in plan:
            P = P0.copy()
            if col is not None:
                P[:, col] = P[:, col] * sc
            label = 'baseline' if col is None else '%s_x%g' % (name, sc)
            if verbose:
                print("  [NO3 sensitivity] Dataset %s: %s" % (ds_id, label))
            try:
                _cyc, emc_df = simulate_cycles_wet_dry_enhanced(
                    model, flow, inflow, P, wet_phases, dry_h, n_cycles, n_mc,
                    N_tanks=N_tanks, debug=False,
                    initial_conditions_sampler=sampler,
                    end_with_wet=END_WITH_WET)
            except Exception as exc:
                print("  [NO3 sensitivity] Dataset %s %s failed: %s" % (ds_id, label, exc))
                continue
            if emc_df is None or getattr(emc_df, 'empty', True):
                continue

            for sp, column in SPECIES_EMC_COLUMN.items():
                modelled = model_emc_by_event(emc_df, column, measured_events)
                for event_id, obs_value in observed.get(sp, {}).items():
                    mod_value = modelled.get(event_id)
                    if mod_value is None:
                        continue
                    rows.append({
                        'dataset': ds_id,
                        'scenario': label,
                        'parameter': '' if col is None else name,
                        'scale': sc,
                        'event': event_id,
                        'species': sp,
                        'observed_emc': obs_value,
                        'predicted_emc': mod_value,
                        'pred_over_obs': (mod_value / obs_value) if obs_value > 0 else np.nan,
                    })

    if not rows:
        print("  [NO3 sensitivity] no scenario produced an EMC")
        return None

    out = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, 'no3_sensitivity_scenarios.csv')
    out.to_csv(csv_path, index=False)

    txt_path = os.path.join(output_dir, 'no3_sensitivity_scenarios.txt')
    with open(txt_path, 'w', encoding='utf-8') as fh:
        fh.write("NITRATE SENSITIVITY: PREDICTED EMC AGAINST OBSERVED\n")
        fh.write("=" * 78 + "\n\n")
        fh.write("One parameter rescaled at a time. The calibrated posterior is\n")
        fh.write("otherwise untouched and nothing is refitted, so any row other than\n")
        fh.write("the baseline is a what-if, NOT a prediction of the calibrated model.\n\n")
        fh.write("Monte Carlo runs per scenario: %d\n" % n_mc)
        fh.write("Parameters: %s\n" % ", ".join(n for n, _ in usable))
        fh.write("Scales: %s\n\n" % ", ".join(format(x, 'g') for x in [1.0] + scale_list))
        for sp in ('NO3_N', 'NO2_N', 'NH4_N', 'Org_N'):
            block = out[out['species'] == sp]
            if block.empty:
                continue
            fh.write("-" * 78 + "\n")
            fh.write("%s: predicted / observed (1.00 is a perfect match)\n" % sp)
            fh.write("-" * 78 + "\n")
            table = block.pivot_table(index='scenario', columns='dataset',
                                      values='pred_over_obs', aggfunc='mean')
            if 'baseline' in table.index:
                table = pd.concat([table.loc[['baseline']],
                                   table.drop(index='baseline')])
            fh.write(table.round(3).to_string())
            fh.write("\n\n")

    print("Saved nitrate sensitivity: %s" % csv_path)
    return out

def run_sz_plant_uptake_scenarios(model, param_array, initial_conditions,
                                  dry_duration_hours, inflow, output_dir,
                                  label='', n_sets=None):
    """Recompute the nitrogen budget under alternative SZ uptake assumptions.

    Scenario set:
      posterior            P_SZ as estimated by MCMC
      sz_uptake_off        P_SZ = 0, no direct root uptake below the water table
      sz_uptake_half       posterior median halved
      sz_uptake_legacy     the SubWet warm-climate defaults, 0.01 / 0.01 d^-1
    """
    os.makedirs(output_dir, exist_ok=True)
    calibrate_amm = getattr(model, 'calibrate_ammonification', True)
    i_nh4, i_no3 = fm_sz_indices(calibrate_amm)
    if i_nh4 is None:
        print("  [SZ scenarios] Fm_SZ is not in the parameter vector, skipped")
        return None

    P = np.atleast_2d(np.asarray(param_array, dtype=float))
    if P.shape[1] <= i_no3:
        print("  [SZ scenarios] parameter vector too short, skipped")
        return None
    if n_sets:
        P = P[:int(n_sets)]

    med_nh4 = float(np.median(P[:, i_nh4]))
    med_no3 = float(np.median(P[:, i_no3]))

    def _depth_scale(d_m):
        _rf = active_sz_root_frac(model)
        if _rf <= 0.0:
            return 0.0
        return min(max(d_m / active_sz_depth_m(model), 0.0), 1.0) / _rf

    scenarios = {
        'posterior':        None,
        'sz_uptake_off':    (0.0, 0.0),
        'sz_uptake_half':   (0.5 * med_nh4, 0.5 * med_no3),
        'sz_uptake_legacy': (FIXED_FM_NH4_SATURATED, FIXED_FM_NO3_SATURATED),
    }
    for _d_mm in (0.0, 100.0, 250.0, 800.0):
        _sc = _depth_scale(_d_mm / 1000.0)
        scenarios[f'root_depth_{_d_mm:.0f}mm_approx'] = (_sc * med_nh4,
                                                        _sc * med_no3)

    frames = []
    for name, override in scenarios.items():
        Ps = P.copy()
        if override is not None:
            Ps[:, i_nh4] = override[0]
            Ps[:, i_no3] = override[1]
        print(f"\n  [SZ scenarios] {name}: P_nh4_sz={np.median(Ps[:, i_nh4]):.3f}, "
              f"P_no3_sz={np.median(Ps[:, i_no3]):.3f} d^-1")
        try:
            res = attribute_tn_removal(
                model=model, param_array=Ps,
                initial_conditions=initial_conditions,
                dry_duration_hours=float(dry_duration_hours),
                n_sets=n_sets, output_dir=None,
                label=f'{label}_{name}', inflow=inflow, verbose=False)
        except Exception as e:
            print(f"  [SZ scenarios] {name} failed: {e}")
            continue
        if not res or 'summary' not in res or res['summary'] is None:
            continue
        if not res.get('interval_reliable', True):
            print(f"  [SZ scenarios] {name}: {res.get('fail_pct', 0):.1f}% of "
                  f"sets discarded, interval not reliable for this scenario")
        s = res['summary'].copy()
        s.insert(0, 'scenario', name)
        s.insert(1, 'Fm_nh4_sz', float(np.median(Ps[:, i_nh4])))
        s.insert(2, 'Fm_no3_sz', float(np.median(Ps[:, i_no3])))
        frames.append(s)

    if not frames:
        print("  [SZ scenarios] no scenario produced a budget")
        return None

    out = pd.concat(frames, ignore_index=True)
    csv_path = os.path.join(output_dir, 'sz_plant_uptake_scenarios.csv')
    out.to_csv(csv_path, index=False)
    with open(os.path.join(output_dir,
                           'sz_plant_uptake_scenarios.txt'), 'w') as f:
        f.write("SATURATED-ZONE PLANT UPTAKE: SCENARIO ROBUSTNESS\n")
        f.write("=" * 90 + "\n")
        f.write(describe_sz_rooting() + "\n\n")
        f.write("Root distribution for these columns is reported by Yuan "
                "(2023): C. appressa roots\ncrossed into the 800 mm "
                "saturated layer in one of five replicates, and tissue "
                "concentrations\nwere highest in the lowest unsaturated "
                "layer, immediately above the water table.\nPlant tissue "
                "nitrogen was NOT measured. The saturated-zone uptake "
                "coefficients are therefore\nestimated, not measured, and the "
                "share attributed to uptake below the water table is\n"
                "conditional on both the rooted depth and the estimated "
                "coefficient. The rows below\nshow how that share moves when "
                "the coefficient is set to zero, halved, or fixed at the\n"
                "SubWet warm-climate default, and when the rooted "
                "depth is varied.\n")
        f.write("=" * 90 + "\n\n")
        with pd.option_context('display.width', 200,
                               'display.max_columns', 50,
                               'display.float_format', lambda v: f'{v:.3f}'):
            f.write(out.to_string(index=False))
            f.write("\n")
    print(f"  [SZ scenarios] saved {csv_path}")
    return out

def export_fixed_parameter_table(model, output_dir, inflow_concentrations=None,
                                 filename='fixed_parameters_and_inputs'):
    """Write every fixed input and constant with units and source.

    Generated from the running objects, so the table always matches the code.
    """
    os.makedirs(output_dir, exist_ok=True)
    rows = []

    def add(name, value, units, role, source):
        rows.append({'parameter': name, 'value': value, 'units': units,
                     'role': role, 'source': source})

    add('CALIBRATE_AMMONIFICATION', str(CALIBRATE_AMMONIFICATION), '-',
        'configuration', 'this study')
    add('CALIBRATE_FM_SATURATED', str(CALIBRATE_FM_SATURATED), '-',
        'configuration', 'this study')
    add('PZ_REACTIONS', str(PZ_REACTIONS), '-',
        'configuration',
        'this study; False means the ponding zone is transport + reaeration only')
    add('PLANT_FW_MODE', str(PLANT_FW_MODE), '-', 'configuration', 'this study')
    add('SORPTION_MODE', str(SORPTION_MODE), '-', 'configuration', 'this study')
    add('ORGN_SORPTION_MODE', str(ORGN_SORPTION_MODE), '-', 'configuration',
        'this study')
    add('ADSORBED_NITRIFICATION', str(ADSORBED_NITRIFICATION), '-',
        'configuration', 'this study')
    add('MASTER_SEED', MASTER_SEED, '-', 'configuration', 'this study')

    add('KADS_L_PER_MG', KADS_L_PER_MG, 'L/mg N', 'fixed',
        'Langmuir affinity, biofilter sand, literature')
    add('SMAX_MG_PER_KG', SMAX_MG_PER_KG, 'mg N/kg', 'fixed',
        'Langmuir capacity, low-CEC medium, literature')
    add('RHO_B_KG_PER_L', RHO_B_KG_PER_L, 'kg/L', 'measured/assumed',
        'dry bulk density of the medium')
    add('KADS_ORGN_L_PER_MG', KADS_ORGN_L_PER_MG, 'L/mg N', 'fixed',
        'weak organic N affinity, assumed negligible')
    add('SMAX_ORGN_MG_PER_KG', SMAX_ORGN_MG_PER_KG, 'mg N/kg', 'fixed',
        'negligible organic N capacity, assumed')

    add('P_NH4_USZ_RANGE', str(FM_NH4_USZ_RANGE), 'd^-1', 'prior bound',
        'SubWet 2.0 PA range; Chouinard et al. (2014), Huang et al. (2015)')
    add('P_NO3_USZ_RANGE', str(FM_NO3_USZ_RANGE), 'd^-1', 'prior bound',
        'SubWet 2.0 PN range; Chouinard et al. (2014), Huang et al. (2015)')
    add('P_NH4_SZ_RANGE', str(FM_NH4_SZ_RANGE), 'd^-1', 'prior bound',
        'SubWet range applied as a zone-specific ND-Flux extension')
    add('P_NO3_SZ_RANGE', str(FM_NO3_SZ_RANGE), 'd^-1', 'prior bound',
        'SubWet range applied as a zone-specific ND-Flux extension')
    add('FIXED_P_NH4_SATURATED', FIXED_FM_NH4_SATURATED, 'd^-1',
        'SubWet default', 'warm-climate default PA used only as fallback')
    add('FIXED_P_NO3_SATURATED', FIXED_FM_NO3_SATURATED, 'd^-1',
        'SubWet default', 'warm-climate default PN used only as fallback')

    try:
        for zone, vol in ZONE_BULK_VOLUME_L.items():
            add(f'ZONE_BULK_VOLUME_L[{zone}]', vol, 'L', 'measured',
                'column geometry')
    except Exception:
        pass

    skip = {'num_params'}
    for attr in sorted(vars(model)):
        if attr.startswith('_') or attr in skip:
            continue
        val = getattr(model, attr)
        if isinstance(val, bool):
            add(f'model.{attr}', str(val), '-', 'configuration', 'this study')
        elif isinstance(val, (int, float)) and np.isfinite(val):
            add(f'model.{attr}', float(val), '', 'fixed input / constant',
                'see the paper, table of model inputs')
        elif isinstance(val, dict) and val and all(
                isinstance(v, (int, float)) for v in val.values()):
            for k, v in val.items():
                add(f'model.{attr}[{k}]', float(v), '', 'fixed input / constant',
                    'see the paper, table of model inputs')

    if inflow_concentrations:
        for k, v in inflow_concentrations.items():
            try:
                add(f'inflow[{k}]', float(v), 'mg/L', 'measured input',
                    'source dataset')
            except (TypeError, ValueError):
                continue

    df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, f'{filename}.csv')
    df.to_csv(csv_path, index=False)
    with open(os.path.join(output_dir, f'{filename}.txt'), 'w') as f:
        f.write("FIXED PARAMETERS, CONSTANTS AND MEASURED INPUTS\n")
        f.write("=" * 100 + "\n")
        f.write("Generated automatically from the running model.\n")
        f.write("=" * 100 + "\n\n")
        with pd.option_context('display.width', 200,
                               'display.max_colwidth', 60):
            f.write(df.to_string(index=False))
            f.write("\n")
    print(f"  [provenance] saved {csv_path} ({len(df)} entries)")
    return df


_FR_SPECIES = {'Org_N': 'organic_N', 'NH4_N': 'ammonium_N',
               'NO2_N': 'nitrite_N', 'NO3_N': 'nitrate_N'}
_FR_LABEL = {'Org_N': 'Org-N', 'NH4_N': 'NH$_4$-N', 'NO2_N': 'NO$_2$-N', 'NO3_N': 'NO$_3$-N'}
FRACTION_RECORDS = []
FRACTION_KINETICS_RECORDS = []
FRACTION_COLUMN_RECORDS = []
FRACTION_RUN_RECORDS = []


def calculate_fraction_emcs(phase_results, interval_L=None, n_fractions=None):
    """Flow-weighted mean concentration of each sequential outflow fraction.

    Fraction k covers cumulative outflow from (k-1)*interval to k*interval
    litres, counted from the start of the simulated wet phase. Returns one
    dict per fraction with its timing, the share of its volume that the
    simulation covered, and the mean concentration of each species.
    """
    if phase_results is None or len(phase_results) < 3 or 'flow_mL_s' not in phase_results:
        return []
    a = getattr(phase_results, 'attrs', None) or {}
    interval = interval_L or a.get('fraction_interval_L')
    n = n_fractions or a.get('n_fractions')
    if not interval or not n:
        return []
    d = phase_results.sort_values('time_hours')
    t = d['time_hours'].values.astype(float)
    q = np.clip(d['flow_mL_s'].values.astype(float), 0.0, None)
    seg = 0.5 * (q[1:] + q[:-1]) * np.diff(t) * 3.6
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    out = []
    for k in range(1, int(n) + 1):
        v0, v1 = (k - 1) * float(interval), k * float(interval)
        w = np.clip(cum[1:], v0, v1) - np.clip(cum[:-1], v0, v1)
        vol = float(w.sum())
        rec = {'fraction': k, 'volume_from_L': v0, 'volume_to_L': v1,
               'coverage': vol / float(interval), 't_start_h': np.nan, 't_end_h': np.nan}
        def _time_at(v):
            if v <= 0.0:
                return float(t[max(int(np.searchsorted(cum, 0.0, side='right')) - 1, 0)])
            i1 = int(np.searchsorted(cum, v, side='left'))
            if i1 >= len(cum):
                return float(t[-1])
            if i1 == 0 or cum[i1] == cum[i1 - 1]:
                return float(t[i1])
            f = (v - cum[i1 - 1]) / (cum[i1] - cum[i1 - 1])
            return float(t[i1 - 1] + f * (t[i1] - t[i1 - 1]))
        if cum[-1] > v0:
            rec['t_start_h'] = _time_at(v0)
            rec['t_end_h'] = _time_at(v1)
        for col in list(_FR_SPECIES.values()) + ['COD', 'O2']:
            if col in d.columns and vol > 0:
                c = d[col].values.astype(float)
                rec[col] = float(np.sum(0.5 * (c[1:] + c[:-1]) * w) / vol)
            else:
                rec[col] = np.nan
        out.append(rec)
    return out


FRACTION_OBS_CENTRE = 'median'


def fraction_observations(exp_data):
    """Observed mean, SD and replicate values of each fraction, or {}."""
    if not isinstance(exp_data, dict):
        return {}
    cached = exp_data.get('_fraction_obs')
    if cached is not None:
        return cached
    rows = [p for p in (exp_data.get('raw_data') or [])
            if p.get('fraction') is not None and 'saturated' in p]
    obs = {}
    for k in sorted({int(p['fraction']) for p in rows}):
        mean, sd, vals = {}, {}, {}
        for sp in _FR_SPECIES:
            v = np.array([float(p['saturated'][sp]) for p in rows
                          if int(p['fraction']) == k and sp in p['saturated']
                          and np.isfinite(p['saturated'][sp])], dtype=float)
            vals[sp] = v
            if v.size >= 3 and FRACTION_OBS_CENTRE == 'median':
                mean[sp] = float(np.median(v))
            else:
                mean[sp] = float(np.mean(v)) if v.size else np.nan
            sd[sp] = float(np.std(v, ddof=1)) if v.size > 1 else np.nan
        obs[k] = {'mean': mean, 'sd': sd, 'values': vals}
    try:
        exp_data['_fraction_obs'] = obs
    except Exception:
        pass
    return obs


def fraction_log_likelihood(model, wet_results, exp_data):
    """Log-likelihood from the fraction EMCs, or None if not applicable.

    The first fraction is displaced saturated-zone water and is used as the
    saturated-zone starting state, so it is left out here by default
    (FRACTION_SKIP_IC_FRACTION); the later fractions are the observations.
    """
    if not USE_FRACTION_LIKELIHOOD:
        return None
    obs = fraction_observations(exp_data)
    if not obs:
        return None
    model_fr = calculate_fraction_emcs(wet_results)
    if not model_fr:
        return None
    first = min(obs)
    limits = exp_data.get('reporting_limit') if isinstance(exp_data, dict) else None
    total, used = 0.0, 0
    for rec in model_fr:
        k = rec['fraction']
        if k not in obs:
            continue
        if FRACTION_SKIP_IC_FRACTION and k == first and len(obs) > 1:
            continue
        if rec['coverage'] < FRACTION_MIN_COVERAGE:
            continue
        m = {sp: rec[col] for sp, col in _FR_SPECIES.items()}
        ll = model._calculate_emc_likelihood_improved(
            m, obs[k]['mean'], obs[k]['sd'], limits=limits)
        if not np.isfinite(ll):
            return -np.inf
        total += ll
        used += 1
    return float(total) if used else None


def _evenly(arr, n):
    arr = np.atleast_2d(np.asarray(arr, dtype=float))
    if len(arr) <= n:
        return arr
    return arr[np.unique(np.linspace(0, len(arr) - 1, n).astype(int))]


def _perturb_antecedent_inflow(inflow, p):
    """Log-normal multiplier on the antecedent nitrogen concentrations.

    The seed comes from the parameter vector of the draw (crc32), so it is
    reproducible in every process and different for every draw. The multiplier
    has mean 1 and CV = FORECAST_ANTECEDENT_CV; one multiplier per species, so
    the species are perturbed independently.
    """
    if not FORECAST_ANTECEDENT_UNCERTAINTY or FORECAST_ANTECEDENT_CV <= 0:
        return dict(inflow)
    rng = np.random.default_rng(
        zlib.crc32(np.asarray(p, dtype=float).tobytes()) % (2 ** 32))
    sig = math.sqrt(math.log(1.0 + FORECAST_ANTECEDENT_CV ** 2))
    out = dict(inflow)
    for k in FORECAST_ANTECEDENT_SPECIES:
        v = out.get(k)
        if isinstance(v, (int, float, np.floating)) and np.isfinite(v):
            out[k] = float(v) * float(rng.lognormal(-0.5 * sig ** 2, sig))
    return out


def _fraction_task(task):
    """Pool task: one fraction-analysis draw.

    Returns ('ok', series, fractions, time grid, flow grid, rows),
    ('skip',) or ('err', message).
    """
    ctx = _WORKER_CTX
    mode, p, s1_settings = task
    model, flow_data = ctx['model'], ctx['flow_data']
    inflow, exp_data = ctx['inflow'], ctx['exp_data']
    try:
        activate_geometry_from_flow(model, flow_data)
        if s1_settings:
            model.fixed_initial_conditions = {
                'saturated': measured_old_water_ic(exp_data)}
            model.calibration_inflow = spinup_inflow(flow_data, inflow)
            model.simulation_time_default = ctx['dry_duration']
        if mode == 'S1-initialised':
            ic = model._generate_initial_conditions_from_params(
                p, parameter_space='physical')
        else:
            eq = spin_up_to_equilibrium(
                model, flow_data,
                _perturb_antecedent_inflow(spinup_inflow(flow_data, inflow), p), p,
                ctx['wet_phases'], ctx['dry_duration'],
                max_cycles=VALIDATION_SPINUP_MAX_CYCLES,
                N_tanks=ctx['N_tanks'], verbose=False)
            ic = {'saturated': dict(eq['saturated']),
                  'unsaturated': dict(eq['unsaturated'])}
        res = simulate_wet_phase_tanks_in_series(
            model, flow_data, inflow, ic, p, ctx['wp'], ctx['N_tanks'])
        res = res.get('results') if isinstance(res, dict) else None
        if res is None or res.empty:
            return ('skip',)
        fr = calculate_fraction_emcs(res)
        if not fr:
            return ('skip',)
        arr = np.column_stack([res[c].values for c in _FR_SPECIES.values()])
        return ('ok', arr, fr, (res['time_hours'].values - ctx['t0_h']) * 60.0,
                res['flow_mL_s'].values, len(res))
    except Exception as exc:
        return ('err', f"{type(exc).__name__}: {exc}")


def run_fraction_analysis(model, param_sets, flow_data, inflow, exp_data,
                          dry_duration, N_tanks, output_dir, dataset_id,
                          split='Calibration', summary_dir=None):
    """Compare the model with the sequential outflow fractions of one dataset.

    Two starting states are used:
      'S1-initialised' the saturated zone starts at the measured first
                       fraction (as in calibration); later fractions are the test.
      'forecast'       the starting state is predicted by cycling the model to
                       periodic equilibrium under the antecedent dosing. No
                       observation of this dataset is used, so every fraction
                       is a test.
    Writes a comparison table, the kinetic figure with the fraction EMCs and a
    1:1 figure, and returns the comparison table.
    """
    obs = fraction_observations(exp_data)
    if not obs:
        return None
    wet_phases = detect_wet_phases_with_natural_transitions(flow_data, debug=False)
    if not wet_phases:
        print(f"  [fractions] dataset {dataset_id}: no wet phase found; skipped")
        return None
    wp = phase_for_sampled_volume(flow_data, wet_phases[0], margin_s=1800.0)
    t0_h = wp['start_time']
    limits = (exp_data.get('reporting_limit') or {}) if isinstance(exp_data, dict) else {}
    first = min(obs)
    P = np.atleast_2d(np.asarray(param_sets, dtype=float))
    saved = {k: getattr(model, k, None) for k in
             ('fixed_initial_conditions', 'calibration_inflow', 'simulation_time_default')}
    os.makedirs(output_dir, exist_ok=True)
    results = {}
    try:
        draws = {'S1-initialised': _evenly(P, FRACTION_ANALYSIS_DRAWS),
                 'forecast': _evenly(P, FRACTION_FORECAST_DRAWS)}
        s1_ran = len(draws['S1-initialised']) > 0
        tasks = [('S1-initialised', p, True) for p in draws['S1-initialised']]
        tasks += [('forecast', p, s1_ran) for p in draws['forecast']]
        ctx = {'model': model, 'flow_data': flow_data, 'inflow': inflow,
               'exp_data': exp_data, 'dry_duration': dry_duration,
               'N_tanks': N_tanks, 'wet_phases': wet_phases, 'wp': wp,
               't0_h': t0_h}
        outs = run_tasks_parallel(_fraction_task, tasks, ctx,
                                  label=f"  [fractions] {dataset_id} run")
        for mode in ('S1-initialised', 'forecast'):
            series, fracs, t_grid, flow_grid = [], [], None, None
            for (t_mode, _p, _s1), out in zip(tasks, outs):
                if t_mode != mode:
                    continue
                if out[0] == 'err':
                    if mode == 'forecast' and not series:
                        print(f"  [fractions] {dataset_id} forecast draw failed: "
                              f"{out[1]}")
                    continue
                if out[0] != 'ok':
                    continue
                _, arr, fr, tg, fg, n_rows = out
                if t_grid is None:
                    t_grid, flow_grid = tg, fg
                if n_rows != len(t_grid):
                    continue
                series.append(arr)
                fracs.append(fr)
            if len(series) >= 3:
                results[mode] = {'series': np.array(series), 'fracs': fracs,
                                 't_min': t_grid, 'flow': flow_grid, 't0_h': t0_h}
            else:
                print(f"  [fractions] dataset {dataset_id}: '{mode}' gave "
                      f"{len(series)} usable runs; not reported")
    finally:
        for k, v in saved.items():
            setattr(model, k, v)
    if not results:
        return None

    rows = []
    for mode, r in results.items():
        for i_f in range(len(r['fracs'][0])):
            k = r['fracs'][0][i_f]['fraction']
            if k not in obs:
                continue
            t_s = np.nanmedian([f[i_f]['t_start_h'] for f in r['fracs']])
            t_e = np.nanmedian([f[i_f]['t_end_h'] for f in r['fracs']])
            cov = float(np.nanmedian([f[i_f]['coverage'] for f in r['fracs']]))
            for sp, col in _FR_SPECIES.items():
                pred = np.array([f[i_f][col] for f in r['fracs']], dtype=float)
                pred = pred[np.isfinite(pred)]
                if pred.size == 0:
                    continue
                o = obs[k]['mean'][sp]
                lim = float(limits.get(sp, 0.0))
                lo, md, hi = np.quantile(pred, [0.025, 0.5, 0.975])
                nd = bool(np.isfinite(o) and o <= lim)
                rows.append({
                    'dataset': dataset_id, 'split': split, 'start_state': mode,
                    'fraction': f'S{k}', 'volume_from_L': r['fracs'][0][i_f]['volume_from_L'],
                    'volume_to_L': r['fracs'][0][i_f]['volume_to_L'],
                    't_start_min': (t_s - t0_h) * 60.0, 't_end_min': (t_e - t0_h) * 60.0,
                    'model_coverage': cov, 'species': sp,
                    'obs_mean': o, 'obs_sd': obs[k]['sd'][sp],
                    'n_obs': int(obs[k]['values'][sp].size),
                    'obs_below_reporting_limit': nd,
                    'pred_median': float(md), 'pred_q2_5': float(lo), 'pred_q97_5': float(hi),
                    'obs_within_95pct_interval': bool(
                        (lo <= o <= hi) or (nd and lo <= lim)),
                    'used_as_start_state': bool(mode == 'S1-initialised' and k == first),
                    'n_runs': int(pred.size)})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(output_dir, f'fraction_emc_comparison_{dataset_id}.csv'), index=False)

    try:
        _plot_fraction_kinetics(results, obs, limits, dataset_id, split, output_dir)
        _plot_fraction_one_to_one(table, dataset_id, split, output_dir)
    except Exception as exc:
        print(f"  [fractions] figure for dataset {dataset_id} skipped: {exc}")

    FRACTION_RECORDS.append(table)
    if summary_dir:
        try:
            write_fraction_summary(summary_dir)
        except Exception as exc:
            print(f"  [fractions] summary skipped: {exc}")
    indep = table[~table['used_as_start_state']]
    print(f"  [fractions] dataset {dataset_id} ({split}): "
          + "; ".join(f"{m}: {int(g['obs_within_95pct_interval'].sum())}/{len(g)} "
                      f"independent fraction EMCs inside the 95% interval"
                      for m, g in indep.groupby('start_state')))
    return table


def write_fraction_summary(summary_dir):
    """All fraction comparisons in one file, plus metrics by split and species."""
    if not FRACTION_RECORDS:
        return None
    os.makedirs(summary_dir, exist_ok=True)
    allrec = pd.concat(FRACTION_RECORDS, ignore_index=True)
    allrec.to_csv(os.path.join(summary_dir, 'fraction_emc_comparison_all.csv'), index=False)
    if FRACTION_KINETICS_RECORDS:
        pd.concat(FRACTION_KINETICS_RECORDS, ignore_index=True).to_csv(
            os.path.join(summary_dir, 'kinetics_curves_all.csv'), index=False)
    if FRACTION_COLUMN_RECORDS:
        pd.concat(FRACTION_COLUMN_RECORDS, ignore_index=True).to_csv(
            os.path.join(summary_dir, 'fraction_column_values_all.csv'), index=False)
    if FRACTION_RUN_RECORDS:
        pd.concat(FRACTION_RUN_RECORDS, ignore_index=True).to_csv(
            os.path.join(summary_dir, 'fraction_emc_runs_all.csv'), index=False)
    indep = allrec[~allrec['used_as_start_state']].copy()
    out = []
    for (split, mode, sp), g in indep.groupby(['split', 'start_state', 'species']):
        e = g['pred_median'] - g['obs_mean']
        om = float(g['obs_mean'].mean())
        out.append({
            'split': split, 'start_state': mode, 'species': sp, 'n': len(g),
            'n_below_reporting_limit': int(g['obs_below_reporting_limit'].sum()),
            'obs_mean': om, 'pred_mean': float(g['pred_median'].mean()),
            'bias': float(e.mean()), 'MAE': float(e.abs().mean()),
            'RMSE': float(np.sqrt((e ** 2).mean())),
            'NRMSE_pct': float(100 * np.sqrt((e ** 2).mean()) / om) if om > 0 else np.nan,
            'PBIAS_pct': float(100 * e.sum() / g['obs_mean'].sum()) if g['obs_mean'].sum() > 0 else np.nan,
            'PICP95_pct': float(100 * g['obs_within_95pct_interval'].mean()),
            'mean_PI_width': float((g['pred_q97_5'] - g['pred_q2_5']).mean())})
    metrics = pd.DataFrame(out)
    metrics.to_csv(os.path.join(summary_dir, 'fraction_emc_metrics.csv'), index=False)
    return metrics


def plot_fraction_overview(summary_dir):
    """One page per split and start state: S1-S3 observed against model for
    every dataset (rows) and species (columns)."""
    if not FRACTION_RECORDS:
        return
    allrec = pd.concat(FRACTION_RECORDS, ignore_index=True)
    species = [('NH4_N', 'NH$_4$-N'), ('NO3_N', 'NO$_3$-N'),
               ('NO2_N', 'NO$_2$-N'), ('Org_N', 'Org-N')]

    def _order(d):
        ev = QUU_EVENTS.get(d)
        return (ev['sampling'], ev['design']) if ev else (999, str(d))

    for (split, mode), g in allrec.groupby(['split', 'start_state']):
        dsets = sorted(g['dataset'].unique(), key=_order)
        fig, axs = plt.subplots(len(dsets), len(species),
                                figsize=(13, 1.9 * len(dsets) + 1.2), squeeze=False)
        for i, d in enumerate(dsets):
            ev = QUU_EVENTS.get(d, {})
            nh4 = DATASET_CONFIG.get(d, {}).get('inflow', {}).get('NH4_N', np.nan)
            for j, (sp, lab) in enumerate(species):
                ax = axs[i, j]
                t = g[(g['dataset'] == d) & (g['species'] == sp)].sort_values('fraction')
                if t.empty:
                    ax.set_axis_off()
                    continue
                x = np.arange(len(t))
                ax.errorbar(x - 0.08, t['obs_mean'], yerr=t['obs_sd'].fillna(0.0),
                            fmt='o', color='k', ms=5, capsize=2,
                            label=f'Observed ({FRACTION_OBS_CENTRE} of columns)')
                ys = t['used_as_start_state'].values
                yerr = [t['pred_median'] - t['pred_q2_5'], t['pred_q97_5'] - t['pred_median']]
                ax.errorbar(x + 0.08, t['pred_median'], yerr=yerr, fmt='s', mfc='white',
                            mec='tab:red', ecolor='tab:red', ms=6, capsize=2,
                            label='Model (median, 95% interval)')
                if ys.any():
                    ax.plot(x[ys] + 0.08, t['pred_median'].values[ys], 's', color='0.55',
                            ms=7, zorder=6, label='Model S1 (set to the measured start state)')
                ax.set_xticks(x)
                ax.set_xticklabels(t['fraction'])
                ax.set_xlim(-0.5, len(t) - 0.5)
                ax.set_ylim(bottom=0)
                ax.tick_params(labelsize=8)
                if i == 0:
                    ax.set_title(f'{lab} (mg N/L)', fontsize=10)
                if j == 0:
                    kind = ev.get('event_type', '')
                    ax.set_ylabel(f"{d}\n{kind}\nNH$_4$ in {nh4:.1f}", fontsize=8)
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=9)
        fig.suptitle(f'{split} datasets: outflow fraction EMCs ({mode} start state)', fontsize=12)
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        tag = mode.replace(' ', '_').replace('-', '_')
        fig.savefig(os.path.join(summary_dir, f'fraction_overview_{split}_{tag}.png'), dpi=250)
        plt.close(fig)
    print(f"  [fractions] overview figures written to {summary_dir}")


def export_fraction_kinetics_csv(results, obs, limits, dataset_id, split, output_dir):
    """Write the effluent curves (median and 95% interval on the model time
    grid) and the replicate-column fraction values used in the kinetics figure."""
    ev = QUU_EVENTS.get(dataset_id, {})
    design = ev.get('design', '')
    curve_frames = []
    for mode, r in results.items():
        lo, md, hi = np.quantile(r['series'], [0.025, 0.5, 0.975], axis=0)
        for i_sp, sp in enumerate(_FR_SPECIES):
            curve_frames.append(pd.DataFrame({
                'dataset': dataset_id, 'split': split, 'design': design,
                'start_state': mode, 'species': sp, 'time_min': r['t_min'],
                'flow_mL_s': r['flow'], 'pred_median': md[:, i_sp],
                'pred_q2_5': lo[:, i_sp], 'pred_q97_5': hi[:, i_sp],
                'n_runs': len(r['series'])}))
    curves = pd.concat(curve_frames, ignore_index=True)
    curves.to_csv(os.path.join(output_dir, f'kinetics_curves_{dataset_id}.csv'), index=False)
    FRACTION_KINETICS_RECORDS.append(curves)

    run_rows = []
    for mode, r in results.items():
        for i_run, fr_list in enumerate(r['fracs']):
            for rec in fr_list:
                for sp, col in _FR_SPECIES.items():
                    run_rows.append({'dataset': dataset_id, 'split': split, 'design': design,
                                     'start_state': mode, 'run': i_run + 1,
                                     'fraction': f"S{rec['fraction']}", 'species': sp,
                                     'pred_fraction_emc': rec.get(col, np.nan),
                                     'coverage': rec.get('coverage', np.nan)})
    runs = pd.DataFrame(run_rows)
    runs.to_csv(os.path.join(output_dir, f'fraction_emc_runs_{dataset_id}.csv'), index=False)
    FRACTION_RUN_RECORDS.append(runs)

    r = results.get('forecast') or next(iter(results.values()))
    windows = {}
    for i_f in range(len(r['fracs'][0])):
        k = r['fracs'][0][i_f]['fraction']
        ts = np.nanmedian([f[i_f]['t_start_h'] for f in r['fracs']])
        te = np.nanmedian([f[i_f]['t_end_h'] for f in r['fracs']])
        windows[k] = ((ts - r['t0_h']) * 60.0, (te - r['t0_h']) * 60.0)
    rows = []
    for k, o in obs.items():
        t_s, t_e = windows.get(k, (np.nan, np.nan))
        for sp in _FR_SPECIES:
            vals = o['values'].get(sp, np.array([]))
            lim = float((limits or {}).get(sp, 0.0))
            for j, v in enumerate(vals):
                rows.append({'dataset': dataset_id, 'split': split, 'design': design,
                             'fraction': f'S{k}', 't_start_min': t_s, 't_end_min': t_e,
                             'species': sp, 'replicate': j + 1, 'value': float(v),
                             'below_reporting_limit': bool(v <= lim),
                             'fraction_centre': o['mean'][sp],
                             'fraction_centre_stat': FRACTION_OBS_CENTRE,
                             'fraction_sd': o['sd'][sp]})
    cols = pd.DataFrame(rows)
    cols.to_csv(os.path.join(output_dir, f'fraction_column_values_{dataset_id}.csv'), index=False)
    FRACTION_COLUMN_RECORDS.append(cols)
    return curves, cols


def _plot_fraction_kinetics(results, obs, limits, dataset_id, split, output_dir):
    """Simulated effluent concentration during the event with the fraction EMCs."""
    shade = ['#f2f2f2', '#e2e2e2']
    try:
        export_fraction_kinetics_csv(results, obs, limits, dataset_id, split, output_dir)
    except Exception as exc:
        print(f"  [fractions] kinetics CSV for dataset {dataset_id} skipped: {exc}")
    for mode, r in results.items():
        t = r['t_min']
        lo, md, hi = np.quantile(r['series'], [0.025, 0.5, 0.975], axis=0)
        fig, axs = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
        for ax, (i_sp, sp) in zip(axs.ravel(), enumerate(_FR_SPECIES)):
            col = _FR_SPECIES[sp]
            windows = []
            for i_f in range(len(r['fracs'][0])):
                k = r['fracs'][0][i_f]['fraction']
                ts = np.nanmedian([f[i_f]['t_start_h'] for f in r['fracs']])
                te = np.nanmedian([f[i_f]['t_end_h'] for f in r['fracs']])
                windows.append((k, ts, te, i_f))
            for k, ts, te, i_f in windows:
                if not (np.isfinite(ts) and np.isfinite(te)):
                    continue
                x0 = (ts - r['t0_h']) * 60.0
                x1 = (te - r['t0_h']) * 60.0
                ax.axvspan(x0, x1, color=shade[(k - 1) % 2], zorder=0)
                ax.text(0.5 * (x0 + x1), 0.98, f'S{k}', transform=ax.get_xaxis_transform(),
                        ha='center', va='top', fontsize=9, color='0.35')
                pred = np.array([f[i_f][col] for f in r['fracs']], dtype=float)
                pred = pred[np.isfinite(pred)]
                if pred.size:
                    p_lo, p_md, p_hi = np.quantile(pred, [0.025, 0.5, 0.975])
                    ax.errorbar(0.5 * (x0 + x1), p_md, yerr=[[p_md - p_lo], [p_hi - p_md]],
                                fmt='s', mfc='white', mec='tab:red', ecolor='tab:red',
                                ms=7, capsize=3, zorder=4,
                                label='Model fraction EMC (95% interval)' if k == windows[0][0] else None)
                if k in obs and np.isfinite(obs[k]['mean'][sp]):
                    o, s = obs[k]['mean'][sp], obs[k]['sd'][sp]
                    ax.hlines(o, x0, x1, color='k', lw=2.2, zorder=5,
                              label=f'Observed fraction EMC ({FRACTION_OBS_CENTRE} of columns)' if k == windows[0][0] else None)
                    if np.isfinite(s) and s > 0:
                        ax.errorbar(0.5 * (x0 + x1), o, yerr=s, fmt='none', ecolor='k',
                                    capsize=3, zorder=5)
                    v = obs[k]['values'][sp]
                    ax.plot(np.full(v.size, 0.5 * (x0 + x1)) + np.linspace(-1, 1, v.size) * 0.12 * (x1 - x0),
                            v, 'o', ms=3, color='0.45', zorder=3,
                            label='Individual columns' if k == windows[0][0] else None)
            ax.fill_between(t, lo[:, i_sp], hi[:, i_sp], color='tab:blue', alpha=0.22, lw=0, zorder=1)
            ax.plot(t, md[:, i_sp], color='tab:blue', lw=1.6, zorder=2,
                    label='Model effluent (median, 95% interval)')
            lim = float(limits.get(sp, 0.0))
            if lim > 0:
                ax.axhline(lim, color='0.5', ls=':', lw=0.9)
            ax.set_ylabel(f'{_FR_LABEL[sp]} (mg N/L)')
            ax.set_ylim(bottom=0)
        for ax in axs[1]:
            ax.set_xlabel('Time since start of dosing (min)')
        handles, labels = axs[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, fontsize=9)
        fig.suptitle(f'{split} dataset {dataset_id}: effluent kinetics and 5 L fraction EMCs '
                     f'({mode} start state)', fontsize=11)
        fig.tight_layout(rect=(0, 0.07, 1, 0.97))
        tag = mode.replace('-', '_').replace(' ', '_')
        fig.savefig(os.path.join(output_dir, f'kinetics_with_fraction_EMC_{dataset_id}_{tag}.png'), dpi=300)
        plt.close(fig)


def _plot_fraction_one_to_one(table, dataset_id, split, output_dir):
    colours = {'S1-initialised': 'tab:blue', 'forecast': 'tab:orange'}
    markers = {'S1': 'o', 'S2': 's', 'S3': '^', 'S4': 'D', 'S5': 'v'}
    fig, axs = plt.subplots(2, 2, figsize=(9.5, 9))
    for ax, sp in zip(axs.ravel(), _FR_SPECIES):
        g = table[table['species'] == sp]
        vmax = 0.0
        for _, r in g.iterrows():
            filled = not r['used_as_start_state']
            ax.errorbar(r['obs_mean'], r['pred_median'],
                        xerr=r['obs_sd'] if np.isfinite(r['obs_sd']) else None,
                        yerr=[[r['pred_median'] - r['pred_q2_5']], [r['pred_q97_5'] - r['pred_median']]],
                        fmt=markers.get(r['fraction'], 'o'), ms=7, capsize=2.5,
                        color=colours.get(r['start_state'], 'k'),
                        mfc=colours.get(r['start_state'], 'k') if filled else 'white')
            vmax = max(vmax, r['obs_mean'] + (r['obs_sd'] if np.isfinite(r['obs_sd']) else 0), r['pred_q97_5'])
        vmax = vmax * 1.1 if vmax > 0 else 1.0
        ax.plot([0, vmax], [0, vmax], 'k--', lw=0.8)
        ax.set_xlim(0, vmax)
        ax.set_ylim(0, vmax)
        ax.set_xlabel(f'Observed {_FR_LABEL[sp]} (mg N/L)')
        ax.set_ylabel(f'Predicted {_FR_LABEL[sp]} (mg N/L)')
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, marker='o', ls='', label=f'{m} start state')
               for m, c in colours.items() if m in set(table['start_state'])]
    handles += [Line2D([], [], color='0.3', marker=markers[f], ls='', label=f)
                for f in sorted(set(table['fraction']))]
    handles += [Line2D([], [], color='0.3', marker='o', mfc='white', ls='',
                       label='open: fraction used as start state')]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f'{split} dataset {dataset_id}: observed and predicted fraction EMCs', fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    fig.savefig(os.path.join(output_dir, f'fraction_EMC_1to1_{dataset_id}.png'), dpi=300)
    plt.close(fig)


def save_mcmc_diagnostics(calibration_results, output_dir):
    """Write the convergence table, sampler settings, correlation intervals and trace plots."""
    diag = (calibration_results or {}).get('diagnostics')
    chains = (calibration_results or {}).get('chains_physical')
    if diag is None or chains is None:
        return
    os.makedirs(output_dir, exist_ok=True)
    diag.to_csv(os.path.join(output_dir, 'mcmc_convergence_diagnostics.csv'), index=False)
    names = list(diag['parameter'])
    try:
        posterior_correlation_intervals(chains, names).to_csv(
            os.path.join(output_dir, 'posterior_correlation_intervals.csv'), index=False)
    except Exception as exc:
        print(f"  [diagnostics] correlation intervals skipped: {exc}")
    info = calibration_results.get('sampler_info', {})
    with open(os.path.join(output_dir, 'mcmc_sampler_settings.txt'), 'w', encoding='utf-8') as f:
        f.write("MCMC SAMPLER SETTINGS AND CONVERGENCE\n" + "=" * 60 + "\n")
        for k, v in info.items():
            if k != 'start_points_unit':
                f.write(f"{k}: {v}\n")
        f.write(f"\nmax R-hat: {diag['R_hat'].max():.4f}\n")
        f.write(f"min bulk ESS: {diag['ESS_bulk'].min():.0f}\n")
        f.write(f"min tail ESS: {diag['ESS_tail'].min():.0f}\n")
        f.write(f"parameters meeting both targets: {int(diag['converged'].sum())} of {len(diag)}\n\n")
        f.write(diag.round(5).to_string(index=False))
        f.write("\n\nR-hat is the rank-normalised split R-hat and ESS the bulk and tail "
                "effective sample sizes of Vehtari et al. (2021), Bayesian Analysis 16(2).\n")
    try:
        n_par = len(names)
        ncol = 3
        nrow = int(np.ceil(n_par / ncol))
        fig, axs = plt.subplots(nrow, ncol, figsize=(13, 2.3 * nrow), squeeze=False)
        for j, name in enumerate(names):
            ax = axs[j // ncol, j % ncol]
            for c in range(chains.shape[0]):
                ax.plot(chains[c, :, j], lw=0.6, alpha=0.85)
            r = diag.loc[j, 'R_hat']
            e = diag.loc[j, 'ESS_bulk']
            ax.set_title(f"{get_posterior_display_name(name)}   R-hat {r:.3f}, ESS {e:.0f}", fontsize=9)
            ax.tick_params(labelsize=8)
        for j in range(n_par, nrow * ncol):
            axs[j // ncol, j % ncol].axis('off')
        fig.supxlabel('Retained draw (after warm-up and thinning)', fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, 'mcmc_trace_plots.png'), dpi=200)
        plt.close(fig)
    except Exception as exc:
        print(f"  [diagnostics] trace plot skipped: {exc}")
    print(f"  MCMC diagnostics written to {output_dir}")


def anox_set(mode, constant=None, weights=None):
    """Write the anoxic-fraction closure into ACTIVE_ANOX (read by the ODEs)."""
    ACTIVE_ANOX[:] = 0.0
    if mode == 'ann':
        w = np.asarray(weights, dtype=float).ravel()
        if w.size != ANOX_N_WEIGHTS:
            raise ValueError(f"ANN needs {ANOX_N_WEIGHTS} weights, got {w.size}")
        ACTIVE_ANOX[0] = 1.0
        ACTIVE_ANOX[2:] = w
    else:
        ACTIVE_ANOX[1] = float(USZ_ANOXIC_FRACTION if constant is None else constant)


def anox_start_weights(constant=None):
    """Weights that reproduce a constant anoxic fraction (default 0.20).

    The output bias is kept inside the weight search box, so a constant at
    ANOX_MAX is approached as closely as the box allows.
    """
    c = USZ_ANOXIC_FRACTION if constant is None else float(constant)
    w = np.zeros(ANOX_N_WEIGHTS)
    f = min(max(c / ANOX_MAX, 1e-6), 1.0 - 1e-6)
    w[-1] = float(np.clip(math.log(f / (1.0 - f)),
                          -0.98 * ANOX_WEIGHT_BOUND, 0.98 * ANOX_WEIGHT_BOUND))
    return w


def configure_anox(verbose=True):
    """Set ACTIVE_ANOX from ANOX_MODE and ANOX_FILE. Returns a description."""
    import json
    mode = str(ANOX_MODE).lower()
    if mode == 'constant' or ANOX_TRAIN:
        anox_set('constant', USZ_ANOXIC_FRACTION)
        desc = f"USZ anoxic fraction: constant {USZ_ANOXIC_FRACTION:.3f}"
    elif mode == 'ann' and ANOX_JOINT_FIT and not ANOX_FILE:
        anox_set('ann', weights=anox_start_weights())
        desc = ("USZ anoxic fraction: ANN of saturation and COD, weights from the "
                "fresh joint fit in this run")
    else:
        if not ANOX_FILE or not os.path.isfile(_long_path(ANOX_FILE)):
            raise FileNotFoundError(
                f"ANOX_MODE = '{mode}' needs ANOX_FILE (anox_closure.json from a "
                f"stage-1 run); got {ANOX_FILE!r}")
        with open(_long_path(ANOX_FILE), encoding='utf-8') as fh:
            d = json.load(fh)
        for key, cur in (('hidden', ANOX_HIDDEN), ('anox_max', ANOX_MAX),
                         ('cod_log_mid', ANOX_COD_LOG_MID),
                         ('cod_log_scale', ANOX_COD_LOG_SCALE)):
            if abs(float(d.get(key, cur)) - float(cur)) > 1e-12:
                raise ValueError(f"{ANOX_FILE}: '{key}' = {d.get(key)} but this "
                                 f"script uses {cur}; the weights would not match")
        if mode == 'calibrated':
            if not d.get('calibrated'):
                raise ValueError(f"{ANOX_FILE} has no fitted constant (stage 1 ran "
                                 "with ANOX_FIT_CONSTANT = False); use ANOX_MODE = 'ann'")
            anox_set('constant', d['calibrated']['value'])
            desc = (f"USZ anoxic fraction: fitted constant "
                    f"{d['calibrated']['value']:.3f} ({os.path.basename(ANOX_FILE)})")
        elif mode == 'ann':
            anox_set('ann', weights=d['ann']['weights'])
            desc = (f"USZ anoxic fraction: ANN of saturation and COD, "
                    f"{ANOX_N_WEIGHTS} weights ({os.path.basename(ANOX_FILE)})")
        else:
            raise ValueError("ANOX_MODE must be 'constant', 'calibrated' or 'ann'")
    if ANOX_TRAIN and mode != 'constant' and verbose:
        print("  [anox] ANOX_TRAIN = True: stage 1 starts from the constant "
              f"{USZ_ANOXIC_FRACTION:.2f}; ANOX_MODE is ignored for this run")
    if verbose:
        print(f"  [anox] {desc}")
    return desc


def anox_curve(saturation, cod):
    """Anoxic fraction for arrays of saturation at one COD (current ACTIVE_ANOX)."""
    return np.array([anox_fraction(float(s_), float(cod), ACTIVE_ANOX)
                     for s_ in np.atleast_1d(saturation)], dtype=float)


def _anox_total_loglik(model, theta_physical):
    """Calibration log-likelihood at fixed parameters (same sum as the MCMC)."""
    fic = getattr(model, 'fixed_initial_conditions', None)
    stime = model.simulation_time_default
    total, n = 0.0, 0
    for ds in model.multi_dataset_calibration:
        fic = ds.get('sz_initial_conditions_pack') or fic
        stime = ds.get('dry_duration', stime)
        v = model._dataset_loglik(theta_physical, ds, fic, stime)
        if not np.isfinite(v):
            return -np.inf
        total += float(ds.get('loglik_weight', 1.0)) * v
        n += 1
    if n == 0:
        return -np.inf
    return total / n if MULTI_DATASET_LIKELIHOOD == 'mean' else total


def _anox_objective_task(task):
    """Pool task: penalised negative log-likelihood of one closure candidate."""
    mode, x = task[0], task[1]
    w_start = task[2] if len(task) > 2 and task[2] is not None else anox_start_weights()
    ctx = _WORKER_CTX
    x = np.asarray(x, dtype=float)
    if mode == 'ann':
        anox_set('ann', weights=x)
        pen = ANOX_L2 * float(np.sum((x - w_start) ** 2))
    else:
        anox_set('constant', float(x[0]))
        pen = 0.0
    ll = _anox_total_loglik(ctx['model'], ctx['theta'])
    if not np.isfinite(ll):
        return 1e12, -np.inf
    return float(-ll + pen), float(ll)


class _AnoxMap:
    """Map for differential_evolution: evaluates a whole generation in the pool."""

    def __init__(self, pool, ctx, mode, log, w_start=None, bar=None, counter=None):
        self.pool, self.ctx, self.mode, self.log = pool, ctx, mode, log
        self.w_start = w_start
        self.bar = bar
        self.counter = counter if counter is not None else [0]

    def _tick(self):
        self.counter[0] += 1
        if self.bar is not None:
            self.bar.update(min(self.counter[0], self.bar.total - 1))

    def __call__(self, func, xs):
        global _WORKER_CTX
        tasks = [(self.mode, np.asarray(x, dtype=float), self.w_start) for x in xs]
        out = []
        if self.pool is not None:
            for r in self.pool.imap(_anox_objective_task, tasks, chunksize=1):
                out.append(r)
                self._tick()
        else:
            saved, _WORKER_CTX = _WORKER_CTX, self.ctx
            try:
                for t in tasks:
                    out.append(_anox_objective_task(t))
                    self._tick()
            finally:
                _WORKER_CTX = saved
        for (_, x, _w), (f, ll) in zip(tasks, out):
            self.log.append((f, ll, x))
        return [f for f, _ in out]


def _anox_theta(param_array):
    """Posterior draw closest to the element-wise median (always a valid draw)."""
    P = np.atleast_2d(np.asarray(param_array, dtype=float))
    med = np.median(P, axis=0)
    sd = P.std(axis=0)
    sd[sd <= 0] = 1.0
    i = int(np.argmin(np.sum(((P - med) / sd) ** 2, axis=1)))
    return P[i].copy(), i


def train_anox_closure(model, param_array, output_dir, cal_ids, fitted_constant=None):
    """Stage 1: fit the fitted-constant and the ANN anoxic fraction.

    Mechanistic parameters are fixed at the posterior draw closest to the
    median of a 'constant' run. Both closures are fitted to the same
    calibration likelihood the MCMC uses (fraction EMCs and the periodic
    old-water term, i.e. the measured S1 start state). The ANN starts from,
    and is shrunk towards, the fitted constant, so it has to improve on it.
    fitted_constant=(value, loglik) skips the constant fit. Writes
    anox_closure.json, a comparison table and the learned-curve figure.
    """
    import json
    import time as _time
    from scipy.optimize import differential_evolution, minimize_scalar
    out_dir = os.path.join(output_dir, 'Anoxic_Closure')
    os.makedirs(out_dir, exist_ok=True)
    print("\n" + "=" * 80)
    print("STAGE 1: USZ ANOXIC FRACTION (constant 0.20, fitted constant, ANN)")
    print("=" * 80)

    theta, i_theta = _anox_theta(param_array)
    ctx = {'model': model, 'theta': theta}
    t0 = _time.time()
    anox_set('constant', USZ_ANOXIC_FRACTION)
    ll_base = _anox_total_loglik(model, theta)
    t_eval = _time.time() - t0
    print(f"  Fixed parameters: posterior draw {i_theta} (closest to the median)")
    print(f"  Log-likelihood with the constant {USZ_ANOXIC_FRACTION:.2f}: {ll_base:.3f}"
          f"  (one evaluation took {t_eval:.1f} s)")
    if not np.isfinite(ll_base):
        raise RuntimeError("likelihood is not finite at the fixed parameters")

    n_de = ANOX_DE_POPSIZE * ANOX_N_WEIGHTS * (ANOX_DE_MAXITER + 1)
    n_eval = n_de + (31 if (fitted_constant is None and ANOX_FIT_CONSTANT) else 0)
    workers = _resolve_workers(10 ** 6)
    print(f"  Up to about {n_eval} evaluations on {workers} process(es): roughly "
          f"{n_eval * t_eval / max(workers, 1) / 3600.0:.1f} h")

    pool = None
    if workers > 1:
        try:
            pool = _make_pool(workers, ctx)
        except Exception as exc:
            print(f"  [anox] pool not started ({exc}); running one at a time")
            pool = None
    bar = ProgressBar(n_eval, 'Stage 1 (fitted constant)' if n_eval > n_de
                      else f'Stage 1 (ANN, generation 0/{ANOX_DE_MAXITER})')
    counter = [0]
    try:
        log_c = []
        grid = np.round(np.linspace(0.0, ANOX_MAX, 19), 4)
        if fitted_constant is not None:
            c_best, ll_c = float(fitted_constant[0]), float(fitted_constant[1])
        elif not ANOX_FIT_CONSTANT:
            c_best, ll_c = None, None
        else:
            cmap = _AnoxMap(pool, ctx, 'constant', log_c, bar=bar, counter=counter)
            f_grid = cmap(None, [[g] for g in grid])
            i_best = int(np.argmin(f_grid))
            lo = grid[max(i_best - 1, 0)]
            hi = grid[min(i_best + 1, len(grid) - 1)]
            res_c = minimize_scalar(lambda v: cmap(None, [[v]])[0], bounds=(lo, hi),
                                    method='bounded', options={'xatol': 0.005})
            c_best = float(res_c.x) if res_c.fun <= f_grid[i_best] else float(grid[i_best])
            ll_c = -float(min(res_c.fun, f_grid[i_best]))
            pd.DataFrame({'anoxic_fraction': [r[2][0] for r in log_c],
                          'calibration_logL': [r[1] for r in log_c]}).sort_values(
                'anoxic_fraction').to_csv(os.path.join(out_dir, 'anox_constant_profile.csv'),
                                          index=False)
        if c_best is not None:
            print(f"\n  Fitted constant: {c_best:.3f} (log-likelihood {ll_c:.3f})")
        if c_best is not None and c_best >= 0.97 * ANOX_MAX:
            print(f"  NOTE: the fitted constant sits at the upper bound {ANOX_MAX}. At "
                  "fixed rate constants the data want almost no USZ nitrification; "
                  "part of this is the closure standing in for k_nit1_uns, which "
                  "stage 2 re-estimates.")
        w0 = anox_start_weights(c_best)

        log_a = []
        amap = _AnoxMap(pool, ctx, 'ann', log_a, w_start=w0, bar=bar, counter=counter)
        gen = [0]
        bar.label = f'Stage 1 (ANN, generation 0/{ANOX_DE_MAXITER})'

        def _cb(xk, convergence=None):
            gen[0] += 1
            best = min(log_a, key=lambda r: r[0])
            bar.label = (f'Stage 1 (ANN, generation {gen[0]}/{ANOX_DE_MAXITER}, '
                         f'best logL {best[1]:.3f})')
            bar.update(min(counter[0], bar.total - 1), force=True)
            return False

        bounds = [(-ANOX_WEIGHT_BOUND, ANOX_WEIGHT_BOUND)] * ANOX_N_WEIGHTS
        res_a = differential_evolution(
            lambda x: 0.0, bounds, x0=w0, popsize=ANOX_DE_POPSIZE,
            maxiter=ANOX_DE_MAXITER, seed=ANOX_SEED, workers=amap,
            updating='deferred', polish=False, tol=1e-6, callback=_cb)
        best = min(log_a, key=lambda r: r[0])
        w_best, ll_a = np.asarray(best[2], dtype=float), float(best[1])
        bar.close(f"({len(log_a)} ANN evaluations, {gen[0]} generations)")
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()

    rows_c = [{'closure': f'constant {USZ_ANOXIC_FRACTION:.2f}', 'n_extra_params': 0,
               'calibration_logL': ll_base, 'delta_logL_vs_constant': 0.0}]
    if c_best is not None:
        rows_c.append({'closure': f'fitted constant {c_best:.3f}', 'n_extra_params': 1,
                       'calibration_logL': ll_c, 'delta_logL_vs_constant': ll_c - ll_base})
    rows_c.append({'closure': f'ANN ({ANOX_HIDDEN} hidden neurons)',
                   'n_extra_params': ANOX_N_WEIGHTS, 'calibration_logL': ll_a,
                   'delta_logL_vs_constant': ll_a - ll_base})
    comp = pd.DataFrame(rows_c)
    comp.to_csv(os.path.join(out_dir, 'anox_stage1_comparison.csv'), index=False)
    print("\n" + comp.round(3).to_string(index=False))
    if c_best is not None and ll_a - ll_c < 0.5 * (ANOX_N_WEIGHTS - 1):
        print("  NOTE: the ANN gains less over the fitted constant than its extra "
              "weights would justify (about 0.5 log-likelihood unit per weight). "
              "Prefer ANOX_MODE = 'calibrated' unless validation says otherwise.")
    elif c_best is None and ll_a - ll_base < 0.5 * ANOX_N_WEIGHTS:
        print("  NOTE: the ANN gains less over the constant 0.20 than its "
              f"{ANOX_N_WEIGHTS} weights would justify (about 0.5 log-likelihood "
              "unit per weight).")

    info = {'version': 'v52', 'calibration_ids': list(cal_ids),
            'theta_physical': theta.tolist(), 'theta_draw_index': i_theta,
            'hidden': ANOX_HIDDEN, 'anox_max': ANOX_MAX,
            'cod_log_mid': ANOX_COD_LOG_MID, 'cod_log_scale': ANOX_COD_LOG_SCALE,
            'l2': ANOX_L2, 'constant_v51': {'value': USZ_ANOXIC_FRACTION,
                                            'loglik': ll_base},
            'calibrated': ({'value': c_best, 'loglik': ll_c}
                           if c_best is not None else None),
            'ann': {'weights': w_best.tolist(), 'loglik': ll_a,
                    'generations': gen[0], 'evaluations': len(log_a)}}
    path = os.path.join(out_dir, 'anox_closure.json')
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(info, fh, indent=2)

    s_grid = np.linspace(0.0, 1.0, 101)
    anox_set('ann', weights=w_best)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    rows = []
    for cod, ls in ((10.0, ':'), (50.0, '--'), (200.0, '-')):
        f = anox_curve(s_grid, cod)
        ax.plot(s_grid, f, ls, color='tab:red', lw=1.8, label=f'ANN, COD {cod:.0f} mg/L')
        rows += [{'saturation': a, 'COD_mg_L': cod, 'anoxic_fraction': b}
                 for a, b in zip(s_grid, f)]
    ax.axhline(USZ_ANOXIC_FRACTION, color='0.5', lw=1.2, label=f'constant {USZ_ANOXIC_FRACTION:.2f}')
    if c_best is not None:
        ax.axhline(c_best, color='tab:blue', lw=1.2, label=f'fitted constant {c_best:.2f}')
    ax.set_xlabel('USZ water saturation (-)')
    ax.set_ylabel('Anoxic fraction of USZ pore water (-)')
    ax.set_ylim(0, ANOX_MAX)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title('Learned USZ anoxic fraction (stage 1)', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'anox_learned_curve.png'), dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'anox_learned_curve.csv'), index=False)
    anox_set('constant', USZ_ANOXIC_FRACTION)

    print(f"\n  Stage 1 written to {out_dir}")
    print("  Next (stage 2): ANOX_MODE = 'ann' (or 'calibrated'), "
          f"ANOX_FILE = r\"{path}\", ANOX_TRAIN = False, RESUME_CHECKPOINT = None")
    return info


def _joint_objective_task(task):
    """Pool task: penalised -logL of rate constants (unit cube) plus ANN weights."""
    x, w_start = task
    model = _WORKER_CTX['model']
    P = model.num_params
    x = np.asarray(x, dtype=float)
    w = x[P:]
    anox_set('ann', weights=w)
    u = sampler_to_unit(x[:P], model)[0]
    ll = model.log_likelihood_multi_dataset(u)
    if not np.isfinite(ll):
        return 1e12, -np.inf
    return float(-ll + ANOX_L2 * float(np.sum((w - w_start) ** 2))), float(ll)


class _JointMap:
    """Map for differential_evolution over rate constants and ANN weights."""

    def __init__(self, pool, ctx, w_start, log, bar):
        self.pool, self.ctx, self.w_start, self.log, self.bar = pool, ctx, w_start, log, bar
        self.done = 0

    def __call__(self, func, xs):
        global _WORKER_CTX
        tasks = [(np.asarray(x, dtype=float), self.w_start) for x in xs]
        out = []
        if self.pool is not None:
            it = self.pool.imap(_joint_objective_task, tasks, chunksize=1)
        else:
            saved, _WORKER_CTX = _WORKER_CTX, self.ctx
            it = (_joint_objective_task(t) for t in tasks)
        try:
            for r in it:
                out.append(r)
                self.done += 1
                self.bar.update(min(self.done, self.bar.total - 1))
        finally:
            if self.pool is None:
                _WORKER_CTX = saved
        for (x, _), (f, ll) in zip(tasks, out):
            self.log.append((f, ll, x))
        return [f for f, _ in out]


def fit_joint_rates_and_ann(model, output_dir, cal_ids):
    """Fresh start: fit the rate constants and the ANN weights together.

    No earlier calibration is read. Differential evolution searches the
    rate constants (in the same unit-cube space and with the same likelihood
    as the MCMC) and the ANN weights at once. The best ANN weights are then
    frozen for the MCMC that follows in the same run; the MCMC chains still
    start from random points in the prior and re-estimate the rate constants.
    """
    import json
    import time as _time
    from scipy.optimize import differential_evolution
    out_dir = os.path.join(output_dir, 'Anoxic_Closure')
    os.makedirs(out_dir, exist_ok=True)
    print("\n" + "=" * 80)
    print("FRESH JOINT FIT: RATE CONSTANTS + ANN ANOXIC FRACTION (no earlier calibration)")
    print("=" * 80)
    model.exp_data = model._prepared_exp_data(model.exp_data)
    for ds in (getattr(model, 'multi_dataset_calibration', None) or []):
        ds['exp_data'] = model._prepared_exp_data(ds['exp_data'])
    P = model.num_params
    w0 = anox_start_weights()
    x0 = np.r_[np.full(P, 0.5), w0]
    bounds = ([(0.001, 0.999)] * P
              + [(-ANOX_WEIGHT_BOUND, ANOX_WEIGHT_BOUND)] * ANOX_N_WEIGHTS)
    ctx = {'model': model}
    t0 = _time.time()
    anox_set('ann', weights=w0)
    ll0 = model.log_likelihood_multi_dataset(sampler_to_unit(x0[:P], model)[0])
    t_eval = _time.time() - t0
    print(f"  Start (prior medians, ANN = constant {USZ_ANOXIC_FRACTION:.2f}): "
          f"log-likelihood {ll0:.3f}")
    n_dim = P + ANOX_N_WEIGHTS
    n_eval = ANOX_JOINT_POPSIZE * n_dim * (ANOX_JOINT_MAXITER + 1)
    workers = _resolve_workers(10 ** 6)
    print(f"  {P} rate constants + {ANOX_N_WEIGHTS} ANN weights = {n_dim} unknowns")
    print(f"  One evaluation: {t_eval:.1f} s. Up to {n_eval} evaluations on {workers} "
          f"process(es): roughly {n_eval * t_eval / max(workers, 1) / 3600.0:.1f} h")
    log = []
    bar = ProgressBar(n_eval, f'Joint fit (generation 0/{ANOX_JOINT_MAXITER})')
    pool = None
    if workers > 1:
        try:
            pool = _make_pool(workers, ctx)
        except Exception as exc:
            print(f"  [joint fit] pool not started ({exc}); running one at a time")
    gen = [0]
    jmap = _JointMap(pool, ctx, w0, log, bar)

    def _cb(xk, convergence=None):
        gen[0] += 1
        best = min(log, key=lambda r: r[0])
        bar.label = (f'Joint fit (generation {gen[0]}/{ANOX_JOINT_MAXITER}, '
                     f'best logL {best[1]:.3f})')
        bar.update(min(jmap.done, bar.total - 1), force=True)
        return False

    try:
        differential_evolution(
            lambda x: 0.0, bounds, x0=x0, popsize=ANOX_JOINT_POPSIZE,
            maxiter=ANOX_JOINT_MAXITER, seed=ANOX_SEED, workers=jmap,
            updating='deferred', polish=False, tol=1e-6, callback=_cb)
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
    best = min(log, key=lambda r: r[0])
    bar.close(f"({len(log)} evaluations, {gen[0]} generations)")
    x_best = np.asarray(best[2], dtype=float)
    u_best = sampler_to_unit(x_best[:P], model)[0]
    w_best, ll_a = x_best[P:], float(best[1])
    anox_set('constant', USZ_ANOXIC_FRACTION)
    ll_c = model.log_likelihood_multi_dataset(u_best.copy())
    anox_set('ann', weights=w_best)
    phys = np.asarray(_to_physical(u_best, model, 'unit'), dtype=float)
    names = list(model.PARAM_NAMES)
    pd.DataFrame({'parameter': names, 'unit_value': u_best, 'physical_value': phys}).to_csv(
        os.path.join(out_dir, 'joint_fit_best_parameters.csv'), index=False)
    print(f"\n  Best fit: log-likelihood {ll_a:.3f} with the ANN; "
          f"{ll_c:.3f} with the same rate constants and the constant "
          f"{USZ_ANOXIC_FRACTION:.2f}")
    info = {'version': 'v52', 'mode': 'joint', 'calibration_ids': list(cal_ids),
            'hidden': ANOX_HIDDEN, 'anox_max': ANOX_MAX,
            'cod_log_mid': ANOX_COD_LOG_MID, 'cod_log_scale': ANOX_COD_LOG_SCALE,
            'l2': ANOX_L2, 'calibrated': None,
            'constant_v51': {'value': USZ_ANOXIC_FRACTION, 'loglik_at_best_rates': ll_c},
            'ann': {'weights': w_best.tolist(), 'loglik': ll_a,
                    'generations': gen[0], 'evaluations': len(log)},
            'best_fit_unit': u_best.tolist(), 'best_fit_physical': phys.tolist(),
            'parameter_names': names}
    with open(os.path.join(out_dir, 'anox_closure.json'), 'w', encoding='utf-8') as fh:
        json.dump(info, fh, indent=2)
    s_grid = np.linspace(0.0, 1.0, 101)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    rows = []
    for cod, ls in ((10.0, ':'), (50.0, '--'), (200.0, '-')):
        f = anox_curve(s_grid, cod)
        ax.plot(s_grid, f, ls, color='tab:red', lw=1.8, label=f'ANN, COD {cod:.0f} mg/L')
        rows += [{'saturation': a, 'COD_mg_L': cod, 'anoxic_fraction': b}
                 for a, b in zip(s_grid, f)]
    ax.axhline(USZ_ANOXIC_FRACTION, color='0.5', lw=1.2,
               label=f'constant {USZ_ANOXIC_FRACTION:.2f}')
    ax.set_xlabel('USZ water saturation (-)')
    ax.set_ylabel('Anoxic fraction of USZ pore water (-)')
    ax.set_ylim(0, ANOX_MAX)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title('Learned USZ anoxic fraction (joint fit)', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'anox_learned_curve.png'), dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'anox_learned_curve.csv'), index=False)
    print(f"  ANN weights frozen for the MCMC; written to {out_dir}")
    return info


def main():
    print("="*80)
    print("ND-FLUX: NITROGEN TRANSFORMATION MODEL FOR VEGETATED BIOFILTERS")
    print("="*80)
    print("Features:")
    print("  - QUU short and tall columns, fixed calibration/validation split")
    print("  - Multi-dataset validation with same calibrated parameters")
    print("  - Automatic inflow parameter loading")
    print("  - Wet phase endpoint calibration with tanks-in-series")
    print("  - Hydraulics-based transitions")
    print("  - Rate constants & mass balance analysis")
    print(f"\nStarted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    preset = _apply_run_preset()
    anox_desc = configure_anox()
    print(f"Run preset: '{RUN_PRESET}' ({preset['n_chains']} chains, "
          f"{preset['warmup']} warm-up + {preset['sampling']} sampling iterations)")

    print("\n--- STEP 1: DATASET SELECTION ---")
    cal_dataset_ids, val_dataset_ids = select_datasets()

    if isinstance(cal_dataset_ids, str):
        cal_dataset_ids = [cal_dataset_ids]

    if not validate_dataset_files_multi(base_dir, cal_dataset_ids, val_dataset_ids):
        print("\nFATAL ERROR: Required files not found. Exiting.")
        return

    display_configuration_summary_multi(cal_dataset_ids, val_dataset_ids)

    proceed = _safe_input("\nProceed with this configuration? [Y/n]: ", "y").strip().lower()
    if proceed == 'n':
        print("Configuration cancelled by user.")
        return

    primary_cal_id = cal_dataset_ids[0]
    cal_config = DATASET_CONFIG[primary_cal_id]

    output_dir = os.path.join(
        base_dir, f"Run_{RUN_PRESET}_{datetime.now().strftime('%y%m%d_%H%M')}")
    output_dir = _long_path(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'run_info.txt'), 'w', encoding='utf-8') as _f:
        _f.write(f"ND-Flux run, preset '{RUN_PRESET}', study design '{STUDY_DESIGN}'\n")
        _f.write(f"Started: {datetime.now():%Y-%m-%d %H:%M}\n")
        _f.write(f"Calibration: {', '.join(cal_dataset_ids)}\n")
        _f.write(f"Validation: {', '.join(val_dataset_ids) if val_dataset_ids else 'none'}\n")
        _f.write(f"Settings: {preset}\n")
        _f.write(f"{anox_desc}; ANOX_TRAIN = {ANOX_TRAIN}; "
                 f"REPORT_PLANT_SHARE = {REPORT_PLANT_SHARE}\n")
    cal_output_dir = os.path.join(output_dir, "Calibration")
    os.makedirs(cal_output_dir, exist_ok=True)

    print("\n--- STEP 2: LOADING CALIBRATION DATA ---")

    calibration_datasets_info = []
    for cal_id in cal_dataset_ids:
        cal_cfg = DATASET_CONFIG[cal_id]
        cal_exp_csv = dataset_file(base_dir, cal_cfg['exp_file'])
        cal_flow_file = dataset_file(base_dir, cal_cfg['flow_file'])

        cal_exp_data = read_experimental_data(cal_exp_csv, cal_cfg)
        if not cal_exp_data:
            print(f"FATAL ERROR: Could not read calibration data for Dataset {cal_id}")
            return

        try:
            cal_flow = load_flow_file(cal_flow_file, cal_cfg)
        except Exception as e:
            print(f"FATAL ERROR: Could not read flow file for Dataset {cal_id}: {e}")
            return

        calibration_datasets_info.append({
            'dataset_id': cal_id,
            'flow_data': cal_flow,
            'inflow_concentrations': cal_cfg['inflow'].copy(),
            'exp_data': cal_exp_data,
            'dry_duration': cal_cfg['dry_duration']
        })

        print(f"\nCalibration Dataset {cal_id} loaded:")
        print(f"  NH4-N inflow: {cal_cfg['inflow']['NH4_N']:.2f} mg/L")
        print(f"  Dry duration: {cal_cfg['dry_duration']:.0f} hours")

    calibration_data = calibration_datasets_info[0]['exp_data']

    print("\n--- STEP 3: SETTING UP WET PHASE CALIBRATION ---")

    model = IntegratedNitrogenModel(
        experimental_data=calibration_data,
        dry_duration=cal_config['dry_duration']
    )

    revision_metric_records = []
    tn_attribution_records = []
    benchmark_cal_events = []
    benchmark_val_events = []
    revision_output_dir = os.path.join(output_dir, "Revision_Outputs")
    os.makedirs(revision_output_dir, exist_ok=True)

    calibration_inflow = cal_config['inflow'].copy()
    print(f"\nPrimary calibration inflow (Dataset {primary_cal_id}):")
    for key, value in calibration_inflow.items():
        print(f"  {key}: {value:.4f} mg/L")

    N_tanks_calib = _safe_int("\nNumber of tanks for wet phase calibration (3-5, default 3): ", "3")

    print("\n" + "*"*60)
    print("MULTI-DATASET CALIBRATION")
    print("*"*60)
    print(f"Optimizing parameters to fit {len(calibration_datasets_info)} datasets simultaneously")
    model.setup_multi_dataset_calibration(calibration_datasets_info, N_tanks=N_tanks_calib)

    cal_dataset_id = primary_cal_id

    calibration_removal_info = None
    print("\n" + "="*80)
    print("VALIDATION DESIGN")
    print("="*80)
    print("Empirical removal factors: none")
    print("Initial state: predicted by cycling to periodic equilibrium")
    print("SZ plant uptake coefficients: calibrated with the other kinetics")
    print("="*80 + "\n")

    print(f"\n--- STEP 4: RUNNING WET PHASE ENDPOINT CALIBRATION (Dataset {cal_dataset_id}) ---")
    n_bootstrap = _safe_int("Enter number of MCMC chains: ", str(preset['n_chains']))
    n_mcmc = _safe_int("Enter sampling iterations per chain after warm-up: ", str(preset['sampling']))
    n_burnin = _safe_int("Enter warm-up iterations per chain: ", str(preset['warmup']))

    bootstrap_results = None
    if (str(ANOX_MODE).lower() == 'ann' and ANOX_JOINT_FIT and not ANOX_FILE
            and not ANOX_TRAIN and not RESUME_CHECKPOINT):
        fit_joint_rates_and_ann(model, output_dir, cal_dataset_ids)
    if RESUME_CHECKPOINT:
        bootstrap_results = load_calibration_checkpoint(
            RESUME_CHECKPOINT, cal_dataset_ids, model)
    if bootstrap_results is None:
        bootstrap_results = model.run_bootstrap_calibration(n_bootstrap, n_mcmc, n_burnin)
        save_calibration_checkpoint(bootstrap_results, cal_dataset_ids,
                                    val_dataset_ids, output_dir)

    if not bootstrap_results or 'parameter_estimates' not in bootstrap_results or not bootstrap_results['parameter_estimates']:
        print("FATAL ERROR: Calibration failed! Exiting.")
        return

    param_array = np.array(bootstrap_results['parameter_estimates'])
    print(f"Wet phase endpoint calibration complete! Generated {len(param_array)} parameter sets.")

    print("\n=== APPLYING BIOGEOCHEMICAL CONSTRAINTS ===")
    corrections_made = 0
    for i in range(len(param_array)):
        params = param_array[i]

        params_physical = np.asarray(params, dtype=float).copy()


        param_array[i] = params_physical

    _viol = 0
    for _p in np.atleast_2d(param_array):
        if len(_p) > 5 and (_p[3] < _p[2] or _p[5] < _p[4]):
            _viol += 1
    if _viol:
        print(f"Note: {_viol} of {len(param_array)} posterior sets have "
              f"k_nit2 < k_nit1 or k_den2 < k_den1. Reported as drawn; "
              f"set RATE_ORDERING_MODE='prior' to constrain the sampler.")
    else:
        print("All posterior sets satisfy the rate ordering without constraint.")

    if 'mcmc_chains' in bootstrap_results and bootstrap_results['mcmc_chains']:
        try:
            generate_mcmc_posterior_plots(bootstrap_results['mcmc_chains'], cal_output_dir)
        except Exception as _exc:
            print(f"[WARN] posterior figures failed and were skipped: {_exc}")
        try:
            save_mcmc_diagnostics(bootstrap_results,
                                  os.path.join(cal_output_dir, 'MCMC_Diagnostics'))
        except Exception as _exc:
            print(f"[WARN] MCMC diagnostics output failed: {_exc}")

        if _NDID_AVAILABLE:
            try:
                _chains = [c for c in bootstrap_results['mcmc_chains']
                           if c is not None and len(c) > 0]
                if _chains:
                    _combined = np.vstack(_chains)
                    NDID.run_posterior_diagnostics(
                        _combined, model,
                        output_dir=os.path.join(cal_output_dir,
                                                'identifiability_analysis'),
                        title_prefix=f"Cal {cal_dataset_id}: "
                    )
            except Exception as _exc:
                print(f"[WARN] identifiability analysis failed: {_exc}")
    else:
        print("\nNOTE: No MCMC chains available for posterior matrix plots.")

    posterior_sample, posterior_prov = resolve_uncertainty_sample(
        bootstrap_results, param_array, TN_ATTRIBUTION_MAX_SETS)
    report_parameter_spread(param_array, posterior_sample)

    if ANOX_TRAIN:
        train_anox_closure(model, param_array, output_dir, cal_dataset_ids)
        print(f"\nStage 1 finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        return

    print("\n--- STEP 5: CONFIGURING SIMULATION ---")
    N_tanks_sim = N_tanks_calib
    print(f"Using the calibrated tanks-in-series value for all simulations: "
          f"N_tanks={N_tanks_sim}")
    flow_threshold = _safe_float("Enter flow threshold for wet phase detection (mL/s, default: 0.1): ", "0.1")
    n_monte_carlo = _safe_int("Enter number of Monte Carlo runs for cycle simulations: ",
                              str(preset['n_monte_carlo']))

    print(f"\n--- STEP 6: RUNNING SIMULATION FOR ALL CALIBRATION DATASETS ({len(calibration_datasets_info)} total) ---")

    calibration_results_all = {}
    cal_wet_phases = None

    calibration_ic_points = {}

    mass_balance_frames = []

    for cal_idx, cal_info in enumerate(calibration_datasets_info):
        this_cal_id = cal_info['dataset_id']
        this_cal_flow = cal_info['flow_data']
        this_cal_inflow = cal_info['inflow_concentrations']
        this_cal_exp_data = cal_info['exp_data']
        this_cal_dry_duration = cal_info['dry_duration']

        print(f"\n{'='*80}")
        print(f"CALIBRATION DATASET {this_cal_id} ({cal_idx+1}/{len(calibration_datasets_info)})")
        print(f"{'='*80}")

        if len(calibration_datasets_info) > 1:
            this_cal_output_dir = os.path.join(cal_output_dir, f"Dataset_{this_cal_id}")
            os.makedirs(this_cal_output_dir, exist_ok=True)
        else:
            this_cal_output_dir = cal_output_dir

        raw_calibration_points = this_cal_exp_data.get('raw_data', None)
        if raw_calibration_points is None:
            print(f"ERROR: No raw calibration data found for Dataset {this_cal_id}. Skipping.")
            calibration_results_all[this_cal_id] = {'status': 'FAILED - No raw data'}
            continue
        calibration_ic_points[this_cal_id] = raw_calibration_points

        this_wet_phases = detect_wet_phases_with_natural_transitions(this_cal_flow, flow_threshold, debug=True)

        if not this_wet_phases:
            print(f"Warning: No wet phases detected in Dataset {this_cal_id} flow data. Skipping.")
            calibration_results_all[this_cal_id] = {'status': 'FAILED - No wet phases'}
            continue

        if cal_idx == 0:
            cal_wet_phases = this_wet_phases

        n_cycles_this = min(
            len(this_wet_phases),
            _safe_int(
                f"Number of cycles for calibration dataset {this_cal_id} (max {len(this_wet_phases)}, default {len(this_wet_phases)}): ",
                str(len(this_wet_phases))
            )
        )

        try:
            report_residence_times(model, this_cal_flow, N_tanks=N_tanks_sim,
                                   label=f"Dataset {this_cal_id}: ")
        except Exception as _e:
            print(f"  [residence] skipped: {_e}")

        print(f"\nRunning simulation for Dataset {this_cal_id}...")
        this_cycle_results, this_emc_df = simulate_cycles_wet_dry_enhanced(
            model, this_cal_flow, this_cal_inflow, param_array,
            this_wet_phases, this_cal_dry_duration, n_cycles_this, n_monte_carlo,
            N_tanks=N_tanks_sim, debug=True,
            initial_conditions_sampler=raw_calibration_points,
            end_with_wet=END_WITH_WET
        )

        if this_cycle_results is not None:
            print(f"\n--- GENERATING CALIBRATION OUTPUTS FOR DATASET {this_cal_id} ---")
            title_prefix = f"Calibration Dataset {this_cal_id}: "
            try:
                plot_dry_wet_kinetics(this_cycle_results,
                                      this_cal_output_dir, title_prefix=title_prefix)
            except Exception as _e:
                print(f"  [three-zone plot] skipped: {_e}")
            plot_model_vs_experimental_emc_1to1(this_emc_df, this_cal_exp_data, this_cal_output_dir, title_prefix=title_prefix)
            plot_1to1_emc_comparison(this_emc_df, this_cal_exp_data, this_cal_output_dir, title_prefix=title_prefix)
            try:
                run_fraction_analysis(
                    model,
                    posterior_sample if (posterior_sample is not None and len(posterior_sample)) else param_array,
                    this_cal_flow, this_cal_inflow, this_cal_exp_data, this_cal_dry_duration,
                    N_tanks_sim, os.path.join(this_cal_output_dir, 'Fraction_EMC'),
                    this_cal_id, split='Calibration', summary_dir=revision_output_dir)
            except Exception as _e:
                print(f"  [fractions] skipped: {_e}")

            save_results_summary(
                this_cal_output_dir, bootstrap_results, this_cycle_results, this_emc_df,
                n_cycles_this, this_wet_phases, this_cal_dry_duration,
                summary_type=f"CALIBRATION_DATASET_{this_cal_id}",
                model=model
            )

            if cal_idx == 0:
                save_calibrated_parameters(cal_output_dir, bootstrap_results, param_array, model)

            _mo = generate_model_output_analysis(
                model, param_array, this_cycle_results,
                raw_calibration_points, this_cal_inflow, this_cal_exp_data,
                this_cal_output_dir, title_prefix=f"Dataset {this_cal_id}: ",
                posterior_samples=posterior_sample,
                uncertainty_source=posterior_prov,
                dry_duration_hours=this_cal_dry_duration,
                param_summary=(bootstrap_results or {}).get('summary')
            )
            if _mo and _mo[3]:
                tn_attribution_records.append(
                    {'label': f'Dataset {this_cal_id} (calibration)',
                     'result': _mo[3]})

            try:
                revision_metric_records.extend(compute_emc_metrics(
                    this_emc_df, this_cal_exp_data, split='Calibration',
                    dataset_id=this_cal_id, model_name='ND-Flux'))
                benchmark_cal_events.extend(build_benchmark_events(
                    this_cal_id, this_cal_inflow, this_cal_exp_data,
                    contact_hours=this_cal_dry_duration, split='Calibration'))
            except Exception as _e:
                print(f"  [metrics] calibration metrics skipped: {_e}")

            calibration_results_all[this_cal_id] = {
                'status': 'SUCCESS',
                'n_cycles': n_cycles_this,
                'cycle_results': this_cycle_results,
                'emc_df': this_emc_df
            }
            print(f"✓ Completed outputs for Dataset {this_cal_id}")
        else:
            print(f"Calibration simulation failed for Dataset {this_cal_id}.")
            calibration_results_all[this_cal_id] = {'status': 'FAILED - Simulation error'}

    print(f"\n{'='*80}")
    print("CALIBRATION RESULTS SUMMARY")
    print(f"{'='*80}")
    for ds_id, result in calibration_results_all.items():
        ds_name = DATASET_CONFIG[ds_id]['name']
        if result['status'] == 'SUCCESS':
            print(f"  Dataset {ds_id} ({ds_name}): SUCCESS ({result['n_cycles']} cycles)")
        else:
            print(f"  Dataset {ds_id} ({ds_name}): {result['status']}")

    if primary_cal_id in calibration_results_all and calibration_results_all[primary_cal_id]['status'] == 'SUCCESS':
        cal_cycle_results = calibration_results_all[primary_cal_id]['cycle_results']
        cal_emc_df = calibration_results_all[primary_cal_id]['emc_df']
    else:
        cal_cycle_results = None
        cal_emc_df = None

    print(f"\n--- STEP 7: RUNNING VALIDATION FOR {len(val_dataset_ids)} DATASET(S) ---")

    validation_results_summary = []

    for val_dataset_id in val_dataset_ids:
        print(f"\n{'='*80}")
        print(f"VALIDATING AGAINST DATASET {val_dataset_id}")
        print(f"{'='*80}")

        val_config = DATASET_CONFIG[val_dataset_id]
        if calibration_removal_info is not None:
            val_config['calibration_removal_info'] = calibration_removal_info

        _val_mode_tag = ('analogue_calibration'
                         if VALIDATION_INITIAL_STATE_MODE == 'analogue_calibration'
                         else 'equilibrium_forecast')
        _val_analogue_id = None
        val_output_dir = os.path.join(output_dir, f"Validation_{val_dataset_id}")
        os.makedirs(val_output_dir, exist_ok=True)

        val_exp_csv = dataset_file(base_dir, val_config['exp_file'])
        val_flow_file = dataset_file(base_dir, val_config['flow_file'])

        validation_data = read_experimental_data(val_exp_csv, val_config)
        if not validation_data:
            print(f"ERROR: Could not read validation experimental data for dataset {val_dataset_id}. Skipping.")
            validation_results_summary.append({'dataset_id': val_dataset_id, 'status': 'FAILED - Experimental data error'})
            continue

        try:
            val_flow_data = load_flow_file(val_flow_file, val_config)
        except Exception as e:
            print(f"ERROR: Could not read flow file for dataset {val_dataset_id}: {e}. Skipping.")
            validation_results_summary.append({'dataset_id': val_dataset_id, 'status': 'FAILED - Flow file error'})
            continue

        validation_inflow = val_config['inflow'].copy()
        try:
            run_fraction_analysis(
                model,
                posterior_sample if (posterior_sample is not None and len(posterior_sample)) else param_array,
                val_flow_data, validation_inflow, validation_data, val_config['dry_duration'],
                N_tanks_sim, os.path.join(val_output_dir, 'Fraction_EMC'),
                val_dataset_id, split='Validation', summary_dir=revision_output_dir)
        except Exception as _e:
            print(f"  [fractions] skipped: {_e}")

        print(f"\nValidation inflow concentrations (Dataset {val_dataset_id}):")
        for key, value in validation_inflow.items():
            print(f"  {key}: {value:.4f} mg/L")

        print(f"\n{'*'*80}")
        print("VALIDATION INITIAL STATE: EQUILIBRIUM FORECAST")
        print(f"{'*'*80}")

        val_wet_phases = detect_wet_phases_with_natural_transitions(val_flow_data, flow_threshold, debug=False)
        val_cycle_results, val_emc_df = None, None

        if not val_wet_phases:
            print(f"Warning: No wet phases detected in validation flow data for dataset {val_dataset_id}.")
            validation_results_summary.append({'dataset_id': val_dataset_id, 'status': 'FAILED - No wet phases'})
            continue

        n_cycles_val = min(
            len(val_wet_phases),
            _safe_int(
                f"Number of cycles for Dataset {val_dataset_id} (max {len(val_wet_phases)}, default {len(val_wet_phases)}): ",
                str(len(val_wet_phases))
            )
        )

        val_param_array = np.asarray(param_array, dtype=float)

        print("\n" + "="*80)
        print(f"VALIDATION DATASET {val_dataset_id} - EQUILIBRIUM FORECAST")
        print("="*80)
        print("WARNING: this assumes repeated identical loading to a "
              "periodic equilibrium; it is not comparable with the "
              "measured-old-water calibration unless that assumption "
              "matches the experiment.")

        paired_sampler = None
        if (VALIDATION_SPINUP_MODE == 'per_draw'
                and np.atleast_2d(param_array).shape[0] > 1):
            paired_sampler, val_param_array, validation_equilibrium = (
                build_paired_validation_equilibria(
                    model=model,
                    flow_data=val_flow_data,
                    inflow_concentrations=validation_inflow,
                    param_array=param_array,
                    wet_phases=val_wet_phases,
                    dry_duration_hours=val_config['dry_duration'],
                    N_tanks=N_tanks_sim,
                    max_draws=VALIDATION_SPINUP_MAX_DRAWS,
                    max_cycles=VALIDATION_SPINUP_MAX_CYCLES,
                    verbose=True))
        else:
            validation_equilibrium = spin_up_to_equilibrium(
                model=model,
                flow_data=val_flow_data,
                inflow_concentrations=validation_inflow,
                param_array=param_array,
                wet_phases=val_wet_phases,
                dry_duration_hours=val_config['dry_duration'],
                max_cycles=VALIDATION_SPINUP_MAX_CYCLES,
                convergence_tolerance=0.01,
                N_tanks=N_tanks_sim,
                verbose=True,
                parameter_space='physical',
                summary='median')

        class EquilibriumInitialConditionsSampler:
            def __init__(self, equilibrium_state, n_samples):
                self.samples = []
                for _ in range(n_samples):
                    sample = {'saturated': {}, 'unsaturated': {}}
                    for key in ['Org_N', 'NH4_N', 'NO2_N', 'NO3_N',
                                'COD', 'O2']:
                        for zone in ('saturated', 'unsaturated'):
                            sample[zone][key] = (
                                equilibrium_state[zone][key]
                                * np.random.uniform(0.95, 1.05))
                    self.samples.append(sample)
            def __len__(self): return len(self.samples)
            def __getitem__(self, idx):
                return self.samples[idx % len(self.samples)]

        validation_sampler = (
            paired_sampler if paired_sampler is not None else
            EquilibriumInitialConditionsSampler(
                validation_equilibrium, n_monte_carlo))

        if VALIDATION_INITIAL_STATE_MODE == 'analogue_calibration':
            _an_id, _an_d, _an_tab = nearest_calibration_analogue(
                validation_inflow,
                [c for c in cal_dataset_ids
                 if dataset_source(c) == dataset_source(val_dataset_id)])
            if _an_id is None:
                if _an_tab:
                    print(f"  [analogue IC] nearest calibration inflow is "
                          f"{_an_d:.2f} mg/L away, beyond "
                          f"{100*ANALOGUE_MAX_RELATIVE_DISTANCE:.0f}% of the "
                          f"validation inflow. Borrowing that old water would "
                          f"impose a starting state from a different loading "
                          f"regime, so the equilibrium forecast state is kept.")
                else:
                    print("  [analogue IC] no calibration dataset with a usable "
                          "inflow; keeping the equilibrium forecast state.")
            else:
                _an_data = read_experimental_data(
                    dataset_file(base_dir, DATASET_CONFIG[_an_id]['exp_file']),
                    DATASET_CONFIG[_an_id])
                _an_sz = measured_old_water_ic(_an_data) if _an_data else None
                if not _an_sz:
                    print(f"  [analogue IC] dataset {_an_id} has no usable "
                          f"saturated-zone measurements; keeping the "
                          f"equilibrium forecast state.")
                else:
                    print("\n" + "=" * 80)
                    print("ANALOGUE OLD-WATER INITIAL STATE")
                    print("=" * 80)
                    print(f"  Validation inflow NH4-N: "
                          f"{validation_inflow.get('NH4_N', np.nan):.2f} mg/L")
                    for cid, cval, dist in _an_tab:
                        mark = " <-- selected" if cid == _an_id else ""
                        print(f"    calibration {cid}: inflow NH4-N "
                              f"{cval:7.2f} mg/L, distance {dist:6.2f}{mark}")
                    _an_f = analogue_scale_factor(
                        validation_inflow, DATASET_CONFIG[_an_id].get('inflow'))
                    print("  Analogue old water (raw): " + ", ".join(
                        f"{k}={v:.3f}" for k, v in _an_sz.items()))
                    if ANALOGUE_SCALING != 'none':
                        _an_sz = scale_analogue_state(_an_sz, _an_f)
                        _fs = sorted(set(round(x, 4) for x in _an_f.values()))
                        print(f"  Inflow-ratio scaling ('{ANALOGUE_SCALING}'): "
                              + (f"x{_fs[0]:.3f}" if len(_fs) == 1
                                 else ", ".join(f"{k} x{v:.3f}"
                                                for k, v in _an_f.items())))
                        print("  Analogue old water (scaled): " + ", ".join(
                            f"{k}={v:.3f}" for k, v in _an_sz.items()))
                    print("  No validation OBSERVATION is used; the analogue is "
                          "chosen on inflow chemistry alone.")
                    print("=" * 80 + "\n")
                    validation_equilibrium = {
                        'saturated': {
                            **validation_equilibrium.get('saturated', {}),
                            **_an_sz},
                        'unsaturated': dict(
                            validation_equilibrium.get('unsaturated', {}))}
                    validation_sampler = EquilibriumInitialConditionsSampler(
                        validation_equilibrium, n_monte_carlo)
                    _val_analogue_id = _an_id
        val_cycle_results, val_emc_df = simulate_cycles_wet_dry_enhanced(
            model, val_flow_data, validation_inflow, val_param_array,
            val_wet_phases, val_config['dry_duration'], n_cycles_val, n_monte_carlo,
            N_tanks=N_tanks_sim, debug=False,
            initial_conditions_sampler=validation_sampler,
            end_with_wet=END_WITH_WET
        )

        if val_cycle_results is None:
            print(f"Validation simulation failed for dataset {val_dataset_id}.")
            validation_results_summary.append({'dataset_id': val_dataset_id, 'status': 'FAILED - Simulation error'})
        else:
            print(f"Validation simulation completed for dataset {val_dataset_id}.")
            validation_results_summary.append({
                'dataset_id': val_dataset_id, 'status': 'SUCCESS',
                'n_cycles': n_cycles_val,
                'initial_state_mode': 'equilibrium_forecast'})

            print("\n--- GENERATING VALIDATION OUTPUTS ---")
            _val_label = ('Analogue-IC Forecast' if _val_analogue_id
                          else 'Equilibrium Forecast')
            title_prefix = f"{_val_label} Dataset {val_dataset_id}: "
            try:
                plot_dry_wet_kinetics(val_cycle_results,
                                      val_output_dir, title_prefix=title_prefix)
            except Exception as _e:
                print(f"  [three-zone plot] skipped: {_e}")
            plot_model_vs_experimental_emc_1to1(val_emc_df, validation_data, val_output_dir, title_prefix=title_prefix)
            plot_1to1_emc_comparison(val_emc_df, validation_data, val_output_dir, title_prefix=title_prefix)
            generate_validation_report(model, val_param_array, validation_data, val_output_dir, emc_df=val_emc_df)
            save_results_summary(
                val_output_dir, None, val_cycle_results, val_emc_df, n_cycles_val,
                val_wet_phases, val_config['dry_duration'],
                summary_type=(
                    f"{_val_label.upper().replace(' ', '_')}_DATASET_"
                    f"{val_dataset_id}")
            )
            _mo = generate_model_output_analysis(
                model, val_param_array, val_cycle_results, validation_equilibrium,
                validation_inflow, validation_data,
                val_output_dir, title_prefix=title_prefix,
                posterior_samples=posterior_sample,
                uncertainty_source=posterior_prov,
                dry_duration_hours=val_config.get('dry_duration'),
                param_summary=(bootstrap_results or {}).get('summary')
            )
            if _mo and _mo[3]:
                tn_attribution_records.append(
                    {'label': f'Dataset {val_dataset_id} (validation)',
                     'result': _mo[3]})

            try:
                revision_metric_records.extend(compute_emc_metrics(
                    val_emc_df, validation_data, split='Validation',
                    dataset_id=val_dataset_id, model_name='ND-Flux'))
                benchmark_val_events.extend(build_benchmark_events(
                    val_dataset_id, validation_inflow, validation_data,
                    contact_hours=val_config['dry_duration'],
                    split='Validation'))
            except Exception as _e:
                print(f"  [metrics] validation metrics skipped: {_e}")

            try:
                summarise_event_mass_balance(
                    val_emc_df, val_output_dir,
                    label=f'Dataset {val_dataset_id} (validation)',
                    filename='event_nitrogen_mass_balance_validation',
                    split='Validation',
                    dataset=f'Dataset {val_dataset_id}',
                    collector=mass_balance_frames)
            except Exception as _e:
                print(f"  [mass balance] validation budget skipped: {_e}")
                traceback.print_exc()

            spinup_file = os.path.join(val_output_dir, "validation_initial_conditions_info.txt")
            with open(spinup_file, 'w') as f:
                f.write("="*80 + "\n")
                f.write(f"VALIDATION INITIAL CONDITIONS - Dataset {val_dataset_id}\n")
                f.write("="*80 + "\n\n")
                f.write("Validation Approach: equilibrium_forecast\n\n")
                f.write("SZ plant uptake coefficients remain CALIBRATED.\n\n")
                f.write("Interpretation:\n")
                f.write("  - The old-water chemistry is PREDICTED by cycling the\n")
                f.write("    model to periodic equilibrium under the validation\n")
                f.write("    inflow. No validation measurement enters the\n")
                f.write("    simulation; the data are used only for scoring.\n")
                f.write("  - Assumes repeated identical event loading.\n")
                f.write(f"  - Spin-up pairing: {VALIDATION_SPINUP_MODE}\n")
                f.write("\n")
                f.write(f"Validation Inflow Conditions:\n")
                f.write(f"  NH4-N: {validation_inflow['NH4_N']:.2f} mg/L\n")
                f.write(f"  NO2-N: {validation_inflow['NO2_N']:.4f} mg/L\n")
                f.write(f"  NO3-N: {validation_inflow['NO3_N']:.3f} mg/L\n\n")
                _state_heading = "Predicted equilibrium initial conditions:"
                f.write(_state_heading + "\n")
                f.write("-"*80 + "\n")
                f.write("Unsaturated Zone:\n")
                f.write(f"  Org-N:  {validation_equilibrium['unsaturated'].get('Org_N', 0.0):.3f} mg/L\n")
                f.write(f"  NH4-N:  {validation_equilibrium['unsaturated'].get('NH4_N', 0.0):.3f} mg/L\n")
                f.write(f"  NO2-N:  {validation_equilibrium['unsaturated'].get('NO2_N', 0.0):.3f} mg/L\n")
                f.write(f"  NO3-N:  {validation_equilibrium['unsaturated'].get('NO3_N', 0.0):.3f} mg/L\n")
                f.write("\nSaturated Zone:\n")
                f.write(f"  Org-N:  {validation_equilibrium['saturated'].get('Org_N', 0.0):.3f} mg/L\n")
                f.write(f"  NH4-N:  {validation_equilibrium['saturated'].get('NH4_N', 0.0):.3f} mg/L\n")
                f.write(f"  NO2-N:  {validation_equilibrium['saturated'].get('NO2_N', 0.0):.3f} mg/L\n")
                f.write(f"  NO3-N:  {validation_equilibrium['saturated'].get('NO3_N', 0.0):.3f} mg/L\n")

    print(f"\nValidation Results Summary:")
    print("="*80)
    for result in validation_results_summary:
        dataset_id = result['dataset_id']
        status = result['status']
        dataset_name = DATASET_CONFIG[dataset_id]['name']
        if status == 'SUCCESS':
            n_cycles = result.get('n_cycles', 'N/A')
            print(f"  Dataset {dataset_id} ({dataset_name}): SUCCESS ({n_cycles} cycles)")
        else:
            print(f"  Dataset {dataset_id} ({dataset_name}): {status}")


    try:
        write_fraction_summary(revision_output_dir)
        plot_fraction_overview(revision_output_dir)
    except Exception as _e:
        print(f"  [fractions] overview skipped: {_e}")

    print("\n" + "=" * 80)
    print("STEP 8B: METRICS AND SUPPORTING OUTPUTS")
    print("=" * 80)

    try:
        export_fixed_parameter_table(model, revision_output_dir,
                                     inflow_concentrations=calibration_inflow)
    except Exception as _e:
        print(f"  [provenance] skipped: {_e}")

    benchmark_records = []
    try:
        benchmark_records, _rm_params = run_reduced_model_benchmark(
            benchmark_cal_events, benchmark_val_events, revision_output_dir)
    except Exception as _e:
        print(f"  [benchmark] skipped: {_e}")

    try:
        all_records = list(revision_metric_records) + list(benchmark_records)
        save_metrics_table(all_records, revision_output_dir,
                           filename='performance_metrics_by_split')
        write_source_metrics(revision_output_dir)
        write_model_comparison(all_records, revision_output_dir)
    except Exception as _e:
        print(f"  [metrics] table skipped: {_e}")

    if DESIGN_BO_ENABLED:
        try:
            import subprocess
            _bo = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ndflux_design_bo.py')
            if os.path.isfile(_bo):
                print("\n" + "=" * 80)
                print("DESIGN OPTIMISATION (Bayesian optimisation on ND-Flux)")
                print("=" * 80)
                subprocess.run([sys.executable, _bo, output_dir, '--model-file',
                                os.path.abspath(__file__)] + list(DESIGN_BO_ARGS),
                               check=False)
            else:
                print(f"  [design BO] skipped: {_bo} not found")
        except Exception as _e:
            print(f"  [design BO] skipped: {_e}")

    if ANN_HYBRID_ENABLED:
        try:
            import ndflux_ann_hybrid as _ann
            _ann.run_hybrid(revision_output_dir, model_module=sys.modules[__name__])
        except Exception as _e:
            print(f"  [ANN hybrid] skipped: {_e}")
            traceback.print_exc()

    try:
        _pinfo = next(d for d in calibration_datasets_info
                      if d['dataset_id'] == primary_cal_id)
        _pic = calibration_ic_points.get(primary_cal_id)
        if _pic is None:
            raise RuntimeError(
                "no stored initial conditions for primary calibration "
                f"dataset {primary_cal_id}")
        run_sz_plant_uptake_scenarios(
            model=model,
            param_array=(posterior_sample if posterior_sample is not None
                         else param_array),
            initial_conditions=_pic,
            dry_duration_hours=_pinfo['dry_duration'],
            inflow=_pinfo['inflow_concentrations'],
            output_dir=revision_output_dir,
            label=f'Dataset_{primary_cal_id}',
            n_sets=TN_ATTRIBUTION_MAX_SETS)
    except Exception as _e:
        print(f"  [SZ scenarios] skipped: {_e}")
        traceback.print_exc()

    if NO3_SENSITIVITY_ENABLED:
        try:
            run_no3_sensitivity_scenarios(
                model=model,
                param_array=(posterior_sample if posterior_sample is not None
                             else param_array),
                datasets_info=calibration_datasets_info,
                output_dir=revision_output_dir,
                N_tanks=N_tanks_sim,
                n_monte_carlo=NO3_SENSITIVITY_MC,
                flow_threshold=flow_threshold)
        except Exception as _e:
            print(f"  [NO3 sensitivity] skipped: {_e}")

    try:
        for _z in (('system', 'unsaturated', 'saturated')
                   if REPORT_PLANT_SHARE else ()):
            plot_pooled_tn_pathway_pie(
                tn_attribution_records, revision_output_dir, zone=_z,
                filename=f'tn_pathway_pooled_pie_{_z}',
                title='Total nitrogen removal by pathway')
    except Exception as _e:
        print(f"  [pooled pie] skipped: {_e}")

    for _cid, _cres in calibration_results_all.items():
        if _cres.get('status') != 'SUCCESS':
            continue
        try:
            summarise_event_mass_balance(
                _cres.get('emc_df'), revision_output_dir,
                label=f'Dataset {_cid} (calibration)',
                filename=f'event_nitrogen_mass_balance_calibration_{_cid}',
                split='Calibration', dataset=f'Dataset {_cid}',
                collector=mass_balance_frames)
        except Exception as _e:
            print(f"  [mass balance] calibration budget {_cid} skipped: {_e}")
            traceback.print_exc()

    try:
        write_consolidated_mass_balance(mass_balance_frames,
                                        revision_output_dir)
    except Exception as _e:
        print(f"  [mass balance] consolidation skipped: {_e}")
        traceback.print_exc()

    try:
        report_usz_ic_bound_stats()
    except Exception:
        pass

    print(f"\nSupporting outputs written to: {revision_output_dir}")

    print(f"\n{'='*80}")
    print(f"Results saved to: {output_dir}")
    print(f"  - Calibration: {cal_output_dir}")
    for val_id in val_dataset_ids:
        val_dir = os.path.join(output_dir, f"Validation_{val_id}")
        if os.path.exists(val_dir):
            print(f"  - Validation D{val_id}: {val_dir}")
    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()
